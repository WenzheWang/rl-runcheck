"""Persist decisions about the forward recipe used by diagnostic experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sqlite3

from . import contracts, forward_candidate, worker_readback
from .contracts import canonical_hash


DEFAULT = "stock_forward"
MATCHED = "matched_forward"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _round_id(judge, baseline_sha, candidate_sha):
    return hashlib.sha256(":".join([judge, baseline_sha, candidate_sha or "none"]).encode()).hexdigest()


def _receipt(path):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError(f"duplicate fields in receipt: {path}")
        return result

    def reject_constant(value):
        raise ValueError(f"invalid JSON number in receipt: {value}")

    raw = Path(path).read_bytes()
    obj = json.loads(raw, object_pairs_hook=unique, parse_constant=reject_constant)
    if not isinstance(obj, dict):
        raise ValueError(f"expected receipt object: {path}")
    return obj, hashlib.sha256(raw).hexdigest()


def _implementation(profile):
    # The implementation and admission policy both govern reuse of a decision.
    paths = (__file__, forward_candidate.__file__, worker_readback.__file__, contracts.__file__)
    return canonical_hash({
        "sources": [hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in paths],
        "profile_sha256": canonical_hash(profile) if profile is not None else None,
    })


def _artifact(db, baseline_sha, judge, key, no_candidate):
    if no_candidate:
        # A later replay of the same baseline should find an already settled comparison.
        settled = db.execute(
            "SELECT payload FROM rounds WHERE baseline=? AND judge=? AND settled=1 "
            "ORDER BY seq DESC LIMIT 1", (baseline_sha, judge)).fetchone()
        if settled:
            return json.loads(settled[0])
    row = db.execute("SELECT payload FROM rounds WHERE id=?", (key,)).fetchone()
    return json.loads(row[0]) if row else None


def _incumbent(db, scope, judge):
    row = db.execute(
        "SELECT update_policy,id FROM rounds WHERE scope=? AND judge=? "
        "AND update_policy IS NOT NULL ORDER BY seq DESC LIMIT 1", (scope, judge)).fetchone()
    return row if row else (DEFAULT, None)


def _view(db, record, reused):
    current, owner = _incumbent(db, record["scope_sha256"], record["judge_sha256"])
    return {"round": record, "reused_decision": reused, "preferred_diagnostic_recipe": current,
            "preference_from_round": owner, "launched_jobs": 0,
            "production_promotion": False}


def plan_next(baseline_path, state_dir, *, profile: forward_candidate.ProfileSource = None):
    """Select the first diagnostic probe for a new trajectory on this exact stack."""
    receipt, digest = _receipt(baseline_path)
    profile = forward_candidate.load_profile(profile)
    result = forward_candidate.decide(receipt, digest, profile=profile)
    scope = result["scope_sha256"]
    previous, parent = DEFAULT, None
    path = Path(state_dir) / "forward-rounds.sqlite3"
    if scope and path.exists():
        db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            previous, parent = _incumbent(db, scope, _implementation(profile))
        finally:
            db.close()
    usable = profile is not None and bool(scope) and result["decision"] in {
        "request_matched_replay", "keep_default"}
    probe = None
    if usable:
        if result["decision"] == "keep_default":
            previous, parent = DEFAULT, None
        probe = profile["matched_probe"] if previous == MATCHED else profile["stock_probe"]
    return {"scope_sha256": scope, "anchor_sha256": digest, "inherited_from_round": parent,
            "next_action": "score_new_trajectory" if usable else result["next_action"],
            "recipe": previous if usable else None, "probe": probe,
            "required_new_evidence": "same-policy worker readback and fresh per-token scores" if usable else result["reason"],
            "fault_boundary": result["evidence"].get("first_boundary"),
            "launched_jobs": 0, "production_promotion": False}


def plan_preflight(preflight_path, state_dir, *, profile: forward_candidate.ProfileSource = None):
    """Choose the pre-collect probe from settled history without writing state."""
    receipt, digest = _receipt(preflight_path)
    profile = forward_candidate.load_profile(profile)
    scope, reason = forward_candidate.preflight_scope(receipt, profile)
    recipe, owner, status = DEFAULT, None, "out_of_scope"
    if scope is not None:
        status = "no_eligible_history"
        path = Path(state_dir) / "forward-rounds.sqlite3"
        if path.exists():
            try:
                db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
                try:
                    row = db.execute(
                        "SELECT id,judge,baseline,scope,settled,update_policy,payload FROM rounds "
                        "WHERE scope=? AND judge=? AND update_policy IS NOT NULL "
                        "ORDER BY seq DESC LIMIT 1", (scope, _implementation(profile))).fetchone()
                finally:
                    db.close()
            except sqlite3.Error:
                status = "history_unreadable"
            else:
                if row is not None:
                    rid, judge, baseline, saved_scope, settled, update, payload = row
                    try:
                        record = json.loads(payload)
                        valid = isinstance(record, dict) and settled == 1
                        candidate = record.get("candidate_sha256") if valid else None
                        valid = (valid and
                                 update in (DEFAULT, MATCHED) and
                                 record.get("id") == rid and record.get("judge_sha256") == judge and
                                 record.get("baseline_sha256") == baseline and
                                 record.get("scope_sha256") == saved_scope and
                                 isinstance(baseline, str) and bool(_SHA256.fullmatch(baseline)) and
                                 isinstance(candidate, str) and bool(_SHA256.fullmatch(candidate)) and
                                 _round_id(judge, baseline, candidate) == rid and
                                 isinstance(record.get("assessment"), dict) and
                                 record["assessment"].get("scope_sha256") == scope and
                                 record["assessment"].get("decision") == (
                                     "adopt_for_diagnostics" if update == MATCHED else "keep_default") and
                                 (update != MATCHED or record.get("selected_for_this_case") == MATCHED) and
                                 (update != DEFAULT or record["assessment"].get("candidate_metrics") is not None))
                    except (AttributeError, TypeError, ValueError):
                        valid = False
                    if valid:
                        recipe, owner, status = update, rid, "inherited_settled_round"
                    else:
                        status = "history_not_admitted"
    usable = status in {"no_eligible_history", "inherited_settled_round"}
    stock_probe = profile["stock_probe"] if scope is not None else None
    probe = profile["matched_probe" if recipe == MATCHED else "stock_probe"] if usable else None
    return {"scope_sha256": scope, "preflight_sha256": digest,
            "stock_no_history_control": stock_probe, "recipe": recipe if usable else None,
            "probe": probe, "inherited_from_round": owner, "history_status": status,
            "changed_action": "use_matched_probe" if recipe == MATCHED else "none",
            "next_action": "collect_selected_probe" if usable else "use_original_workflow",
            "reason": status if scope is not None else reason,
            "required_new_evidence": (
                "same-policy worker readback and fresh per-token scores after this preflight"
                if usable else "confirm scope and usable history before selecting a probe"),
            "launched_jobs": 0, "production_promotion": False}


def _owner_decision(path):
    """Parse metadata supplied by the operator, outside experimental history.

    The operator/evaluator owns this file, its review process, and its ACL. A
    valid schema or matching digest does not prove independent approval and
    never activates a production recipe. The caller pins the current decision
    file location; this read-only API treats a revoke or no file as no approval.
    Replaying an archived approval from another caller-chosen path requires an
    external authority to prevent. The evidence reference is descriptive;
    this planner neither opens it nor performs external side effects.
    """
    if path is None:
        return None
    try:
        decision, _ = _receipt(path)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid owner decision: {exc}") from exc
    required = {"schema_version", "action", "scope_sha256", "judge_sha256",
                "round_id", "round_sha256", "evidence_ref", "evidence_sha256"}
    if set(decision) != required or type(decision["schema_version"]) is not int or decision["schema_version"] != 1:
        raise ValueError("invalid owner decision: expected exact schema_version 1 fields")
    if not isinstance(decision["action"], str) or decision["action"] not in {"approve", "revoke"}:
        raise ValueError("invalid owner decision: action must be approve or revoke")
    for key in ("scope_sha256", "judge_sha256", "round_id", "round_sha256", "evidence_sha256"):
        if not isinstance(decision[key], str) or not _SHA256.fullmatch(decision[key]):
            raise ValueError(f"invalid owner decision: {key} must be lowercase SHA-256")
    ref = decision["evidence_ref"]
    if not isinstance(ref, str) or not ref.strip() or any(ord(char) < 32 for char in ref):
        raise ValueError("invalid owner decision: evidence_ref must be nonempty printable text")
    return decision


def _admitted_reviewed_round(row, decision, scope, judge):
    if row is None:
        return False
    round_judge, baseline_sha, round_scope, settled, update, payload = row
    try:
        record = json.loads(payload)
        if not isinstance(record, dict) or not isinstance(record.get("assessment"), dict):
            return False
        candidate_sha = record.get("candidate_sha256")
        if any(not isinstance(value, str) or not _SHA256.fullmatch(value)
               for value in (baseline_sha, candidate_sha)):
            return False
        return (round_judge == judge and round_scope == scope and settled == 1
                and update == MATCHED and record.get("id") == decision["round_id"]
                and record.get("judge_sha256") == judge
                and record.get("baseline_sha256") == baseline_sha
                and record.get("scope_sha256") == scope
                and _round_id(judge, baseline_sha, candidate_sha) == decision["round_id"]
                and canonical_hash(record) == decision["round_sha256"]
                and record.get("selected_for_this_case") == MATCHED
                and record["assessment"].get("decision") == "adopt_for_diagnostics")
    except (TypeError, ValueError):
        # Corrupt local history is never interpreted as owner authorization.
        return False


def plan_reviewed(baseline_path, state_dir, *, owner_decision=None,
                  profile: forward_candidate.ProfileSource = None):
    """Read-only diagnostic plan pinned to an exact locally evaluated round.

    This is opt-in and independent of the newest experimental preference. The
    caller must supply a separately held owner decision for matched selection.
    """
    decision = _owner_decision(owner_decision)
    receipt, digest = _receipt(baseline_path)
    profile = forward_candidate.load_profile(profile)
    assessment = forward_candidate.decide(receipt, digest, profile=profile)
    scope = assessment["scope_sha256"]
    judge = _implementation(profile)
    usable = profile is not None and bool(scope) and assessment["decision"] in {
        "request_matched_replay", "keep_default"}
    recipe, selected_round, status = DEFAULT, None, "no_owner_decision"
    if decision is not None:
        status = "revoked" if decision["action"] == "revoke" else "scope_or_judge_mismatch"
        if decision["action"] == "approve" and usable and assessment["decision"] != "keep_default" \
                and decision["scope_sha256"] == scope and decision["judge_sha256"] == judge:
            path = Path(state_dir) / "forward-rounds.sqlite3"
            if path.exists():
                try:
                    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
                    try:
                        row = db.execute(
                            "SELECT judge,baseline,scope,settled,update_policy,payload FROM rounds WHERE id=?",
                            (decision["round_id"],)).fetchone()
                    finally:
                        db.close()
                except sqlite3.Error:
                    status = "history_unreadable"
                else:
                    if _admitted_reviewed_round(row, decision, scope, judge):
                        recipe, selected_round, status = MATCHED, decision["round_id"], "approved_round"
                    else:
                        status = "round_not_admitted" if row is not None else "round_not_found"
            else:
                status = "round_not_found"
        elif decision["action"] == "approve" and assessment["decision"] == "keep_default":
            status = "stock_baseline"
        elif decision["action"] == "approve" and not usable:
            status = "unsupported_anchor"
    probe = None if not usable else profile["matched_probe" if recipe == MATCHED else "stock_probe"]
    return {"scope_sha256": scope, "anchor_sha256": digest,
            "reviewed_round_id": selected_round, "review_status": status,
            "next_action": "score_new_trajectory" if usable else assessment["next_action"],
            "recipe": recipe if usable else None, "probe": probe,
            "required_new_evidence": "same-policy worker readback and fresh per-token scores" if usable else assessment["reason"],
            "fault_boundary": assessment["evidence"].get("first_boundary"),
            "launched_jobs": 0, "production_promotion": False}


def run_round(baseline_path, state_dir, *, candidate_path=None, archive=None,
              profile: forward_candidate.ProfileSource = None):
    """Evaluate an observed experiment. Identical evidence never advances history twice."""
    if candidate_path is not None and archive is not None:
        raise ValueError("choose either a candidate file or an archive directory")
    profile = forward_candidate.load_profile(profile)
    baseline, baseline_sha = _receipt(baseline_path)
    if archive is not None:
        archive = Path(archive)
        if not archive.is_dir():
            raise ValueError("archive directory does not exist")
        candidate_path = archive / "matched-forward.json"
    candidate, candidate_sha = _receipt(candidate_path) if candidate_path is not None else (None, None)
    judge = _implementation(profile)
    key = _round_id(judge, baseline_sha, candidate_sha)
    directory = Path(state_dir)
    directory.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(directory / "forward-rounds.sqlite3"), timeout=30)
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS rounds (
                seq INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, judge TEXT NOT NULL,
                baseline TEXT NOT NULL, scope TEXT, settled INTEGER NOT NULL,
                update_policy TEXT, payload TEXT NOT NULL)""")
            saved = _artifact(db, baseline_sha, judge, key, candidate is None)
            if saved is not None:
                return _view(db, saved, True)
            assessment = forward_candidate.decide(baseline, baseline_sha, candidate, profile=profile)
            scope = assessment["scope_sha256"]
            previous, parent = _incumbent(db, scope, judge)
            decision = assessment["decision"]
            update = None
            if decision == "adopt_for_diagnostics":
                update = MATCHED
            elif decision == "keep_default" and assessment.get("candidate_metrics") is not None:
                # Only a comparable, evaluated alternative may overturn a previous preference.
                update = DEFAULT
            settled = decision in {"adopt_for_diagnostics", "keep_default"}
            selected = None
            if decision == "adopt_for_diagnostics":
                selected = MATCHED
            elif decision == "keep_default" and assessment["baseline_metrics"]["over_atol_count"] == 0:
                selected = DEFAULT
            record = {"id": key, "judge_sha256": judge, "baseline_sha256": baseline_sha,
                      "candidate_sha256": candidate_sha, "scope_sha256": scope,
                      "inherited_recipe": previous, "inherited_from_round": parent,
                      "assessment": assessment, "selected_for_this_case": selected}
            db.execute("INSERT INTO rounds(id,judge,baseline,scope,settled,update_policy,payload) "
                       "VALUES(?,?,?,?,?,?,?)", (key, judge, baseline_sha, scope, int(settled), update,
                                                json.dumps(record, allow_nan=False)))
            return _view(db, record, False)
    finally:
        db.close()


def add_arguments(parser):
    parser.add_argument("baseline", type=Path, help="stock worker receipt, or pre-collect receipt with --preflight")
    parser.add_argument("--state-dir", type=Path, required=True, help="persistent diagnostic history")
    parser.add_argument("--profile", type=Path, help="explicit trusted admission profile JSON")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--candidate", type=Path, help="receipt from a matched forward run")
    sources.add_argument("--archive", type=Path, help="search this run directory for matched-forward.json")
    sources.add_argument("--next-recipe", action="store_true", help="select a probe for a new trajectory using this stack as anchor")
    sources.add_argument("--preflight", action="store_true", help="read-only pre-collect probe selection from exact settled history")
    sources.add_argument("--reviewed-diagnostic", action="store_true",
                         help="read-only diagnostic plan gated by a separate owner decision")
    parser.add_argument("--owner-decision", type=Path,
                        help="strict v1 owner decision JSON; only used with --reviewed-diagnostic")


def execute(args):
    if args.owner_decision is not None and not args.reviewed_diagnostic:
        raise ValueError("--owner-decision requires --reviewed-diagnostic")
    if args.reviewed_diagnostic:
        return plan_reviewed(args.baseline, args.state_dir, owner_decision=args.owner_decision,
                             profile=args.profile)
    if args.preflight:
        return plan_preflight(args.baseline, args.state_dir, profile=args.profile)
    if args.next_recipe:
        return plan_next(args.baseline, args.state_dir, profile=args.profile)
    return run_round(args.baseline, args.state_dir, candidate_path=args.candidate,
                     archive=args.archive, profile=args.profile)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args()
    try:
        print(json.dumps(execute(args), ensure_ascii=False, allow_nan=False, indent=2))
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
