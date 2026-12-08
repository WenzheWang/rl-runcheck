"""Persist decisions about the forward recipe used by diagnostic experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3

from . import contracts, forward_candidate, worker_readback
from .contracts import canonical_hash


DEFAULT = "stock_forward"
MATCHED = "matched_forward"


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
    key = hashlib.sha256(":".join([judge, baseline_sha, candidate_sha or "none"]).encode()).hexdigest()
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
    parser.add_argument("baseline", type=Path, help="stock CUDA IPC worker receipt")
    parser.add_argument("--state-dir", type=Path, required=True, help="persistent diagnostic history")
    parser.add_argument("--profile", type=Path, help="explicit trusted admission profile JSON")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--candidate", type=Path, help="receipt from a matched forward run")
    sources.add_argument("--archive", type=Path, help="search this run directory for matched-forward.json")
    sources.add_argument("--next-recipe", action="store_true", help="select a probe for a new trajectory using this stack as anchor")


def execute(args):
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
