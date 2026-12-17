"""Check a redacted replay of a sampled TP2 weight-application failure."""

import re

from .contracts import ContractError, object_keys


SCHEMA = "rollout-grpo-apply-omission-summary/v1"
_OBSERVATIONS = {
    "healthy_update", "fault_update", "healthy_readback_ranks", "skipped_tp_rank",
    "missing_tp_rank", "repaired_tp_ranks", "skipped_shard_unchanged",
    "skipped_shard_matched_prior_policy", "skipped_shard_matches_current_publisher",
    "blocked", "first_reply_policy",
    "first_reply_tokens", "actor_loss_matches", "actor_join",
}
_COUNTS = {"healthy_update", "fault_update", "skipped_tp_rank", "missing_tp_rank",
           "first_reply_policy", "first_reply_tokens", "actor_loss_matches"}


def _count(value, label):
    if value is not None and (type(value) is not int or value < 0):
        raise ContractError(f"{label}: expected nonnegative integer or null")
    return value


def _ranks(receipt, field):
    values = receipt.get(field)
    if values is None:
        return None
    if (not isinstance(values, list) or any(type(rank) is not int or rank not in (0, 1) for rank in values)
            or len(values) != len(set(values))):
        raise ContractError(f"{field}: expected unique TP2 ranks or null")
    return set(values)


def _tokens(blocked, arm):
    value = blocked.get(arm)
    if value is None:
        return None, None
    fields = ("generated_tokens", "delivered_tokens")
    object_keys(value, set(), set(fields), f"blocked.{arm}")
    return tuple(_count(value.get(field), f"blocked.{arm}.{field}") for field in fields)


def inspect(receipt):
    """Return the first failed claim or missing observation and the last verified stage."""
    sources = {"capture_inputs_manifest_sha256", "receipt_manifest_sha256"}
    object_keys(receipt, {"schema", "topology", "scope"} | sources,
                _OBSERVATIONS | {"status", "rollout_logprob_observations", "gate_ms", "allocation"},
                "GRPO apply omission summary")
    topology = receipt["topology"]
    object_keys(topology, {"device", "cards", "tp"}, set(), "GRPO apply omission topology")
    if (receipt["schema"] != SCHEMA or topology["device"] != "a800"
            or _count(topology["cards"], "topology.cards") != 2
            or _count(topology["tp"], "topology.tp") != 2):
        raise ContractError("expected the A800 TP2 apply omission summary on two cards")
    for field in sorted(sources):
        if not isinstance(receipt[field], str) or re.fullmatch("[a-f0-9]{64}", receipt[field]) is None:
            raise ContractError(f"{field}: expected a SHA-256 digest")
    for field in sorted(_COUNTS):
        _count(receipt.get(field), field)
    for field in ("skipped_shard_unchanged", "skipped_shard_matched_prior_policy",
                  "skipped_shard_matches_current_publisher"):
        value = receipt.get(field)
        if value is not None and type(value) is not bool:
            raise ContractError(f"{field}: expected boolean or null")
    healthy = _ranks(receipt, "healthy_readback_ranks")
    repaired = _ranks(receipt, "repaired_tp_ranks")
    blocked = receipt.get("blocked")
    if blocked is None:
        blocked = {}
    object_keys(blocked, set(), {"stale", "missing"}, "blocked")
    skipped, missing = receipt.get("skipped_tp_rank"), receipt.get("missing_tp_rank")
    matches_publisher = receipt.get("skipped_shard_matches_current_publisher")
    stale_tokens, missing_tokens = _tokens(blocked, "stale"), _tokens(blocked, "missing")
    prior, current = receipt.get("healthy_update"), receipt.get("fault_update")
    reply, count = receipt.get("first_reply_policy"), receipt.get("first_reply_tokens")
    matches, join = receipt.get("actor_loss_matches"), receipt.get("actor_join")
    stages = (
        ("healthy_readback", (None if healthy is None else healthy == {0, 1},), None,
         "Collect both TP rank readbacks against the healthy publication."),
        ("native_apply_omission", (None if skipped is None else skipped == 1,
                                   receipt.get("skipped_shard_unchanged"),
                                   None if matches_publisher is None else not matches_publisher), 1,
         "Check rank 1 immediately before and after the omitted write against the current publisher."),
        ("stale_weight_rejection", tuple(None if n is None else n == 0 for n in stale_tokens), 1,
         "Check the engine and delivery token counts while rank 1 has stale active bytes."),
        ("missing_readback_rejection", (None if missing is None else missing == 1,
                                        *(None if n is None else n == 0 for n in missing_tokens)), 1,
         "Collect the rank 1 readback and check both token counts while evidence is missing."),
        ("repair_readback", (None if repaired is None else repaired == {0, 1},), None,
         "Read back both original ranks after applying the current publisher payload."),
        ("first_request_after_resume", (None if prior is None or current is None else current == prior + 1,
                                        None if reply is None or current is None else reply == current,
                                        None if count is None else count > 0), None,
         "Match the first admitted request to the current policy and a nonempty reply."),
        ("worker_loss", (None if matches is None else matches == 1,
                         None if join is None else join == "unique_response_token_fingerprint_in_observed_window"), None,
         "Join the first reply to one actual finite actor loss input by its unique token fingerprint."),
    )
    last = None
    for stage, checks, rank, detail in stages:
        if False in checks:
            return "failed_check", stage, rank, detail, last
        if None in checks:
            return "missing_evidence", stage, rank, detail, last
        last = stage
    detail = ("Both rejected requests generated and delivered zero tokens. "
              "After repair, the first current-policy reply matched one actor loss input.")
    return None, None, None, detail, last
