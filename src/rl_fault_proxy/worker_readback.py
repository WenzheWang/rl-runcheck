"""Inspect one receiver-readback JSON receipt without loading a model.

This checks the recorded transport and resident-worker chain. It reports score
readings separately; numerical actor/rollout agreement is outside this gate.
The receipt is evidence of one software-MXFP8-to-BF16 TP1 experiment only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any


_MISSING = object()
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_LAYER = "model.layers.0.mlp.down_proj.weight"
_ATOL = 0.001


def _canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()


def _sha(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _at(value: Any, *keys: Any) -> Any:
    for key in keys:
        if not isinstance(value, (dict, list)):
            return _MISSING
        try:
            value = value[key]
        except (KeyError, IndexError, TypeError):
            return _MISSING
    return value


def _path(*keys: Any) -> str:
    return "/" + "/".join(str(key).replace("~", "~0").replace("/", "~1") for key in keys)


def _tokens(value: Any, minimum: int = 0) -> bool:
    return isinstance(value, list) and len(value) >= minimum and all(type(x) is int and x >= 0 for x in value)


def _tensor(value: Any, shape: Any = None) -> bool:
    return (isinstance(value, dict) and isinstance(value.get("sha256"), str)
            and bool(_SHA.fullmatch(value["sha256"])) and value.get("dtype") == "torch.bfloat16"
            and isinstance(value.get("shape"), list) and len(value["shape"]) == 2
            and all(type(n) is int and n > 0 for n in value["shape"])
            and (shape is None or value["shape"] == shape))


def _positions(prompt: Any, tokens: Any) -> Any:
    if not _tokens(prompt, 2) or not _tokens(tokens):
        return _MISSING
    return [{"response_index": j, "token_id": token,
             "prefix_sha256": _sha(prompt + tokens[:j])}
            for j, token in enumerate(tokens)]


def _score_vector(value: Any, length: int) -> bool:
    return (isinstance(value, list) and len(value) == length and
            all(type(x) in (int, float) and math.isfinite(x) for x in value))


def _compare_scores(actor: Any, rollout: Any, binding: bool) -> dict:
    if not binding or not isinstance(actor, list) or not isinstance(rollout, list) or len(actor) != len(rollout) or not actor:
        return {"status": "unknown", "count": 0, "over_atol_count": None, "max_abs": None,
                "reason": "missing or invalid token binding or score vectors"}
    if not _score_vector(actor, len(actor)) or not _score_vector(rollout, len(actor)):
        return {"status": "unknown", "count": 0, "over_atol_count": None, "max_abs": None,
                "reason": "non-finite or invalid score vector"}
    deltas = [abs(a - b) for a, b in zip(actor, rollout)]
    if not all(math.isfinite(delta) for delta in deltas):
        return {"status": "unknown", "count": 0, "over_atol_count": None, "max_abs": None,
                "reason": "non-finite raw delta"}
    count = sum(delta > _ATOL for delta in deltas)
    return {"status": "over_atol" if count else "within_atol", "count": len(deltas),
            "over_atol_count": count, "max_abs": max(deltas), "per_token_abs": deltas,
            "exact": actor == rollout}


def inspect(receipt: Any, source_path: str = "<receipt>") -> dict:
    """Return ordered boundary findings; absence remains unknown, not a fault."""
    findings: list[dict] = []

    def check(boundary: str, path: str, observed: Any, expected: Any = _MISSING,
              *, valid=None, reason: str = "mismatch") -> bool:
        if observed is _MISSING or expected is _MISSING:
            state = "unknown"
            detail = "missing evidence"
        elif valid is not None:
            state = "healthy" if valid(observed) else "fault"
            detail = "matched" if state == "healthy" else reason
        else:
            state = "healthy" if observed == expected else "fault"
            detail = "matched" if state == "healthy" else reason
        if state != "healthy":
            item = {"status": state, "boundary": boundary, "path": path, "detail": detail}
            if expected is not _MISSING and valid is None:
                item["expected"] = expected
            if observed is not _MISSING:
                item["observed"] = observed
            findings.append(item)
        return state == "healthy"

    def prepare_checks(boundary: str, path: str, prepared: Any, *, pid: Any,
                       epoch: int, transaction: Any, before_operands: Any,
                       shape: Any) -> bool:
        """Validate the raw IPC prepare record before trusting its installation."""
        scale_shape = _MISSING
        if (isinstance(shape, list) and len(shape) == 2 and
                all(type(n) is int and n > 0 for n in shape) and shape[1] % 32 == 0):
            scale_shape = [shape[0], shape[1] // 32]
        before_value = _at(prepared, "before_resident_operands")
        if before_operands is _MISSING:
            before_ok = check(boundary, path + "/before_resident_operands", before_value, True,
                              valid=lambda x: isinstance(x, dict) and all(
                                  isinstance(x.get(key), str) and bool(_SHA.fullmatch(x[key]))
                                  for key in ("values_sha256", "scales_sha256", "transaction_id")),
                              reason="invalid prior resident operand record")
        else:
            before_ok = check(boundary, path + "/before_resident_operands", before_value, before_operands)
        results = [
            check(boundary, path + "/pid", _at(prepared, "pid"), pid),
            check(boundary, path + "/epoch", _at(prepared, "epoch"), epoch),
            check(boundary, path + "/transaction_id", _at(prepared, "transaction_id"), transaction),
            before_ok,
            check(boundary, path + "/value_shape", _at(prepared, "value_shape"), shape),
            check(boundary, path + "/scale_shape", _at(prepared, "scale_shape"), scale_shape),
        ]
        return all(results)

    def installed_checks(boundary: str, path: str, installed: Any, *, pid: Any,
                         epoch: int, transaction: Any, before: Any, effective: Any,
                         values: Any, scales: Any) -> bool:
        """Validate raw worker identity, operands, and materialized BF16."""
        if before is _MISSING:
            before_ok = check(boundary, path + "/before", _at(installed, "before"), True,
                              valid=lambda x: _tensor(x, _at(effective, "shape")),
                              reason="invalid prior BF16 tensor record")
        else:
            before_ok = check(boundary, path + "/before", _at(installed, "before"), before)
        results = [
            check(boundary, path + "/pid", _at(installed, "pid"), pid),
            check(boundary, path + "/rank", _at(installed, "rank"), 0),
            check(boundary, path + "/layer", _at(installed, "layer"), _LAYER),
            check(boundary, path + "/epoch", _at(installed, "epoch"), epoch),
            check(boundary, path + "/transaction_id", _at(installed, "transaction_id"), transaction),
            before_ok,
            check(boundary, path + "/reconstructed", _at(installed, "reconstructed"), effective),
            check(boundary, path + "/effective", _at(installed, "effective"), effective),
            check(boundary, path + "/values_sha256", _at(installed, "values_sha256"), values),
            check(boundary, path + "/scales_sha256", _at(installed, "scales_sha256"), scales),
            check(boundary, path + "/resident_operands/values_sha256",
                  _at(installed, "resident_operands", "values_sha256"), values),
            check(boundary, path + "/resident_operands/scales_sha256",
                  _at(installed, "resident_operands", "scales_sha256"), scales),
            check(boundary, path + "/resident_operands/transaction_id",
                  _at(installed, "resident_operands", "transaction_id"), transaction),
        ]
        return all(results)

    if not isinstance(receipt, dict):
        return {"schema": 1, "status": "fault", "scope": "one receipt; no causal root claim",
                "source_path": source_path, "earliest_boundary": {"boundary": "receipt", "path": "/", "status": "fault"},
                "findings": [{"status": "fault", "boundary": "receipt", "path": "/", "detail": "JSON root is not an object"}],
                "numeric_readings": []}

    check("receipt", "/schema", _at(receipt, "schema"), 1)
    fixture = _at(receipt, "fixture_sha256")
    trajectory = _at(receipt, "trajectory")
    sender_pid = _at(receipt, "sender_pid")
    prompt = _at(receipt, "prompt_token_ids")
    response = _at(receipt, "response_token_ids")
    check("fixture", "/fixture_sha256", fixture, True, valid=lambda x: isinstance(x, str) and bool(_SHA.fullmatch(x)), reason="invalid SHA-256")
    check("fixture", "/trajectory", trajectory, True, valid=lambda x: isinstance(x, str) and bool(x), reason="invalid trajectory")
    check("worker identity", "/sender_pid", sender_pid, True, valid=lambda x: type(x) is int and x > 0, reason="invalid PID")
    check("tokens", "/prompt_token_ids", prompt, True, valid=lambda x: _tokens(x, 2), reason="invalid prompt tokens")
    check("tokens", "/response_token_ids", response, True, valid=lambda x: _tokens(x, 2), reason="invalid response tokens")
    prefixes = _at(receipt, "prefix_sha256")
    fixed_expected = _positions(prompt, response)
    fixed_positions = _at(receipt, "fixed_positions")
    if _tokens(prompt, 2) and _tokens(response, 2):
        expected = [_sha(prompt + response[:j]) for j in range(len(response))]
        check("tokens", "/prefix_sha256", prefixes, expected)
    else:
        check("tokens", "/prefix_sha256", prefixes, _MISSING)
    if fixed_positions is not _MISSING:
        check("fixed position binding", "/fixed_positions", fixed_positions, fixed_expected)
    fixed_binding = (fixed_expected is not _MISSING and prefixes == [p["prefix_sha256"] for p in fixed_expected]
                     and (fixed_positions is _MISSING or fixed_positions == fixed_expected))

    initial = _at(receipt, "worker_initial")
    initial_pid = _at(initial, "pid")
    check("worker identity", "/worker_initial/pid", initial_pid, True,
          valid=lambda x: type(x) is int and x > 0 and x != sender_pid, reason="worker PID invalid or equals sender")
    check("worker identity", "/worker_initial/rank", _at(initial, "rank"), 0)
    check("worker initial", "/worker_initial/epoch", _at(initial, "epoch"), -1)
    check("worker initial", "/worker_initial/layer", _at(initial, "layer"), _LAYER)
    check("worker initial", "/worker_initial/effective", _at(initial, "effective"), _at(initial, "before"))
    check("worker initial", "/worker_initial/before", _at(initial, "before"), True,
          valid=lambda x: _tensor(x), reason="invalid BF16 tensor record")

    epochs = _at(receipt, "epochs")
    if not isinstance(epochs, list) or len(epochs) != 3:
        check("epochs", "/epochs", epochs, True,
              valid=lambda x: isinstance(x, list) and len(x) == 3,
              reason="expected baseline, repeat, updated receipts")
    rows = epochs if isinstance(epochs, list) else []
    numeric = []
    numeric_epochs = []
    for i, (label, epoch) in enumerate((("baseline", 0), ("repeat", 0), ("updated", 1))):
        row = rows[i] if i < len(rows) else _MISSING
        base = ("epochs", i)
        check("epoch", _path(*base, "label"), _at(row, "label"), label)
        check("epoch", _path(*base, "epoch"), _at(row, "epoch"), epoch)
        desc = _at(row, "sender_payload")
        recv = _at(row, "receiver")
        post = _at(row, "receiver_post_score")
        policy = _at(row, "sender_policy")
        decoded = _at(row, "sender_decoded_bf16")
        transaction = _MISSING
        if fixture is not _MISSING and trajectory is not _MISSING and sender_pid is not _MISSING:
            transaction = _sha({"fixture_sha256": fixture, "trajectory": trajectory,
                                "epoch": epoch, "label": label, "sender_pid": sender_pid})
        check("transaction", _path(*base, "transaction_id"), _at(row, "transaction_id"), transaction)
        check("transaction", _path(*base, "sender_payload", "transaction_id"), _at(desc, "transaction_id"), transaction)
        check("transaction", _path(*base, "receiver", "transaction_id"), _at(recv, "transaction_id"), transaction)
        check("transaction", _path(*base, "receiver", "resident_operands", "transaction_id"),
              _at(recv, "resident_operands", "transaction_id"), transaction)
        check("transaction", _path(*base, "receiver_post_score", "resident_operands", "transaction_id"),
              _at(post, "resident_operands", "transaction_id"), transaction)
        for field, expected in (("epoch", epoch), ("axis", 1), ("group", 32),
                                ("value_format", "E4M3FN"), ("scale_format", "E8M0")):
            check("payload format", _path(*base, "sender_payload", field), _at(desc, field), expected)
        shape = _at(desc, "shape")
        check("payload shape", _path(*base, "sender_payload", "shape"), shape, True,
              valid=lambda x: isinstance(x, list) and len(x) == 2 and all(type(n) is int and n > 0 for n in x),
              reason="invalid two-dimensional shape")
        for where, obj in (("sender_policy", policy), ("sender_decoded_bf16", decoded),
                           ("receiver/before", _at(recv, "before")),
                           ("receiver/reconstructed", _at(recv, "reconstructed")),
                           ("receiver/effective", _at(recv, "effective")),
                           ("receiver_post_score/before", _at(post, "before")),
                           ("receiver_post_score/effective", _at(post, "effective"))):
            check("tensor metadata", _path(*base, *where.split("/")), obj, True,
                  valid=lambda x, s=shape: _tensor(x, s if isinstance(s, list) else None),
                  reason="invalid BF16 tensor digest, shape, or dtype")
        for kind in ("values_sha256", "scales_sha256"):
            sent = _at(desc, kind)
            check("payload digest", _path(*base, "sender_payload", kind), sent, True,
                  valid=lambda x: isinstance(x, str) and bool(_SHA.fullmatch(x)), reason="invalid SHA-256")
            for where, obj in (("receiver", recv), ("receiver/resident_operands", _at(recv, "resident_operands")),
                               ("receiver_post_score/resident_operands", _at(post, "resident_operands"))):
                check("worker operand", _path(*base, *where.split("/"), kind), _at(obj, kind), sent)
        for where, obj in (("receiver", recv), ("receiver_post_score", post)):
            check("worker identity", _path(*base, where, "pid"), _at(obj, "pid"), initial_pid)
            check("worker identity", _path(*base, where, "rank"), _at(obj, "rank"), 0)
            check("worker identity", _path(*base, where, "epoch"), _at(obj, "epoch"), epoch)
            check("worker identity", _path(*base, where, "layer"), _at(obj, "layer"), _LAYER)
        check("receiver install", _path(*base, "receiver", "reconstructed"), _at(recv, "reconstructed"), decoded)
        check("receiver install", _path(*base, "receiver", "effective"), _at(recv, "effective"), decoded)
        check("post-score readback", _path(*base, "receiver_post_score", "before"), _at(post, "before"), _at(recv, "effective"))
        check("post-score readback", _path(*base, "receiver_post_score", "effective"), _at(post, "effective"), _at(recv, "effective"))
        if i == 0:
            check("initial to install", _path(*base, "receiver", "before"), _at(recv, "before"), _at(initial, "effective"))
        elif i < len(rows):
            previous = rows[i - 1]
            preceding = _at(previous, "receiver_post_score")
            admission = _at(receipt, "expected_update_ipc") if i == 2 else _MISSING
            has_restore = i == 2 and _at(receipt, "branch_restore") is not _MISSING
            if admission is _MISSING and not has_restore:
                check("prior to install", _path(*base, "receiver", "before"),
                      _at(recv, "before"), _at(preceding, "effective"))
            elif admission is _MISSING:
                check("expected IPC admission", "/expected_update_ipc", _MISSING, True)
                check("admission to install", _path(*base, "receiver", "before"),
                      _at(recv, "before"), _MISSING)
            else:
                # The live challenge can restore epoch 0, admit the expected
                # epoch 1 policy by IPC, then run a separate operand hook.
                # Never replace the expected before-image with an unchecked
                # assertion or with the final hook's own value.
                admission_ok = True
                prior_operands = _at(preceding, "resident_operands")
                prior_effective = _at(preceding, "effective")
                branch = _at(receipt, "branch_restore")
                if branch is not _MISSING:
                    restored = _at(branch, "receiver")
                    restored_post = _at(branch, "post_restore")
                    repeat_transaction = _at(previous, "transaction_id")
                    repeat_payload = _at(previous, "sender_payload")
                    repeat_effective = _at(previous, "sender_decoded_bf16")
                    branch_ok = prepare_checks(
                        "branch restore", "/branch_restore/prepare", _at(branch, "prepare"),
                        pid=initial_pid, epoch=0, transaction=repeat_transaction,
                        before_operands=_MISSING, shape=_at(repeat_payload, "shape"))
                    branch_ok = installed_checks(
                        "branch restore", "/branch_restore/receiver", restored,
                        pid=initial_pid, epoch=0, transaction=repeat_transaction,
                        before=_MISSING, effective=repeat_effective,
                        values=_at(repeat_payload, "values_sha256"),
                        scales=_at(repeat_payload, "scales_sha256")) and branch_ok
                    branch_checks = [
                        check("branch restore", "/branch_restore/post_restore/pid",
                              _at(restored_post, "pid"), initial_pid),
                        check("branch restore", "/branch_restore/post_restore/rank",
                              _at(restored_post, "rank"), 0),
                        check("branch restore", "/branch_restore/post_restore/layer",
                              _at(restored_post, "layer"), _LAYER),
                        check("branch restore", "/branch_restore/post_restore/epoch",
                              _at(restored_post, "epoch"), 0),
                        check("branch restore", "/branch_restore/post_restore/before",
                              _at(restored_post, "before"), _at(restored, "effective")),
                        check("branch restore", "/branch_restore/post_restore/effective",
                              _at(restored_post, "effective"), _at(restored, "effective")),
                        check("branch restore", "/branch_restore/post_restore/resident_operands",
                              _at(restored_post, "resident_operands"),
                              _at(restored, "resident_operands")),
                    ]
                    branch_ok = all(branch_checks) and branch_ok
                    prior_operands = _at(restored_post, "resident_operands")
                    prior_effective = _at(restored_post, "effective")
                    admission_ok = branch_ok
                admitted_prepared = _at(admission, "prepare")
                admitted = _at(admission, "receiver")
                expected_transaction = _at(row, "transaction_id")
                expected_payload = _at(row, "sender_payload")
                expected_effective = _at(row, "sender_decoded_bf16")
                admission_prepared_ok = prepare_checks(
                    "expected IPC admission", "/expected_update_ipc/prepare", admitted_prepared,
                    pid=initial_pid, epoch=1, transaction=expected_transaction,
                    before_operands=prior_operands, shape=_at(expected_payload, "shape"))
                admission_installed_ok = installed_checks(
                    "expected IPC admission", "/expected_update_ipc/receiver", admitted,
                    pid=initial_pid, epoch=1, transaction=expected_transaction,
                    before=prior_effective, effective=expected_effective,
                    values=_at(expected_payload, "values_sha256"),
                    scales=_at(expected_payload, "scales_sha256"))
                admission_ok = admission_ok and admission_prepared_ok and admission_installed_ok
                check("admission to install", _path(*base, "receiver", "before"),
                      _at(recv, "before"), _at(admitted, "effective") if admission_ok else _MISSING)
        decode = _at(row, "rollout_decode")
        generated = _at(decode, "token_ids")
        generated_expected = _positions(prompt, generated)
        generated_positions = _at(decode, "positions")
        check("decode tokens", _path(*base, "rollout_decode", "stage"), _at(decode, "stage"), "actual_greedy_decode")
        check("decode tokens", _path(*base, "rollout_decode", "token_ids"), generated, True,
              valid=lambda x: _tokens(x, 8) and len(x) == 8, reason="invalid generated token ids")
        if _tokens(prompt, 2) and _tokens(generated, 8):
            check("decode prefixes", _path(*base, "rollout_decode", "prefix_sha256"),
                  _at(decode, "prefix_sha256"), [_sha(prompt + generated[:j]) for j in range(8)])
        else:
            check("decode prefixes", _path(*base, "rollout_decode", "prefix_sha256"),
                  _at(decode, "prefix_sha256"), _MISSING)
        if generated_positions is not _MISSING:
            check("generated position binding", _path(*base, "rollout_decode", "positions"),
                  generated_positions, generated_expected)
        generated_binding = (generated_expected is not _MISSING and len(generated_expected) == 8
                             and _at(decode, "prefix_sha256") == [p["prefix_sha256"] for p in generated_expected]
                             and (generated_positions is _MISSING or generated_positions == generated_expected))
        if _tokens(response, 2) and _tokens(generated, 8):
            check("decode tokens", _path(*base, "rollout_decode", "fixed_first_token_match"),
                  _at(decode, "fixed_first_token_match"), generated[0] == response[0])
        for field in ("actor_original_bf16_raw_teacher_forced", "actor_sender_decoded_raw_teacher_forced",
                      "rollout_raw_prefill_teacher_forced", "actor_sender_decoded_on_rollout_decode"):
            value = _at(row, field)
            expected_length = 8 if field == "actor_sender_decoded_on_rollout_decode" else len(response) if _tokens(response, 2) else _MISSING
            check("score token binding", _path(*base, field), value, expected_length,
                  valid=lambda x, n=expected_length: _score_vector(x, n),
                  reason="score count, type, or finiteness does not match tokens")
            if value is not _MISSING:
                numeric.append({"epoch": epoch, "label": label, "path": _path(*base, field), "values": value})
        decode_scores = _at(decode, "raw_selected_logprobs")
        check("score token binding", _path(*base, "rollout_decode", "raw_selected_logprobs"),
              decode_scores, 8, valid=lambda x: _score_vector(x, 8),
              reason="decode score count, type, or finiteness does not match tokens")
        if decode_scores is not _MISSING:
            numeric.append({"epoch": epoch, "label": label,
                            "path": _path(*base, "rollout_decode", "raw_selected_logprobs"),
                            "values": decode_scores})
        tracks = {
            "quantized_fixed_prefill": _compare_scores(
                _at(row, "actor_sender_decoded_raw_teacher_forced"),
                _at(row, "rollout_raw_prefill_teacher_forced"), fixed_binding),
            "original_bf16_fixed_prefill": _compare_scores(
                _at(row, "actor_original_bf16_raw_teacher_forced"),
                _at(row, "rollout_raw_prefill_teacher_forced"), fixed_binding),
            "quantized_greedy_decode": _compare_scores(
                _at(row, "actor_sender_decoded_on_rollout_decode"), decode_scores, generated_binding),
        }
        for track_name, track in tracks.items():
            if track["status"] != "unknown":
                expected_count = 8 if track_name == "quantized_greedy_decode" else len(response)
                if track["count"] != expected_count:
                    tracks[track_name] = {"status": "unknown", "count": 0,
                                          "over_atol_count": None, "max_abs": None,
                                          "reason": "score count does not match bound tokens"}
        numeric_epochs.append({"epoch": epoch, "label": label,
                               "evidence_schema": {"fixed": "position_records" if fixed_positions is not _MISSING else "prefix_arrays",
                                                   "generated": "position_records" if generated_positions is not _MISSING else "prefix_arrays"},
                               "fixed_binding": fixed_binding, "generated_binding": generated_binding,
                               "tracks": tracks})
    if len(rows) >= 2:
        first, repeat = rows[:2]
        for field in ("sender_policy", "sender_decoded_bf16"):
            check("no-op repeat", _path("epochs", 1, field), _at(repeat, field), _at(first, field))
        for field in ("values_sha256", "scales_sha256"):
            check("no-op repeat", _path("epochs", 1, "sender_payload", field),
                  _at(repeat, "sender_payload", field), _at(first, "sender_payload", field))
        check("no-op repeat", _path("epochs", 1, "receiver", "effective"),
              _at(repeat, "receiver", "effective"), _at(first, "receiver", "effective"))
        step = _at(repeat, "optimizer_next_epoch")
        check("source update", "/epochs/1/optimizer_next_epoch/before", _at(step, "before"), _at(repeat, "sender_policy"))
        source_shape = _at(repeat, "sender_policy", "shape")
        check("source update", "/epochs/1/optimizer_next_epoch/after", _at(step, "after"),
              _MISSING if source_shape is _MISSING else True,
              valid=lambda x: _tensor(x, source_shape), reason="invalid updated BF16 tensor")
        before, after = _at(step, "before", "sha256"), _at(step, "after", "sha256")
        check("source update", "/epochs/1/optimizer_next_epoch/after/sha256", after,
              _MISSING if before is _MISSING else True,
              valid=lambda x: x != before, reason="source master did not change")
    if len(rows) >= 3:
        updated, repeat = rows[2], rows[1]
        check("source update", "/epochs/2/sender_policy", _at(updated, "sender_policy"),
              _at(repeat, "optimizer_next_epoch", "after"))
        old_values = _at(repeat, "sender_payload", "values_sha256")
        old_scales = _at(repeat, "sender_payload", "scales_sha256")
        new_values = _at(updated, "sender_payload", "values_sha256")
        new_scales = _at(updated, "sender_payload", "scales_sha256")
        change_evidence = _MISSING if any(v is _MISSING for v in (old_values, old_scales, new_values, new_scales)) else (new_values, new_scales)
        check("epoch change", "/epochs/2/sender_payload", change_evidence, True,
              valid=lambda x: x != (old_values, old_scales), reason="quantized payload did not change")
        old_effective = _at(repeat, "receiver", "effective", "sha256")
        new_effective = _at(updated, "receiver", "effective", "sha256")
        check("epoch change", "/epochs/2/receiver/effective/sha256", new_effective,
              _MISSING if old_effective is _MISSING else True,
              valid=lambda x: x != old_effective,
              reason="worker effective weight did not change")
    if _at(receipt, "expected_update_ipc") is not _MISSING or _at(receipt, "branch_restore") is not _MISSING:
        def timeline(item: dict) -> int:
            path = item["path"]
            if path.startswith("/epochs/0/"):
                return 10
            if path.startswith("/epochs/1/"):
                return 20
            if path.startswith("/branch_restore/"):
                return 30
            if path.startswith("/expected_update_ipc"):
                return 40
            if path.startswith("/epochs/2/"):
                return 50
            return 0
        findings.sort(key=timeline)
    status = "fault" if any(x["status"] == "fault" for x in findings) else "unknown" if findings else "healthy"
    primary_tracks = [track for item in numeric_epochs for name, track in item["tracks"].items()
                      if name in ("quantized_fixed_prefill", "quantized_greedy_decode")]
    parity_status = ("unknown" if len(primary_tracks) != 6 or any(track["status"] == "unknown" for track in primary_tracks)
                     else "over_atol" if any(track["status"] == "over_atol" for track in primary_tracks)
                     else "within_atol")
    first = findings[0] if findings else None
    earliest = None
    if first:
        earliest = {"status": first["status"], "boundary": first["boundary"], "path": first["path"]}
        match = re.match(r"^/epochs/(\d+)(?:/|$)", first["path"])
        if match:
            epoch_value = _at(receipt, "epochs", int(match.group(1)), "epoch")
            if epoch_value is not _MISSING:
                earliest["epoch"] = epoch_value
        elif first["path"].startswith("/branch_restore"):
            earliest["epoch"] = 0
        elif first["path"].startswith("/expected_update_ipc"):
            earliest["epoch"] = 1
    scope = ("one live TP1 verl IPC plus post-refit hook receipt; software MXFP8 materialized to BF16; "
             "no native-kernel, production-PPO, or causal-root claim" if
             _at(receipt, "expected_update_ipc") is not _MISSING or _at(receipt, "branch_restore") is not _MISSING else
             "one software-MXFP8-to-BF16 TP1 worker receipt; no native-kernel, production-sync, or causal-root claim")
    return {"schema": 1, "status": status, "scope": scope,
            "source_path": source_path,
            "earliest_boundary": earliest,
            "findings": findings, "numeric_readings": numeric,
            "numeric_parity_status": parity_status,
            "numeric_parity": {"status": parity_status, "atol": _ATOL,
                               "primary_tracks": ["quantized_fixed_prefill", "quantized_greedy_decode"],
                               "epochs": numeric_epochs}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    try:
        raw = args.receipt.read_bytes()
        receipt = json.loads(raw)
    except (OSError, ValueError) as exc:
        print(json.dumps({"schema": 1, "status": "unknown", "source_path": str(args.receipt),
                          "detail": f"receipt unavailable or invalid JSON: {exc}"}, sort_keys=True))
        return
    result = inspect(receipt, str(args.receipt))
    result["source_sha256"] = hashlib.sha256(raw).hexdigest()
    print(json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
