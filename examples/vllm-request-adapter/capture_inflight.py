"""Step a pinned vLLM request across a same-ID LoRA replacement."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import uuid

from capture_reload import ADAPTER_ID, PROMPTS, SCOPE, digest, prepare_reference


ARMS = ("fixed-a", "stale-a", "repaired-b", "evict-reload-b")
TOKENS = 5
SWITCH = 2


def run_request(llm, params, requests, arm, prompt):
    engine = llm.llm_engine
    request_id = arm
    if engine.has_unfinished_requests():
        raise RuntimeError("the previous request is still active")
    if ADAPTER_ID in engine.list_loras():
        engine.remove_lora(ADAPTER_ID)
    if not engine.add_lora(requests["A"]):
        raise RuntimeError("could not load A before starting the request")
    llm.collective_rpc("start_reload_capture")
    outputs = []
    transition = None
    try:
        admitted = engine.add_request(request_id, {"prompt_token_ids": prompt}, params, lora_request=requests["A"])
        if admitted != request_id:
            raise ValueError("frontend and runner must share the exact request ID")
        for index in range(TOKENS):
            if index == SWITCH and arm != "fixed-a":
                if not engine.has_unfinished_requests():
                    raise RuntimeError("no in-flight request at the replacement boundary")
                if arm == "evict-reload-b" and not engine.remove_lora(ADAPTER_ID):
                    raise RuntimeError("failed to evict A while the request was in flight")
                request = requests["force-b" if arm == "repaired-b" else "B"]
                if not engine.add_lora(request) or not engine.has_unfinished_requests():
                    raise RuntimeError("replacement failed or the request did not survive it")
                if engine.list_loras() != {ADAPTER_ID}:
                    raise RuntimeError("replacement changed the registered adapter identity")
                transition = index
            [response] = engine.step()
            if response.request_id != request_id or response.finished != (index == TOKENS - 1):
                raise ValueError("unexpected request identity or lifetime")
            [choice] = response.outputs
            [token] = choice.token_ids
            [scores] = choice.logprobs
            logprob = scores[token].logprob
            if not math.isfinite(logprob):
                raise ValueError("nonfinite sampled-token logprob")
            outputs.append({"token_id": token, "logprob": logprob})
    finally:
        [forward_rows] = llm.collective_rpc("finish_reload_capture")
    return forward_rows, outputs, transition


def main():
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from vllm.sampling_params import RequestOutputKind

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    flags = (os.environ.get("VLLM_DISABLE_REQUEST_ID_RANDOMIZATION"),
             os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING"))
    if vllm.__version__ != "0.33.0" or flags != ("1", "0"):
        raise RuntimeError("use pinned vLLM V2 in-process stepping and exact request IDs")
    args.output.mkdir(parents=True, exist_ok=True)
    paths, bindings, normalized = prepare_reference(args.assets / "adapter", args.output / "adapter-b")
    llm = LLM(model=str(args.assets / "residual"), dtype="bfloat16", enable_lora=True, max_lora_rank=8,
              enforce_eager=True, enable_prefix_caching=False, max_model_len=128, gpu_memory_utilization=0.32,
              async_scheduling=False, worker_extension_cls="capture_reload.ReloadWorker")
    if type(llm.llm_engine.engine_core).__name__ != "InprocClient":
        raise RuntimeError("the engine must advance only when the driver calls step")
    params = SamplingParams(temperature=0, max_tokens=TOKENS, ignore_eos=True, logprobs=1,
                            output_kind=RequestOutputKind.DELTA)
    prompt = llm.get_tokenizer().encode(PROMPTS[1], add_special_tokens=False)
    run_id = "a800-inflight-" + (os.environ.get("SLURM_JOB_ID") or uuid.uuid4().hex)
    requests = {v: LoRARequest("pissa-runcheck", ADAPTER_ID, str(path)) for v, path in paths.items()}
    requests["force-b"] = LoRARequest("pissa-runcheck", ADAPTER_ID, str(paths["B"]), load_inplace=True)
    receipts, records = {}, {}
    for arm in ARMS:
        forwards, outputs, transition = run_request(llm, params, requests, arm, prompt)
        if len(forwards) != TOKENS:
            raise ValueError("expected exactly one full prefill and four decode forwards")
        tokens = []
        for index, (row, output) in enumerate(zip(forwards, outputs, strict=True)):
            positions = list(range(len(prompt))) if index == 0 else [len(prompt) + index - 1]
            active_version = "B" if index >= SWITCH and arm in ("repaired-b", "evict-reload-b") else "A"
            weights = row["weight_snapshot"]
            if (row["request_id"] != arm or row["positions"] != positions or row["worker_rank"] != 0
                    or row["scheduled_adapter_id"] != ADAPTER_ID or row["token_adapter_ids"] != [ADAPTER_ID] * len(positions)
                    or row["scheduled_artifact_sha256"] != bindings["A"]["artifact_sha256"]
                    or weights["tensors"] != normalized[active_version] or weights["scope"] != SCOPE):
                raise ValueError(f"{arm} token {index}: captured execution disagrees with the intended control")
            tokens.append({"index": index, "run_id": run_id, "request_id": arm, "worker_rank": row["worker_rank"],
                           **{key: row[key] for key in ("positions", "slot_indices", "slot_adapter_ids",
                                                      "scheduled_adapter_id", "scheduled_artifact_sha256")},
                           "weight_slot": weights["slot"], "weights_sha256": weights["sha256"], **output})
        receipt = {"schema": "rollout-adapter-stream/v1", "run_id": run_id, "request_id": arm, "worker_rank": 0,
                   "adapter_id": ADAPTER_ID, "scope": SCOPE, "prompt_token_count": len(prompt),
                   "initial_artifact_sha256": bindings["A"]["artifact_sha256"],
                   "expected_versions": ["A"] * (TOKENS if arm == "fixed-a" else SWITCH)
                   + (["B"] * (TOKENS - SWITCH) if arm != "fixed-a" else []),
                   "version_weights": {v: b["weights_sha256"] for v, b in bindings.items()}, "tokens": tokens}
        path = args.output / f"{arm}.json"
        path.write_text(json.dumps(receipt, indent=2) + "\n")
        receipts[arm] = receipt
        records[arm] = {"transition_before_index": transition, "worker": forwards, "outputs": outputs,
                        "receipt_sha256": sha256(path.read_bytes()).hexdigest()}
    control = {arm: [(row["token_id"], row["logprob"]) for row in rcpt["tokens"]] for arm, rcpt in receipts.items()}
    if (control["fixed-a"] != control["stale-a"] or control["repaired-b"] != control["evict-reload-b"]
            or control["fixed-a"][:SWITCH] != control["repaired-b"][:SWITCH]
            or control["stale-a"][SWITCH:] == control["repaired-b"][SWITCH:]):
        raise ValueError("paired token outputs do not reproduce the intended controls")
    (args.output / "observations.json").write_text(json.dumps(
        {"vllm": vllm.__version__, "scope": SCOPE, "bindings": bindings, "prompt_sha256": digest(prompt),
         "checkpoint_normalized_tensors": normalized, "arms": records}, indent=2) + "\n")


if __name__ == "__main__":
    main()
