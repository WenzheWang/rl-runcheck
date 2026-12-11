"""Capture initial prefill LoRA routing on a pinned vLLM V2 CUDA worker."""

import argparse
import ast
from hashlib import sha1, sha256
import json
import math
import os
from pathlib import Path
import uuid


UPSTREAM_BLOB = "5374bcea09e4dac627c41e18dede313bc0cab9ed"
ADAPTER_ID = 8
PROMPTS = ("2 + 2 =", "The capital of France is", "Complete the sequence: 1, 2, 3, 4")


class RequestAdapterWorker:
    """Bounded worker extension for vLLM 0.33 V2, eager, TP1 and one request."""

    def start_adapter_capture(self):
        if hasattr(self, "_request_adapter_capture"):
            raise RuntimeError("adapter capture is already armed")
        runner = self.model_runner
        state = runner.lora_state
        original = state.make_lora_inputs
        manager = runner.lora_manager._adapter_manager
        wrappers = list(manager.punica_wrapper_mapping.values())
        if len(wrappers) != 1:
            raise RuntimeError("expected one language Punica wrapper")
        wrapper = wrappers[0]
        capture = {"pending": None, "rows": []}

        def make_inputs(req_ids, idx_mapping, scheduled_tokens):
            result = original(req_ids, idx_mapping, scheduled_tokens)
            if len(req_ids) != 1:
                raise RuntimeError("expected one request in the capture window")
            request_id = req_ids[0]
            request = state.lora_requests.get(request_id)
            capture["pending"] = (request_id, int(scheduled_tokens[0]),
                                  request.lora_int_id if request is not None else None)
            return result

        def on_forward(_model, _args, kwargs, _output):
            pending = capture["pending"]
            if pending is None:
                return
            request_id, count, scheduled_id = pending
            capture["pending"] = None
            positions = kwargs["positions"][:count].detach().cpu().tolist()
            slots = wrapper.token_lora_indices.detach().cpu().tolist()
            if len(slots) != count:
                raise RuntimeError("GPU routing metadata does not cover the scheduled tokens")
            layout = list(manager.lora_index_to_id)
            if any(slot < -1 or slot >= len(layout) or (slot >= 0 and layout[slot] is None) for slot in slots):
                raise RuntimeError("GPU routing references an unknown adapter slot")
            capture["rows"].append({
                "request_id": request_id, "worker_rank": self.rank, "positions": positions,
                "scheduled_adapter_id": scheduled_id, "slot_indices": slots, "slot_adapter_ids": layout,
                "token_adapter_ids": [None if slot == -1 else layout[slot] for slot in slots],
            })

        handle = runner.model.register_forward_hook(on_forward, with_kwargs=True)
        self._request_adapter_capture = (capture, state, original, handle)
        state.make_lora_inputs = make_inputs

    def finish_adapter_capture(self):
        capture, state, original, handle = self._request_adapter_capture
        try:
            return capture["rows"]
        finally:
            handle.remove()
            state.make_lora_inputs = original
            del self._request_adapter_capture


def faulty_request_gate(path, registered):
    data = path.read_bytes()
    if sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != UPSTREAM_BLOB:
        raise ValueError("unexpected AutoRLBench rollout dispatcher source")
    matches = [node.value for node in ast.walk(ast.parse(data)) if isinstance(node, ast.Assign)
               and any(isinstance(target, ast.Name) and target.id == "lora_loaded" for target in node.targets)]
    if len(matches) != 1 or ast.unparse(matches[0]) != "VLLM_LORA_NAME in loaded_loras":
        raise ValueError("unexpected original PiSSA gate")
    expression = compile(ast.Expression(matches[0]), str(path), "eval")
    return eval(expression, {"__builtins__": {}},
                {"VLLM_LORA_NAME": "pissa-runcheck", "loaded_loras": set(registered)})


def collect(llm, params, output, run_id, arm, tokens, adapter, attach):
    selected = adapter if attach else None
    registered = sorted(llm.llm_engine.list_loras())
    llm.collective_rpc("start_adapter_capture")
    try:
        [response] = llm.generate([{"prompt_token_ids": tokens}], params, lora_request=selected, use_tqdm=False)
    finally:
        [observations] = llm.collective_rpc("finish_adapter_capture")
    if (len(observations) != 1 or observations[0]["request_id"] != response.request_id
            or observations[0]["positions"] != list(range(len(tokens)))):
        raise ValueError("worker observation does not bind to the single initial prefill request")
    observed = observations[0]
    expected = None if arm == "explicit_base" else adapter.lora_int_id
    identity = {"run_id": run_id, "update_id": "pissa-loaded-1", "request_id": response.request_id,
                "worker_rank": observed["worker_rank"]}
    receipt = {
        "schema": "rollout-request-adapter/v1", **identity, "expected_adapter_id": expected,
        "prefill_token_count": len(tokens),
        "registration": {**identity, "adapter_ids": registered},
        "request": {**identity, "adapter_id": observed["scheduled_adapter_id"]},
        "execution": {**identity, "source": "vllm_v2_punica_gpu_slots",
                      **{key: observed[key] for key in ("positions", "slot_indices", "slot_adapter_ids")}},
    }
    if observed["scheduled_adapter_id"] != (adapter.lora_int_id if attach else None):
        raise ValueError("client dispatch and scheduler disagree before the prefill")
    score = response.prompt_logprobs[-1][tokens[-1]].logprob
    if not math.isfinite(score):
        raise ValueError("nonfinite fixed-token logprob")
    name = f"{arm}-{response.request_id}.json"
    (output / name).write_text(json.dumps(receipt, indent=2) + "\n")
    return {"receipt": name, "worker": observed, "prompt_token_ids_sha256":
            sha256(json.dumps(tokens).encode()).hexdigest(), "target_token": tokens[-1], "logprob": score}


def main():
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if vllm.__version__ != "0.33.0" or os.environ.get("VLLM_DISABLE_REQUEST_ID_RANDOMIZATION") != "1":
        raise RuntimeError("use the pinned runtime and an isolated LLM with exact request IDs")
    args.output.mkdir(parents=True, exist_ok=True)
    run_id = "a800-pissa-" + (os.environ.get("SLURM_JOB_ID") or uuid.uuid4().hex)
    llm = LLM(model=str(args.assets / "residual"), dtype="bfloat16", enable_lora=True, max_lora_rank=8,
              enforce_eager=True, enable_prefix_caching=False, max_model_len=128, gpu_memory_utilization=0.32,
              worker_extension_cls="capture_pissa.RequestAdapterWorker")
    adapter = LoRARequest("pissa-runcheck", ADAPTER_ID, str(args.assets / "adapter"))
    llm.llm_engine.add_lora(adapter)
    ids = sorted(llm.llm_engine.list_loras())
    fault = faulty_request_gate(args.upstream, ids)
    fixed = ADAPTER_ID in ids
    if fault or not fixed:
        raise ValueError("original and repaired dispatcher did not separate control branches")
    params = SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0)
    tokenizer = llm.get_tokenizer()
    scores = {}
    for arm, attach in (("healthy", True), ("fault", fault), ("repaired", fixed), ("explicit_base", False)):
        scores[arm] = [collect(llm, params, args.output, run_id, arm,
                               tokenizer.encode(text, add_special_tokens=False), adapter, attach)
                       for text in PROMPTS]
    (args.output / "observations.json").write_text(json.dumps(
        {"source_git_blob": UPSTREAM_BLOB, "vllm": vllm.__version__, "arms": scores}, indent=2) + "\n")


if __name__ == "__main__":
    main()
