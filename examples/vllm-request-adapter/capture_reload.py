"""Record Qwen2 PiSSA weights consumed by the same vLLM adapter ID after reload."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import uuid

import torch

from capture_pissa import ADAPTER_ID, PROMPTS, RequestAdapterWorker


SCOPE = "vllm_v2_qwen2_qproj_lora_ab_bf16_tp1"
FILES = ("adapter_config.json", "adapter_model.safetensors")


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def artifact(path):
    return digest({name: sha256((path / name).read_bytes()).hexdigest() for name in FILES})


def tensor_record(tensor):
    if tensor.ndim != 2 or tensor.dtype != torch.bfloat16:
        raise ValueError("expected a BF16 matrix")
    cpu = tensor.detach().cpu().contiguous()
    return {"shape": list(cpu.shape), "dtype": "bfloat16", "sha256": sha256(cpu.view(torch.uint8).numpy()).hexdigest()}


def prepare_reference(source, next_path):
    from safetensors.torch import load_file, save_file

    config = json.loads((source / FILES[0]).read_text())
    if (config["r"] != 8 or config["lora_alpha"] != 8 or config["target_modules"] != ["q_proj"]
            or config["use_rslora"] or config["use_dora"] or config["rank_pattern"] or config["alpha_pattern"]):
        raise ValueError("expected the fixed rank-8 q_proj PiSSA layout and unit scaling")
    tensors = load_file(source / FILES[1], device="cpu")
    nxt = {}
    reference = {"A": {}, "B": {}}
    for name, tensor in tensors.items():
        match = re.fullmatch(r"base_model\.model\.(model\.layers\.\d+\.self_attn)\.q_proj\.lora_([AB])\.weight", name)
        if match is None:
            raise ValueError(f"unexpected checkpoint tensor {name}")
        layer, kind = match.groups()
        key = f"{layer}.q_proj.lora_{kind}"
        nxt[name] = -tensor if kind == "B" else tensor
        reference["A"][key] = tensor_record(tensor.to(torch.bfloat16))
        reference["B"][key] = tensor_record(nxt[name].to(torch.bfloat16))
    if not reference["A"] or reference["A"] == reference["B"]:
        raise ValueError("the planned versions do not have distinct GPU-layout weights")
    next_path.mkdir()
    (next_path / FILES[0]).write_bytes((source / FILES[0]).read_bytes())
    save_file(nxt, next_path / FILES[1], metadata={"format": "pt"})
    paths = {"A": source, "B": next_path}
    bindings = {version: {
        "version": version, "artifact_sha256": artifact(path),
        "weights_sha256": digest(reference[version]), "scope": SCOPE,
    } for version, path in paths.items()}
    return paths, bindings, reference


class ReloadWorker(RequestAdapterWorker):
    """Use the observed Punica slot for an independent post-forward byte readback."""

    def start_reload_capture(self):
        RequestAdapterWorker.start_adapter_capture(self)
        runner = self.model_runner
        capture = self._request_adapter_capture[0]
        manager = runner.lora_manager._adapter_manager

        def snapshot(_model, _args, _kwargs, _output):
            if not capture["rows"]:
                return
            row = capture["rows"][-1]
            if "weight_snapshot" in row:
                return
            request = runner.lora_state.lora_requests.get(row["request_id"])
            slots = set(row["slot_indices"])
            if request is None or len(slots) != 1 or -1 in slots:
                raise ValueError("initial prefill did not use one occupied adapter slot")
            slot, = slots
            records = {}
            for module_name, module in manager.modules.items():
                if not re.fullmatch(r"model\.layers\.\d+\.self_attn\.qkv_proj", module_name):
                    continue
                for kind, stacked in (("A", module.lora_a_stacked), ("B", module.lora_b_stacked)):
                    if module.tp_size != 1 or len(stacked) != 3 or not stacked[0].is_cuda:
                        raise ValueError("unexpected QKV shard or storage layout")
                    key = f"{module_name.removesuffix('.qkv_proj')}.q_proj.lora_{kind}"
                    records[key] = tensor_record(stacked[0][slot, 0])
            if not records:
                raise ValueError("worker supplied no q_proj CUDA weights")
            row["scheduled_artifact_sha256"] = artifact(Path(request.lora_path))
            row["weight_snapshot"] = {"slot": slot, "scope": SCOPE, "sha256": digest(records), "tensors": records}

        self._reload_capture_handle = runner.model.register_forward_hook(snapshot, with_kwargs=True)

    def finish_reload_capture(self):
        try:
            self._reload_capture_handle.remove()
        finally:
            del self._reload_capture_handle
            rows = RequestAdapterWorker.finish_adapter_capture(self)
        return rows


def capture(llm, params, request, prompt, run_id, update, plan, output):
    registered = sorted(llm.llm_engine.list_loras())
    llm.collective_rpc("start_reload_capture")
    try:
        [response] = llm.generate([{"prompt_token_ids": prompt}], params, lora_request=request, use_tqdm=False)
    finally:
        [rows] = llm.collective_rpc("finish_reload_capture")
    if (len(rows) != 1 or rows[0]["request_id"] != response.request_id
            or rows[0]["positions"] != list(range(len(prompt)))):
        raise ValueError("worker observation does not bind to this request and complete prefill")
    row = rows[0]
    identity = {"run_id": run_id, "update_id": update, "request_id": response.request_id,
                "worker_rank": row["worker_rank"]}
    receipt = {
        "schema": "rollout-request-adapter/v2", **identity, "expected_adapter_id": ADAPTER_ID,
        "prefill_token_count": len(prompt), "adapter_binding": plan,
        "registration": {**identity, "adapter_ids": registered},
        "request": {**identity, "adapter_id": row["scheduled_adapter_id"]},
        "request_artifact": {**identity, "sha256": row["scheduled_artifact_sha256"]},
        "execution": {**identity, "source": "vllm_v2_punica_gpu_slots",
                      **{key: row[key] for key in ("positions", "slot_indices", "slot_adapter_ids")}},
        "execution_weights": {**identity, **{key: row["weight_snapshot"][key] for key in ("slot", "scope", "sha256")}},
    }
    score = response.prompt_logprobs[-1][prompt[-1]].logprob
    if not math.isfinite(score) or registered != [ADAPTER_ID] or row["token_adapter_ids"] != [ADAPTER_ID] * len(prompt):
        raise ValueError("expected finite logprob and the same visible adapter ID throughout")
    name = f"{update}-{response.request_id}.json"
    (output / name).write_text(json.dumps(receipt, indent=2) + "\n")
    return {"receipt": name, "worker": row, "prompt_sha256": digest(prompt), "logprob": score}


def main():
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if vllm.__version__ != "0.33.0" or os.environ.get("VLLM_DISABLE_REQUEST_ID_RANDOMIZATION") != "1":
        raise RuntimeError("use the pinned isolated vLLM runtime")
    args.output.mkdir(parents=True, exist_ok=True)
    paths, bindings, reference = prepare_reference(args.assets / "adapter", args.output / "adapter-b")
    (args.output / "manifest.json").write_text(json.dumps(
        {"vllm": vllm.__version__, "adapter_id": ADAPTER_ID, "bindings": bindings,
         "checkpoint_normalized_tensors": reference}, indent=2) + "\n")
    engine = LLM(model=str(args.assets / "residual"), dtype="bfloat16", enable_lora=True, max_lora_rank=8,
                 enforce_eager=True, enable_prefix_caching=False, max_model_len=128, gpu_memory_utilization=0.32,
                 worker_extension_cls="capture_reload.ReloadWorker")
    params = SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0)
    tokenizer = engine.get_tokenizer()
    prompts = [tokenizer.encode(prompt, add_special_tokens=False) for prompt in PROMPTS]
    run = "a800-lora-reload-" + (os.environ.get("SLURM_JOB_ID") or uuid.uuid4().hex)
    requests = {version: LoRARequest("pissa-runcheck", ADAPTER_ID, str(path)) for version, path in paths.items()}
    rows = {}
    for update, intended, active in (("healthy-a", "A", "A"), ("stale-a", "B", "A"),
                                      ("repaired-b", "B", "B"), ("fresh-load-b", "B", "B")):
        if update == "healthy-a":
            engine.llm_engine.add_lora(requests["A"])
        elif update == "repaired-b":
            engine.llm_engine.add_lora(LoRARequest("pissa-runcheck", ADAPTER_ID, str(paths["B"]), load_inplace=True))
        elif update == "fresh-load-b":
            engine.llm_engine.remove_lora(ADAPTER_ID)
            engine.llm_engine.add_lora(requests["B"])
        rows[update] = [capture(engine, params, requests[intended], prompt, run, update,
                                bindings[intended], args.output) for prompt in prompts]
        for outcome in rows[update]:
            worker = outcome["worker"]
            if worker["scheduled_artifact_sha256"] != bindings[intended]["artifact_sha256"]:
                raise ValueError(f"{update}: worker scheduled an unexpected adapter artifact")
            actual = worker["weight_snapshot"]["tensors"]
            if actual != reference[active]:
                missing = set(reference[active]) - set(actual)
                different = [key for key in actual if actual[key] != reference[active].get(key)]
                raise ValueError(f"{update}: GPU q_proj weights differ from {active}; missing={sorted(missing)}, different={different}")
    scores = {name: [row["logprob"] for row in arm] for name, arm in rows.items()}
    if scores["healthy-a"] != scores["stale-a"] or scores["repaired-b"] != scores["fresh-load-b"]:
        raise ValueError("old-weight and repaired controls disagree with the independent references")
    delta = max(abs(a - b) for a, b in zip(scores["stale-a"], scores["repaired-b"], strict=True))
    if delta <= 1e-3:
        raise ValueError("versions did not separate fixed-token behavior")
    for version, path in paths.items():
        if artifact(path) != bindings[version]["artifact_sha256"]:
            raise ValueError("adapter artifacts changed during capture")
    (args.output / "observations.json").write_text(json.dumps(
        {"bindings": bindings, "max_stale_vs_repaired_logprob_delta": delta, "arms": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
