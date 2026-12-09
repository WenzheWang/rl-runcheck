"""Measure an isolated two-factor BF16 experiment on a sealed A800 trajectory."""

from contextlib import suppress
from hashlib import sha256
import json
from pathlib import Path
import sys

from fixed_capture import expected_weights


def file_hash(path):
    result = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def admit(prepared, archive, archive_hash):
    admission = json.loads((prepared / "admission.json").read_bytes())
    old = json.loads(archive.read_bytes())
    fixture_path = prepared / "fixture.json"
    model_dir = prepared / "model"
    if file_hash(archive) != archive_hash or file_hash(fixture_path) != admission["fixture_sha256"]:
        raise ValueError("sealed observations or fixture changed")
    if any(old[key] != admission[key] for key in ("checkpoint_sha256", "fixture_sha256")):
        raise ValueError("sealed observations and model admission disagree")
    files = admission["weight_files"] + admission["metadata_files"]
    if {entry["name"] for entry in files} != {p.name for p in model_dir.iterdir() if p.is_file()}:
        raise ValueError("sealed model inventory changed")
    for entry in files:
        if file_hash(model_dir / entry["name"]) != entry["sha256"]:
            raise ValueError("sealed model digest changed")
    prompt = json.loads(fixture_path.read_bytes())["prompt_ids"]
    tokens = old["paths"]["decode"]["token_ids"]
    if len(tokens) != 8:
        raise ValueError("expected the frozen eight-token response")
    prefixes = [sha256(json.dumps(prompt + tokens[:j]).encode()).hexdigest() for j in range(len(tokens))]
    if prefixes != old["paths"]["decode"]["prefix_sha256"]:
        raise ValueError("sealed scored prefixes changed")
    return admission, old, prompt, tokens


def maximum_delta(left, right):
    return max(abs(a - b) for a, b in zip(left, right, strict=True))


def scores(logits, tokens, vocab):
    import torch

    targets = torch.tensor(tokens, dtype=torch.long, device=logits.device)
    rows = torch.arange(len(tokens), device=logits.device)
    return torch.log_softmax(logits[:, :vocab].float(), dim=-1)[rows, targets].tolist()


def score_actor(actor, prompt, tokens, vocab, align):
    import torch
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    norms = [mod for mod in actor.modules() if isinstance(mod, Qwen3RMSNorm)]
    calls = []

    def change(norm, original):
        def forward(inputs):
            if inputs.dtype != torch.bfloat16 or norm.weight.dtype != torch.bfloat16:
                raise ValueError("unexpected actor RMSNorm precision")
            x = inputs.float()
            normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + norm.variance_epsilon)
            stock = norm.weight * normalized.to(inputs.dtype)
            if not torch.equal(original(inputs), stock):
                raise ValueError("native actor RMSNorm disagrees with the stock casting formula")
            calls.append(1)
            return (normalized * norm.weight.float()).to(inputs.dtype)
        return forward

    originals = [(norm, norm.forward) for norm in norms]
    try:
        if align:
            for norm, original in originals:
                norm.forward = change(norm, original)
        with torch.inference_mode():
            ids = torch.tensor([prompt + tokens], device="cuda")
            logits = actor(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
            result = scores(logits[0, len(prompt) - 1:-1], tokens, vocab)
    finally:
        if align:
            for norm, original in originals:
                norm.forward = original
    if align and (not norms or len(calls) != len(norms)):
        raise ValueError("the RMSNorm intervention missed an actor module")
    return result, len(calls)


def run(prepared, archive, archive_hash, out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import vllm
    from vllm import LLM, SamplingParams

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (8, 0):
        raise ValueError("requires a scheduler-selected SM80 GPU")
    admission, old, prompt, tokens = admit(prepared, archive, archive_hash)
    sequence = prompt + tokens
    trajectory = sha256(json.dumps({"prompt_ids": prompt, "response_ids": tokens},
                                  sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    model_dir = prepared / "model"
    vocab = len(AutoTokenizer.from_pretrained(model_dir, local_files_only=True))
    if vocab != admission["effective_vocab"] or max(sequence) >= vocab:
        raise ValueError("effective vocabulary changed")
    out.mkdir(mode=0o700)
    llm = LLM(model=str(model_dir), dtype="bfloat16", tensor_parallel_size=1,
              gpu_memory_utilization=0.25, max_model_len=256, max_num_batched_tokens=256,
              max_num_seqs=1, enforce_eager=True, enable_prefix_caching=False,
              logprobs_mode="raw_logprobs", seed=17, disable_log_stats=True, enable_trace_replay=True,
              worker_extension_cls="ablation_worker.AblationWorker")
    actor = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16,
                                               attn_implementation="sdpa", local_files_only=True).eval().cuda()
    [weights] = llm.collective_rpc("check_activated_weights", args=(expected_weights(actor),))
    if any(weights[key] for key in ("missing", "extra", "mismatched")) or not weights["runner_uses_v2_prompt_rows"]:
        raise ValueError("weights or V2 runner differ from admission")
    print(f"active_parameters={weights['matched_parameters']}", flush=True)

    def capture(label, phase, align=False, force=True):
        is_prefill = phase == "prefill"
        inputs = sequence if is_prefill else prompt
        llm.collective_rpc("begin_ablation", args=(phase, sequence, len(prompt), align))
        llm.collective_rpc("start_logit_capture", args=(len(sequence) if is_prefill else 1,
                                                      1 if is_prefill else len(tokens), vocab))
        params = SamplingParams(temperature=0, top_p=1, top_k=-1, ignore_eos=True, detokenize=False,
                                max_tokens=1 if is_prefill else len(tokens), logprobs=None if is_prefill else 0,
                                prompt_logprobs=0 if is_prefill else None,
                                trace_decode_token_ids=tokens if not is_prefill and force else None)
        path = out / f"{label}-{phase}-logits.pt"
        try:
            [answer] = llm.generate([{"prompt_token_ids": inputs}], params, use_tqdm=False)
            [receipt] = llm.collective_rpc("finish_logit_capture", args=(str(path),))
            [counters] = llm.collective_rpc("end_ablation")
        except Exception:
            with suppress(Exception):
                llm.collective_rpc("abort_logit_capture")
                llm.collective_rpc("end_ablation", args=(False,))
            raise
        if list(answer.prompt_token_ids) != inputs or receipt["worker_pid"] != weights["worker_pid"]:
            raise ValueError("captured a different request or worker")
        logits = torch.load(path, weights_only=True, map_location="cpu")
        if is_prefill:
            logits = logits[len(prompt) - 1:-1]
            native = [float(answer.prompt_logprobs[len(prompt) + j][token].logprob)
                      for j, token in enumerate(tokens)]
        else:
            item = answer.outputs[0]
            if list(item.token_ids) != tokens:
                raise ValueError("decode did not follow the frozen token sequence")
            native = [float(row[token].logprob) for token, row in zip(tokens, item.logprobs, strict=True)]
        residual = maximum_delta(scores(logits, tokens, vocab), native)
        if residual > 2e-5:
            raise ValueError(f"{label}/{phase}: native logprob residual {residual}")
        return native, {**counters, "native_score_residual": residual}

    # Trace replay is admitted by comparison with the natural decode of the archived trajectory.
    natural, _ = capture("natural", "decode", force=False)
    arms, readbacks, scores_by_arm = {}, {}, {}
    for name, projection, rmsnorm in (("stock", False, False), ("projection", True, False),
                                       ("rmsnorm", False, True), ("both", True, True),
                                       ("stock_repeat", False, False)):
        prefill, prefill_stats = capture(name, "prefill", align=projection)
        decode, decode_stats = capture(name, "decode", align=projection)
        actor_scores, norm_calls = score_actor(actor, prompt, tokens, vocab, rmsnorm)
        scores_by_arm[name] = {"prefill": prefill, "decode": decode, "actor": actor_scores}
        if name != "stock_repeat":
            arms[name] = {"prefill_minus_actor": [a - b for a, b in zip(prefill, actor_scores, strict=True)],
                          "decode_minus_actor": [a - b for a, b in zip(decode, actor_scores, strict=True)]}
        readbacks[name] = {"prefill": prefill_stats, "decode": decode_stats, "actor_rmsnorm_sites": norm_calls}
        print(f"completed_{name}", flush=True)
    stock = scores_by_arm["stock"]
    repeat = scores_by_arm["stock_repeat"]
    repeat_delta = max(maximum_delta(stock[key], repeat[key]) for key in stock)
    archive_delta = max(maximum_delta(stock["decode"], old["paths"]["decode"]["reported_logprobs"]),
                        maximum_delta(stock["prefill"], old["paths"]["decoded_prefix_prefill"]["reported_logprobs"]))
    replay_delta = maximum_delta(stock["decode"], natural)
    if max(repeat_delta, archive_delta, replay_delta) > 2e-5:
        raise ValueError("stock was not reproduced by its repeat, archive, or natural decode")
    # A factor may affect only its intended path; exact equalities expose cross-arm leakage.
    if any(scores_by_arm[a][path] != scores_by_arm[b][path]
           for a, b in (("stock", "rmsnorm"), ("projection", "both"))
           for path in ("prefill", "decode")):
        raise ValueError("actor RMSNorm changed an independent vLLM score")
    if any(scores_by_arm[a]["actor"] != scores_by_arm[b]["actor"]
           for a, b in (("stock", "projection"), ("rmsnorm", "both"))):
        raise ValueError("vLLM projection changed an independent actor score")
    payload = {"schema_version": 1, "checkpoint_sha256": admission["checkpoint_sha256"],
               "trajectory_sha256": trajectory, "repeat_max_abs": repeat_delta, "arms": arms}
    meta = {"archive_max_abs": archive_delta, "native_trace_vs_greedy_max_abs": replay_delta,
            "prompt_rows": len(prompt), "aligned_projection_rows": len(sequence), "vllm": vllm.__version__,
            "torch": torch.__version__, "active_parameters": weights["matched_parameters"], "readbacks": readbacks}
    for path, data in (("ablation", payload), ("readback", meta), ("private-scores", scores_by_arm)):
        (out / f"{path}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps(meta, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2]).resolve(strict=True), sys.argv[3],
        Path(sys.argv[4]).resolve())
