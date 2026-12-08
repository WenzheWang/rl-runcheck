#!/usr/bin/env python3
"""Four-rank physical CP2/TP2 teacher-forced Qwen2.5 canary.

Launch with torchrun --standalone --nproc-per-node=4 capture_cptp.py
--model /absolute/local/checkpoint --out /absolute/result.json.

Each CP rank owns three alternating, equal, contiguous sequence blocks. This
blockwise partition is intentional: it keeps NCCL all_gather shapes equal and
puts response positions on both CP ranks. K/V are reassembled in absolute
sequence order; every query uses its absolute RoPE position and an explicit
causal mask. This is full-sequence teacher forcing, not a generation engine,
KV-cache implementation, or a packaged native-CP path. The deliberately
corrupted tail below is an analysis control and never changes model output.
"""

import argparse
import hashlib
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--prompt-tokens", type=int, default=8192)
    p.add_argument("--response-tokens", type=int, default=4096)
    p.add_argument("--query-chunk", type=int, default=128)
    p.add_argument("--logit-chunk", type=int, default=128)
    return p.parse_args()


def mark(label, start):
    if dist.get_rank() == 0:
        torch.cuda.synchronize()
        print(f"[physical_cptp] {label} elapsed_s={time.monotonic()-start:.1f}", flush=True)


def own_positions(cp, block):
    return torch.cat(
        [torch.arange((2 * i + cp) * block, (2 * i + cp + 1) * block)
         for i in range(3)]
    )


def norm(x, weight, eps):
    # Qwen2RMSNorm: accumulation in FP32, cast to input dtype, then weight.
    y = x.float()
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return y.to(x.dtype) * weight


def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


def rope(q, k, positions, head_dim, theta):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=q.device,
                                       dtype=torch.float32) / head_dim))
    freq = positions.float()[:, None] * inv[None, :]
    angles = torch.cat((freq, freq), dim=-1)
    cos, sin = angles.cos().to(q.dtype)[None, None], angles.sin().to(q.dtype)[None, None]
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


def gpu_copy(t, device):
    return t.detach().to(device=device, dtype=torch.bfloat16).contiguous()


def optional_bias(module, lo, hi, device):
    return None if module.bias is None else gpu_copy(module.bias[lo:hi], device)


def make_shards(model, tp, device, heads, kv_heads, head_dim):
    qh, kh = heads // 2, kv_heads // 2
    shards = []
    for layer in model.model.layers:
        a, m = layer.self_attn, layer.mlp
        qlo, qhi = tp * qh * head_dim, (tp + 1) * qh * head_dim
        klo, khi = tp * kh * head_dim, (tp + 1) * kh * head_dim
        mid = m.gate_proj.weight.shape[0] // 2
        ml, mh = tp * mid, (tp + 1) * mid
        shards.append({
            "in_norm": gpu_copy(layer.input_layernorm.weight, device),
            "post_norm": gpu_copy(layer.post_attention_layernorm.weight, device),
            "qw": gpu_copy(a.q_proj.weight[qlo:qhi], device),
            "qb": optional_bias(a.q_proj, qlo, qhi, device),
            "kw": gpu_copy(a.k_proj.weight[klo:khi], device),
            "kb": optional_bias(a.k_proj, klo, khi, device),
            "vw": gpu_copy(a.v_proj.weight[klo:khi], device),
            "vb": optional_bias(a.v_proj, klo, khi, device),
            "ow": gpu_copy(a.o_proj.weight[:, qlo:qhi], device),
            "gate": gpu_copy(m.gate_proj.weight[ml:mh], device),
            "up": gpu_copy(m.up_proj.weight[ml:mh], device),
            "down": gpu_copy(m.down_proj.weight[:, ml:mh], device),
        })
    vocab = model.config.vocab_size
    split = (vocab + 1) // 2
    vlo, vhi = (0, split) if tp == 0 else (split, vocab)
    return {
        "layers": shards,
        "embed": gpu_copy(model.model.embed_tokens.weight[vlo:vhi], device),
        "head": gpu_copy(model.lm_head.weight[vlo:vhi], device),
        "norm": gpu_copy(model.model.norm.weight, device),
        "vocab_range": (vlo, vhi),
    }


def gather_cp(x, cp_group, block, counts):
    parts = [torch.empty_like(x), torch.empty_like(x)]
    dist.all_gather(parts, x.contiguous(), group=cp_group)
    counts["cp_all_gather"] += 1
    return torch.cat([parts[cp][i * block:(i + 1) * block]
                      for i in range(3) for cp in range(2)], dim=0)


def reduce_tp(x, tp_group, counts, key="tp_all_reduce_sum"):
    dist.all_reduce(x, op=dist.ReduceOp.SUM, group=tp_group)
    counts[key] += 1
    return x


def local_embedding(ids, shard, tp_group, counts):
    lo, hi = shard["vocab_range"]
    valid = (ids >= lo) & (ids < hi)
    safe = (ids - lo).clamp(0, hi - lo - 1)
    x = F.embedding(safe, shard["embed"]) * valid[:, None]
    return reduce_tp(x, tp_group, counts)


def local_attention(x, s, positions, all_positions, cp_group, tp_group,
                    block, head_dim, theta, eps, query_chunk, counts):
    residual = x
    h = norm(x, s["in_norm"], eps)
    n = h.shape[0]
    q = F.linear(h, s["qw"], s["qb"]).view(n, -1, head_dim).transpose(0, 1).unsqueeze(0)
    k = F.linear(h, s["kw"], s["kb"]).view(n, -1, head_dim).transpose(0, 1).unsqueeze(0)
    v = F.linear(h, s["vw"], s["vb"]).view(n, -1, head_dim).transpose(0, 1).unsqueeze(0)
    q, k = rope(q, k, positions, head_dim, theta)
    # CP group order is cp=0 then cp=1 for both TP lanes.
    k_all = gather_cp(k.squeeze(0).transpose(0, 1), cp_group, block, counts)
    v_all = gather_cp(v.squeeze(0).transpose(0, 1), cp_group, block, counts)
    k_all = k_all.transpose(0, 1).unsqueeze(0)
    v_all = v_all.transpose(0, 1).unsqueeze(0)
    outputs = []
    for lo in range(0, n, query_chunk):
        hi = min(lo + query_chunk, n)
        mask = (positions[lo:hi, None] >= all_positions[None, :])[None, None]
        # One KV head per TP rank, shared by its seven Q heads. An explicit
        # mask handles noncontiguous local query ownership. SDPA chooses the
        # available CUDA kernel; no assumption about a native CP kernel.
        out = F.scaled_dot_product_attention(
            q[:, :, lo:hi], k_all, v_all, attn_mask=mask,
            dropout_p=0.0, is_causal=False, enable_gqa=True)
        outputs.append(out.squeeze(0).transpose(0, 1).reshape(hi - lo, -1))
    attn = F.linear(torch.cat(outputs, dim=0), s["ow"])
    x = residual + reduce_tp(attn, tp_group, counts)
    residual = x
    h = norm(x, s["post_norm"], eps)
    mlp = F.linear(F.silu(F.linear(h, s["gate"])) * F.linear(h, s["up"]), s["down"])
    return residual + reduce_tp(mlp, tp_group, counts)


def distributed_logprobs(h, qpos, token_ids, shard, tp_group, logit_chunk, counts):
    lo, hi = shard["vocab_range"]
    target = token_ids[qpos + 1]
    selected = []
    for start in range(0, len(qpos), logit_chunk):
        stop = min(start + logit_chunk, len(qpos))
        logits = F.linear(h[start:stop], shard["head"]).float()
        maximum = logits.amax(dim=-1)
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=tp_group)
        counts["tp_all_reduce_max"] += 1
        mass = torch.exp(logits - maximum[:, None]).sum(dim=-1)
        reduce_tp(mass, tp_group, counts)
        t = target[start:stop]
        in_range = (t >= lo) & (t < hi)
        index = (t - lo).clamp(0, hi - lo - 1)
        picked = logits.gather(1, index[:, None]).squeeze(1)
        picked = torch.where(in_range, picked, torch.full_like(picked, -float("inf")))
        dist.all_reduce(picked, op=dist.ReduceOp.MAX, group=tp_group)
        counts["tp_all_reduce_max"] += 1
        selected.append((picked - maximum - mass.log()).cpu())
    return torch.cat(selected).tolist() if selected else []


def reference_logprobs(model, ids, prompt, response, device, chunk, start):
    mark("reference_forward_begin", start)
    model.to(device)
    model.eval()
    with torch.inference_mode():
        hidden = model.model(input_ids=ids[None, :], use_cache=False,
                             return_dict=True).last_hidden_state[0]
        mark("reference_forward_done", start)
        vals = []
        for first in range(prompt - 1, prompt + response - 1, chunk):
            last = min(first + chunk, prompt + response - 1)
            # BF16 lm_head output, FP32 logsumexp. Bound peak logits memory.
            logits = F.linear(hidden[first:last], model.lm_head.weight).float()
            target = ids[first + 1:last + 1]
            vals.extend((logits.gather(1, target[:, None]).squeeze(1)
                         - torch.logsumexp(logits, dim=-1)).cpu().tolist())
        return vals


def summary(errors, query_positions, owners, prompt, response):
    tail_start = prompt + response - 17  # last 16 query positions
    def stats(indices):
        e = [errors[i] for i in indices]
        return {"count": len(e), "mean_abs": sum(e) / len(e) if e else None,
                "max_abs": max(e) if e else None,
                "above_0p001": sum(x > 0.001 for x in e)}
    n = len(errors)
    by_cp = {str(cp): stats([i for i in range(n) if owners[i] == cp])
             for cp in (0, 1)}
    boundary = {}
    for b in (prompt - 1, prompt + response // 2 - 1):
        boundary[str(b)] = stats([i for i, q in enumerate(query_positions)
                                  if b - 8 <= q < b + 8])
    return {"all": stats(range(n)), "by_cp_owner": by_cp,
            "first_16": stats(range(min(16, n))),
            "tail_16": stats(range(max(0, n - 16), n)),
            "boundary_windows": boundary,
            "tail_query_start": tail_start,
            "limits": {"mean_abs": 0.05, "max_abs": 0.30},
            "pass": (sum(errors) / n <= 0.05 and max(errors) <= 0.30) if n else False}


def main():
    args = parse_args()
    start = time.monotonic()
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if world != 4 or local_rank not in range(4):
        raise ValueError("Requires one node and exactly four torchrun ranks")
    torch.cuda.set_device(local_rank)
    if torch.cuda.get_device_capability() != (8, 0) or "A800" not in torch.cuda.get_device_name():
        raise RuntimeError("Admission requires four A800 SM80 GPUs")
    dist.init_process_group("nccl", timeout=timedelta(minutes=45))
    cp, tp = divmod(rank, 2)
    tp_members, cp_members = [2 * cp, 2 * cp + 1], [tp, tp + 2]
    tp_groups = [dist.new_group(ranks=[2 * c, 2 * c + 1], backend="nccl") for c in (0, 1)]
    cp_groups = [dist.new_group(ranks=[t, t + 2], backend="nccl") for t in (0, 1)]
    tp_group, cp_group = tp_groups[cp], cp_groups[tp]
    device = torch.device("cuda", local_rank)
    total = args.prompt_tokens + args.response_tokens
    if min(args.prompt_tokens, args.response_tokens, args.query_chunk, args.logit_chunk) <= 0:
        raise ValueError("All lengths must be positive")
    if total % 6:
        raise ValueError("prompt + response must be divisible by six for equal CP blocks")
    block = total // 6
    mark("nccl_groups_ready", start)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True)
    model.eval()
    cfg = model.config
    heads, kv_heads = cfg.num_attention_heads, cfg.num_key_value_heads
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // heads
    rope_params = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None) or {}
    rope_type = rope_params.get("rope_type", "default")
    theta = rope_params.get("rope_theta", getattr(cfg, "rope_theta", None))
    position_scope = {"model_type": cfg.model_type, "layers": cfg.num_hidden_layers,
                      "hidden": cfg.hidden_size, "heads": heads, "kv_heads": kv_heads,
                      "head_dim": head_dim, "rope_type": rope_type, "rope_theta": theta,
                      "layer_types": sorted(set(getattr(cfg, "layer_types", None) or [])),
                      "max_positions": cfg.max_position_embeddings}
    if (cfg.model_type != "qwen2" or cfg.num_hidden_layers != 24 or
        cfg.hidden_size != 896 or heads != 14 or kv_heads != 2 or head_dim != 64 or
        getattr(cfg, "use_sliding_window", False) or
        "sliding_attention" in position_scope["layer_types"] or
        rope_type != "default" or not isinstance(theta, (float, int)) or theta <= 0 or
        rope_params.get("partial_rotary_factor", 1.0) != 1.0 or
        total > cfg.max_position_embeddings):
        raise RuntimeError(f"Checkpoint does not match admitted Qwen2.5-0.5B scope: {position_scope}")
    shard = make_shards(model, tp, device, heads, kv_heads, head_dim)
    mark("checkpoint_shards_loaded", start)
    ids_cpu = (torch.arange(total, dtype=torch.long) * 104729 + 12345) % cfg.vocab_size
    input_sha256 = hashlib.sha256(ids_cpu.numpy().tobytes()).hexdigest()
    ids = ids_cpu.to(device)
    pos_cpu = own_positions(cp, block)
    pos = pos_cpu.to(device)
    all_pos = torch.arange(total, device=device)
    counts = {"cp_all_gather": 0, "tp_all_reduce_sum": 0,
              "tp_all_reduce_max": 0, "world_all_gather_object": 0}
    with torch.inference_mode():
        h = local_embedding(ids[pos], shard, tp_group, counts)
        for i, layer in enumerate(shard["layers"]):
            h = local_attention(h, layer, pos, all_pos, cp_group, tp_group,
                                block, head_dim, float(theta),
                                float(cfg.rms_norm_eps), args.query_chunk, counts)
            if (i + 1) % 4 == 0:
                mark(f"distributed_layer_{i+1}_of_24", start)
        h = norm(h, shard["norm"], float(cfg.rms_norm_eps))
        score_mask = (pos >= args.prompt_tokens - 1) & (pos < total - 1)
        qpos = pos[score_mask]
        local_lp = distributed_logprobs(h[score_mask], qpos, ids, shard,
                                        tp_group, args.logit_chunk, counts)
    mark("distributed_forward_done", start)
    counts["world_all_gather_object"] += 1
    payload = {"rank": rank, "cp": cp, "tp": tp, "tp_members": tp_members,
               "cp_members": cp_members, "positions": qpos.cpu().tolist(),
               "logprobs": local_lp, "counts": counts.copy(),
               "owned_blocks": [[int(x), int(x + block - 1)]
                                for x in [(2 * i + cp) * block for i in range(3)]]}
    gathered = [None] * 4
    dist.all_gather_object(gathered, payload)
    if rank == 0:
        ref = reference_logprobs(model, ids, args.prompt_tokens,
                                 args.response_tokens, device, args.logit_chunk, start)
        expected = list(range(args.prompt_tokens - 1, total - 1))
        expected_by_cp = {
            owner: [position for position in expected if position // block % 2 == owner]
            for owner in range(2)
        }
        by_position = {}
        for source_rank, item in enumerate(gathered):
            owner, tensor_rank = divmod(source_rank, 2)
            if (item["rank"], item["cp"], item["tp"]) != (source_rank, owner, tensor_rank):
                raise RuntimeError(f"Unexpected identity in response from rank {source_rank}")
            if item["positions"] != expected_by_cp[owner]:
                raise RuntimeError(f"Incomplete or unordered response positions on rank {source_rank}")
            for q, lp in zip(item["positions"], item["logprobs"], strict=True):
                if not math.isfinite(lp):
                    raise RuntimeError(f"Nonfinite rank {source_rank} logprob at query {q}")
                if q in by_position and (by_position[q][1] != item["cp"] or
                                         abs(by_position[q][0] - lp) > 1e-6):
                    raise RuntimeError(f"Ownership or TP replica mismatch at query {q}")
                by_position[q] = (lp, item["cp"])
        if sorted(by_position) != expected:
            raise RuntimeError("Response query ownership is incomplete or duplicated")
        if len(ref) != len(expected) or not all(math.isfinite(lp) for lp in ref):
            raise RuntimeError("Unsharded reference logprobs are incomplete or nonfinite")
        observed = [by_position[q][0] for q in expected]
        owners = [by_position[q][1] for q in expected]
        errors = [abs(a - b) for a, b in zip(observed, ref)]
        max_i = max(range(len(errors)), key=errors.__getitem__)
        positive = summary(errors, expected, owners, args.prompt_tokens,
                           args.response_tokens)
        # Explicit negative control: corrupt only the final 16 collected
        # scalar logprobs. It must fail the same acceptance thresholds.
        negative_values = observed.copy()
        for i in range(max(0, len(negative_values) - 16), len(negative_values)):
            negative_values[i] += 0.5
        negative = summary([abs(a - b) for a, b in zip(negative_values, ref)],
                           expected, owners, args.prompt_tokens, args.response_tokens)
        path = args.model.resolve()
        files = sorted(p for p in path.iterdir() if p.is_file() and
                       (p.suffix == ".safetensors" or p.name in
                        ("config.json", "model.safetensors.index.json")))
        identity = [{"name": p.name, "bytes": p.stat().st_size,
                     "mtime_ns": p.stat().st_mtime_ns} for p in files]
        report = {
            "kind": "physical_cp2_tp2_teacher_forced_full_forward",
            "native_engine_cp_claim": False,
            "runtime": {"torch": torch.__version__, "transformers": transformers.__version__,
                        "cuda": torch.version.cuda,
                        "gpu": torch.cuda.get_device_name()},
            "checkpoint": {"path": str(path), "files_metadata_not_content_hash": identity,
                           "config": cfg.to_dict()},
            "input": {"prompt_tokens": args.prompt_tokens,
                      "response_tokens": args.response_tokens,
                      "token_ids_sha256": input_sha256,
                      "token_formula": "(position*104729+12345)%vocab_size",
                      "scoring": "query at target_position-1 predicts target token"},
            "topology": {"world_members": [0, 1, 2, 3],
                         "rank_mapping": "rank=2*cp+tp",
                         "cp_block_tokens": block,
                         "ranks": [{k: x[k] for k in ("rank", "cp", "tp", "tp_members",
                                                      "cp_members", "owned_blocks", "counts")}
                                   for x in gathered]},
            "accuracy": {"positive": positive,
                         "tail_negative_control": negative,
                         "negative_control_corruption": "add 0.5 to final 16 scalar logprobs after physical forward",
                         "negative_control_detected": not negative["pass"]},
            "samples": {"first_4": [{"target_position": q + 1, "cp": owners[i],
                                      "distributed": observed[i], "reference": ref[i],
                                      "abs_error": errors[i]}
                                     for i, q in enumerate(expected[:4])],
                        "max_error": {"target_position": expected[max_i] + 1,
                                      "cp": owners[max_i],
                                      "distributed": observed[max_i],
                                      "reference": ref[max_i],
                                      "abs_error": errors[max_i]},
                        "tail_4": [{"target_position": expected[i] + 1,
                                     "cp": owners[i], "distributed": observed[i],
                                     "reference": ref[i], "abs_error": errors[i]}
                                    for i in range(max(0, len(expected) - 4), len(expected))]},
            "duration_s": time.monotonic() - start,
            "acceptance": positive["pass"] and not negative["pass"] and
                          all(positive["by_cp_owner"][str(c)]["count"] > 0 for c in (0, 1)),
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        mark(f"result_written acceptance={report['acceptance']}", start)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
