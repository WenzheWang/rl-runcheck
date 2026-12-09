"""Capture raw logits from one isolated, eager, TP1 vLLM worker."""

from collections import defaultdict
from hashlib import sha256
import os
from pathlib import Path


def digest(tensor):
    import torch

    raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return sha256(raw).hexdigest()


def expected_weights(actor):
    import torch

    packed = {
        "q_proj": ("qkv_proj", 0), "k_proj": ("qkv_proj", 1), "v_proj": ("qkv_proj", 2),
        "gate_proj": ("gate_up_proj", 0), "up_proj": ("gate_up_proj", 1),
    }
    expected = {}
    groups = defaultdict(list)
    for name, tensor in actor.named_parameters():
        layer_path, _, suffix = name.rpartition(".")
        prefix, _, layer = layer_path.rpartition(".")
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f"expected BF16 actor parameter at {name}")
        if prefix and layer in packed:
            target, index = packed[layer]
            groups[f"{prefix}.{target}.{suffix}"].append((index, tensor.detach().cpu()))
        else:
            expected[name] = _weight_record(tensor)
    for name, parts in groups.items():
        required = 3 if ".qkv_proj." in name else 2
        parts.sort(key=lambda row: row[0])
        if [index for index, _ in parts] != list(range(required)):
            raise ValueError(f"partial packed parameter: {name}")
        expected[name] = _weight_record(torch.cat([tensor for _, tensor in parts], dim=0))
    return expected


def _weight_record(tensor):
    return {"dtype": str(tensor.dtype), "shape": list(tensor.shape), "sha256": digest(tensor)}


class FixedTokenWorker:
    def check_activated_weights(self, expected):
        params = dict(self.model_runner.model.named_parameters())
        missing = sorted(expected.keys() - params.keys())
        extra = sorted(params.keys() - expected.keys())
        mismatched = sorted(name for name in expected.keys() & params.keys()
                            if _weight_record(params[name]) != expected[name])
        return {"worker_pid": os.getpid(), "worker_parameters": len(params), "expected_parameters": len(expected),
                "runner_uses_v2_prompt_rows": hasattr(self.model_runner, "prompt_logprobs_worker"),
                "matched_parameters": len(expected) - len(missing) - len(mismatched),
                "missing": missing, "extra": extra, "mismatched": mismatched}

    def start_logit_capture(self, rows_per_call, expected_calls, vocab_limit):
        if getattr(self, "_fixed_token_capture", None) is not None:
            raise RuntimeError("capture already active")
        model = self.model_runner.model
        original = model.compute_logits
        captures = []

        def capture(*args, **kwargs):
            logits = original(*args, **kwargs)
            if logits is not None:
                if logits.ndim != 2 or logits.shape[-1] < vocab_limit:
                    raise ValueError("unexpected worker vocabulary or logit shape")
                if logits.shape[0] == rows_per_call:
                    if len(captures) >= expected_calls:
                        raise RuntimeError("too many matching worker logit calls")
                    captures.append(logits.detach().float().cpu())
                # Matches the installed verl text-only server's tokenizer-tail mask.
                logits[..., vocab_limit:] = float("-inf")
            return logits

        self._fixed_token_capture = (original, captures, expected_calls)
        model.compute_logits = capture

    def abort_logit_capture(self):
        state = getattr(self, "_fixed_token_capture", None)
        if state is not None:
            self.model_runner.model.compute_logits = state[0]
            self._fixed_token_capture = None

    def finish_logit_capture(self, output_path):
        import torch

        _, captures, expected = self._fixed_token_capture
        self.abort_logit_capture()
        if len(captures) != expected:
            raise RuntimeError(f"worker captured {len(captures)} of {expected} logit calls")
        path = Path(output_path)
        with path.open("xb") as output:
            torch.save(torch.cat(captures, dim=0), output)
        return {"worker_pid": os.getpid(), "calls": len(captures), "rows": sum(tensor.shape[0] for tensor in captures)}
