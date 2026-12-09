"""Intervene on BF16 projection rows without changing the vLLM forward schedule."""

from collections import defaultdict

from fixed_capture import FixedTokenWorker


class AblationWorker(FixedTokenWorker):
    def begin_ablation(self, mode, full_ids, prompt_length, align):
        import torch

        model = self.model_runner.model
        if getattr(self, "_ablation", None) is not None:
            raise ValueError("ablation already started")
        cap = len(full_ids)
        frames, originals = [], []
        calls, padded = defaultdict(int), defaultdict(int)
        projections = {"lm_head": model.lm_head}
        for idx, layer in enumerate(model.model.layers):
            projections.update({f"{idx}.qkv": layer.self_attn.qkv_proj, f"{idx}.o": layer.self_attn.o_proj,
                                f"{idx}.gate_up": layer.mlp.gate_up_proj, f"{idx}.down": layer.mlp.down_proj})

        def frame(_model, args, kwargs):
            ids = kwargs.get("input_ids", args[0] if args else None)
            pos = kwargs.get("positions", args[1] if len(args) > 1 else None)
            if ids is None or pos is None or pos.ndim != 1:
                raise ValueError("unexpected vLLM input frame")
            positions = pos.tolist()
            if ids.tolist() != [full_ids[i] for i in positions]:
                raise ValueError("input frame differs from frozen policy trajectory")
            frames.append(positions)

        def wrap(name, method, original):
            def apply(layer, inputs, bias=None):
                calls[name] += 1
                if not align or len(inputs) == cap:
                    return original(layer, inputs, bias=bias)
                if inputs.ndim != 2 or inputs.dtype != torch.bfloat16 or len(inputs) > cap:
                    raise ValueError(f"unexpected BF16 projection input at {name}")
                positions = frames[-1]
                if name == "lm_head" and len(inputs) == 1:
                    positions = positions[-1:]
                if len(inputs) != len(positions):
                    raise ValueError(f"cannot map projection rows to positions at {name}")
                rows = torch.tensor(positions, device=inputs.device)
                matrix = inputs.new_zeros((cap, inputs.shape[1]))
                matrix.index_copy_(0, rows, inputs)
                padded[name] += 1
                return original(layer, matrix, bias=bias).index_select(0, rows)
            return apply

        if len({id(layer.quant_method) for layer in projections.values()}) != len(projections):
            raise ValueError("shared projection method needs a different capture contract")
        handle = model.register_forward_pre_hook(frame, with_kwargs=True)
        self._ablation = handle, originals, frames, calls, padded, mode, prompt_length, cap, align
        try:
            for name, layer in projections.items():
                method = layer.quant_method
                if layer.weight.dtype != torch.bfloat16 or not type(method).__name__.startswith("Unquantized"):
                    raise ValueError(f"unexpected projection method at {name}")
                originals.append((method, method.apply))
                method.apply = wrap(name, method, method.apply)
        except Exception:
            self.end_ablation(validate=False)
            raise

    def end_ablation(self, validate=True):
        if getattr(self, "_ablation", None) is None:
            return None
        handle, originals, frames, calls, padded, mode, prompt_length, cap, align = self._ablation
        self._ablation = None
        handle.remove()
        for method, original in originals:
            method.apply = original
        if validate:
            expected = [list(range(cap))] if mode == "prefill" else (
                [list(range(prompt_length))] + [[i] for i in range(prompt_length, cap - 1)])
            if frames != expected or len(calls) != len(originals):
                raise ValueError(f"unexpected recorded frame or projection inventory in {mode}")
            if align and mode == "decode" and set(padded) != set(calls):
                raise ValueError("a configured projection never executed the alignment")
        return {"frames": len(frames), "projection_sites": len(calls), "projection_calls": sum(calls.values()),
                "padded_calls": sum(padded.values()), "padded_sites": len(padded)}
