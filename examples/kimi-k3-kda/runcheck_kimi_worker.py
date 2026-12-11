"""Read KDA source and packed state from each real rollout worker."""

from hashlib import sha256

import torch
import torch.distributed as dist


def digest(tensor):
    return sha256(tensor.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy()).hexdigest()


class KimiObservations:
    def runcheck_kimi_snapshot(self):
        observed = {}
        for name, layer in self.get_model().named_modules():
            if type(layer).__name__ != "AscendKimiK3DeltaAttention":
                continue
            source = layer.conv1d.weight
            packed = layer.ascend_conv1d_weight
            if packed is None or source.device.type != "npu" or packed.device.type != "npu":
                raise ValueError("Expected materialized native source and derived KDA state")
            observed[name] = {
                "source_sha256": digest(source),
                "derived_sha256": digest(packed),
                "source_shape": list(source.shape),
                "derived_shape": list(packed.shape),
                "source_dtype": str(source.dtype),
                "derived_dtype": str(packed.dtype),
                "derived_pointer": packed.data_ptr(),
            }
        if len(observed) != 3:
            raise ValueError(f"Expected all three reduced KDA layers, got {len(observed)}")
        return {"rank": dist.get_rank(), "layers": observed}
