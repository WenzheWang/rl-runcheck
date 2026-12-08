# SPDX-License-Identifier: Apache-2.0
"""Capture a BF16 weight publication fault in a real TP=1 vLLM worker."""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib.metadata import version
import inspect
import json
import math
import os
from pathlib import Path
from uuid import uuid4

import torch
import verl
from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import BucketedWeightSender
from verl.workers.rollout.vllm_rollout.utils import vLLMColocateWorkerExtension


def file_digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digest(tensor):
    data = tensor.detach().contiguous().view(-1).view(torch.uint8).cpu().numpy()
    return hashlib.sha256(data).hexdigest()


class BF16Readback(vLLMColocateWorkerExtension):
    def read_bf16_parameter(self, parameter_name):
        parameter = self.model_runner.model.get_parameter(parameter_name)
        if parameter.dtype != torch.bfloat16:
            raise RuntimeError(f"Expected BF16, got {parameter.dtype}")
        return {"worker_pid": os.getpid(), "sha256": digest(parameter),
                "dtype": "bfloat16", "shape": list(parameter.shape)}


def publish(worker, socket, parameter_name, weight):
    sender = BucketedWeightSender(zmq_handle=socket, bucket_size_mb=32, use_shm=False)
    with ThreadPoolExecutor(max_workers=1) as executor:
        receiver = executor.submit(worker.collective_rpc, "update_weights_from_ipc",
                                   kwargs={"base_sync_done": True, "use_shm": False})
        asyncio.run(sender.async_send_weights(iter([(parameter_name, weight)])))
        receiver.result()
    if not worker.reset_prefix_cache():
        raise RuntimeError("Could not clear rollout prefix cache")


def fixed_scores(worker, actor, prompt, response):
    from vllm import SamplingParams

    sequence = prompt + response
    sample = worker.generate([{"prompt_token_ids": sequence}],
                             SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0,
                                            detokenize=False), use_tqdm=False)[0]
    rollout = [float(sample.prompt_logprobs[len(prompt) + i][token].logprob)
               for i, token in enumerate(response)]
    with torch.inference_mode():
        logits = actor(torch.tensor([sequence], device="cuda"), use_cache=False).logits
        positions = logits[0, len(prompt) - 1:len(sequence) - 1].float().log_softmax(-1)
        reference = positions.gather(1, torch.tensor(response, device="cuda")[:, None])
        actor_scores = reference[:, 0].cpu().tolist()
    if not all(map(math.isfinite, rollout + actor_scores)):
        raise RuntimeError("Nonfinite selected logprob")
    return {"actor": actor_scores, "rollout": rollout}


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--revision", required=True, help="Immutable public model revision")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--prompt", default="Return the sum of two and three:")
    parser.add_argument("--response", default=" The answer is five.\n")
    args = parser.parse_args()
    if args.output.exists() or args.layer < 0:
        parser.error("Use a new output path and a nonnegative layer index.")
    model = args.model.resolve(strict=True)
    os.environ["VERL_RAY_JOB_ID"] = f"bf16-reload-{uuid4().hex}"
    os.environ["VERL_REPLICA_RANK"] = "0"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1"
    os.environ["PYTHONPATH"] = str(Path(__file__).resolve().parent) + os.pathsep + os.getenv("PYTHONPATH", "")
    socket = f"ipc:///tmp/rl-colocate-zmq-{os.environ['VERL_RAY_JOB_ID']}-replica-0-rank-0.sock"
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    prompt = tokenizer.encode(args.prompt, add_special_tokens=False)
    response = tokenizer.encode(args.response, add_special_tokens=False)
    actor = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16,
                                                 local_files_only=True).cuda().eval()
    name = f"model.layers.{args.layer}.mlp.down_proj.weight"
    actor_weight = actor.get_parameter(name)
    original = actor_weight.detach().clone()
    worker = LLM(model=str(model), dtype="bfloat16", tensor_parallel_size=1,
                 gpu_memory_utilization=0.45, max_model_len=128, max_num_seqs=2,
                 enforce_eager=True, enable_prefix_caching=False, logprobs_mode="raw_logprobs",
                 seed=17, disable_log_stats=True, worker_extension_cls="capture.BF16Readback")

    def read():
        records = worker.collective_rpc("read_bf16_parameter", args=(name,))
        if len(records) != 1 or records[0]["worker_pid"] == os.getpid():
            raise RuntimeError("Expected an independent TP=1 worker")
        return records[0]

    if read()["sha256"] != digest(original):
        raise RuntimeError("Actor and rollout did not start with the same BF16 weight")
    # A deterministic change makes the intended policy distinguishable in one
    # small run. The fault below belongs to publication, not to the optimizer.
    with torch.no_grad():
        actor_weight.zero_()
    updated = actor_weight.detach().clone()
    if digest(original) == digest(updated):
        raise RuntimeError("The controlled update must change the parameter")
    records = []
    for step, (name_in_case, payload) in enumerate((
        ("healthy", updated), ("fault", original), ("repaired", updated)
    ), start=1):
        if step == 2:
            publish(worker, socket, name, original)
        before = read()
        if before["sha256"] != digest(original):
            raise RuntimeError("Could not restore the v0 baseline")
        publish(worker, socket, name, payload)
        after = read()
        scores = fixed_scores(worker, actor, prompt, response)
        after_forward = read()
        if after != after_forward or after["worker_pid"] != before["worker_pid"]:
            raise RuntimeError("Worker or effective weight changed while scoring")
        records.append({"case": name_in_case, "publication": step, "policy_version": 1,
                        "actor_sha256": digest(actor_weight), "sent_sha256": digest(payload),
                        "before": before, "after": after, "after_forward": after_forward,
                        "logprob": scores})

    receipt = {"schema": "bf16-rollout-reload/v1", "model": "Qwen/Qwen2.5-0.5B-Instruct",
               "model_revision": args.revision, "config_sha256": file_digest(model / "config.json"),
               "checkpoint_sha256": {path.name: file_digest(path) for path in
                                     sorted(model.glob("*.safetensors"))},
               "versions": {package: version(package) for package in ("torch", "vllm", "transformers")}
               | {"verl": getattr(verl, "__version__", "source-checkout")},
               "verl_source_sha256": {
                   "sender": file_digest(inspect.getfile(BucketedWeightSender)),
                   "receiver": file_digest(inspect.getfile(vLLMColocateWorkerExtension)),
               },
               "parameter": name, "prompt_ids": prompt, "response_ids": response,
               "transport": "verl_bucketed_cuda_ipc", "tp": 1, "records": records}
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
