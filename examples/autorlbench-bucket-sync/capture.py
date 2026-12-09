# SPDX-License-Identifier: Apache-2.0
"""Exercise the pinned AutoRLBench sender and receiver on one CUDA device."""

import argparse
import asyncio
import hashlib
import json
import multiprocessing
from pathlib import Path
import queue
import tempfile
import types

import torch
import zmq


DEFECTIVE = "06386ae7c04a67295d96548cf11045532c15d6c2b5e1205f44c7b6037e20e290"
REPAIRED = "be71c1e0accd41b1ea54d38409c8ae92e91eef0fa70998f286a79d6db7cedeb3"
NAMES = ("first.weight", "last.weight")
SHAPE = (384, 1024)


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def load_source(path, expected):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != expected:
        raise ValueError(f"unexpected transport source: {path.name}")
    module = types.ModuleType("pinned_bucket_transport")
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def set_timeouts(socket):
    socket.setsockopt(zmq.RCVTIMEO, 40000)
    socket.setsockopt(zmq.SNDTIMEO, 20000)
    socket.setsockopt(zmq.LINGER, 0)


class SenderSocket:
    def __init__(self, sender):
        self.raw = sender.socket
        self.sender = sender
        self.next_bucket = None
        self.acknowledged = []

    def send_pyobj(self, packet):
        if isinstance(packet, dict) and "bucket_meta" in packet:
            self.next_bucket = {}
            for name, spec in packet["bucket_meta"].items():
                start = spec["offset"]
                stop = start + spec["shape"].numel() * spec["dtype"].itemsize
                self.next_bucket[name] = digest(self.sender.buffer[start:stop])
        self.raw.send_pyobj(packet)

    def recv(self):
        acknowledgement = self.raw.recv()
        if self.next_bucket is not None:
            self.acknowledged.append(self.next_bucket)
            self.next_bucket = None
        return acknowledgement

    def close(self):
        self.raw.close()


def source_worker(path, socket_path, result, receiver_done):
    module = load_source(path, DEFECTIVE)
    weights = {
        name: torch.full(SHAPE, float(index + 7), device="cuda:0", dtype=torch.bfloat16)
        for index, name in enumerate(NAMES)
    }

    class ObservedSender(module.BucketedWeightSender):
        def _init_socket(self):
            super()._init_socket()
            set_timeouts(self.socket)
            self.observed = SenderSocket(self)
            self.socket = self.observed

    sender = ObservedSender(socket_path, bucket_size_mb=1, use_shm=False)
    asyncio.run(sender.async_send_weights(iter(weights.items())))
    result.put({"actor": {name: digest(weight) for name, weight in weights.items()},
                "acknowledged": sender.observed.acknowledged})
    if not receiver_done.wait(timeout=45):
        raise TimeoutError("receiver did not release the CUDA IPC buffer")


def run_arm(case, defective, receiver_source, receiver_sha, context):
    module = load_source(receiver_source, receiver_sha)

    class ObservedReceiver(module.BucketedWeightReceiver):
        def _init_socket(self):
            super()._init_socket()
            set_timeouts(self.socket)

    worker = {name: torch.full(SHAPE, -1, device="cuda:0", dtype=torch.bfloat16) for name in NAMES}
    before = {name: digest(tensor) for name, tensor in worker.items()}
    applied = []

    def load_bucket(weights):
        for name, tensor in weights:
            worker[name].copy_(tensor)
        applied.append([name for name, _ in weights])

    with tempfile.TemporaryDirectory(prefix="runcheck-ipc-") as directory:
        socket_path = f"ipc://{directory}/weights.sock"
        result = context.Queue()
        receiver_done = context.Event()
        process = context.Process(target=source_worker, args=(defective, socket_path, result, receiver_done))
        process.start()
        try:
            receiver = ObservedReceiver(socket_path, torch.device("cuda:0"), use_shm=False)
            receiver.receive_weights(load_bucket)
            receiver_done.set()
            try:
                wire = result.get(timeout=20)
            except queue.Empty as exc:
                raise RuntimeError("sender did not produce acknowledged-bucket evidence") from exc
            process.join(timeout=20)
            if process.exitcode != 0:
                raise RuntimeError(f"sender exit code {process.exitcode}")
        finally:
            receiver_done.set()
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
            result.close()

    return {"case": case, "receiver_sha256": receiver_sha, "before": before, **wire,
            "applied": applied, "active": {name: digest(tensor) for name, tensor in worker.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("defective", type=Path)
    parser.add_argument("repaired", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one visible CUDA device is required")
    context = multiprocessing.get_context("spawn")
    runs = (("healthy", args.repaired, REPAIRED), ("fault", args.defective, DEFECTIVE),
            ("repaired", args.repaired, REPAIRED))
    records = [run_arm(case, args.defective, source, source_sha, context)
               for case, source, source_sha in runs]
    receipt = {
        "schema": "autorlbench-cuda-ipc-buckets/v1",
        "runtime": {"device": torch.cuda.get_device_name(0),
                    "capability": list(torch.cuda.get_device_capability(0)),
                    "torch": str(torch.__version__), "cuda": torch.version.cuda,
                    "zmq": zmq.__version__},
        "sender_sha256": DEFECTIVE,
        "records": records,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
