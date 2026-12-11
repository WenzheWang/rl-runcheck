"""Run the pinned upstream Kimi TP2 IPC case with additional RunCheck observations."""

from contextlib import contextmanager
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import torch
from tests.e2e.common.rlhf.common import post_control
from tests.e2e.common.rlhf.weight_transfer import npu_ipc, reference_check
from tests.e2e.common.rlhf.weight_transfer.case import KIMI_K3_CASE
from vllm.distributed.weight_transfer.clients import HTTPVLLMWeightSyncClient


def main():
    model, output = map(Path, sys.argv[1:])
    assert torch.npu.device_count() == 2
    case = replace(KIMI_K3_CASE, model=str(model))
    original_server = reference_check.rlhf_server
    original_finish = HTTPVLLMWeightSyncClient.finish_weight_update
    records, published = {}, []
    server_context = {}
    cold_order = iter(("cold-C", "cold-B"))

    def write(payload):
        pending = output.with_suffix(".pending")
        pending.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        pending.replace(output)

    @contextmanager
    def observed_server(*args, **kwargs):
        serve_args = kwargs["vllm_serve_args"]
        lane = "live" if "--weight-transfer-config" in serve_args else next(cold_order)
        print(f"RunCheck starting {lane} server", flush=True)
        kwargs["vllm_serve_args"] = [
            *serve_args, "--worker-extension-cls", "runcheck_kimi_worker.KimiObservations",
        ]
        with original_server(*args, **kwargs) as server:
            server_context.update(lane=lane, server=server)
            try:
                yield server
            finally:
                server_context.clear()

    def finish(client, weight_version=None):
        assert weight_version is None
        version = ("kimi-b", "kimi-c")[len(published)]
        original_finish(client, weight_version=version)
        published.append(version)
        print(f"RunCheck published {version}", flush=True)

    def capture(client, served_model, *, prompts, image_prompt=False):
        assert not image_prompt
        lane = server_context["lane"]
        version = published[-1] if lane == "live" and published else None
        name = version or ("dummy" if lane == "live" else lane)
        signature = []
        requests = []
        for prompt in prompts:
            response = client.completions.create(
                model=served_model, prompt=list(prompt) if isinstance(prompt, tuple) else prompt,
                max_tokens=8, temperature=0, logprobs=1, seed=0,
                extra_body={"return_weight_versions": True},
            )
            choice = response.choices[0]
            logprobs = list(choice.logprobs.token_logprobs or [])
            assert logprobs and all(math.isfinite(value) for value in logprobs)
            spans = choice.model_dump().get("weight_versions") or []
            if version is not None:
                offset = 0
                for span in spans:
                    assert span["version"] == version and span["start"] == offset
                    assert span["end"] > offset
                    offset = span["end"]
                assert offset == len(logprobs)
            requests.append({"request_id": response.id, "text": choice.text,
                             "tokens": choice.logprobs.tokens, "logprobs": logprobs,
                             "weight_versions": spans})
            signature.append((choice.text, tuple(logprobs)))
        snapshots = post_control(server_context["server"], "collective_rpc",
                                 json={"method": "runcheck_kimi_snapshot"}).json()["results"]
        assert sorted(row["rank"] for row in snapshots) == [0, 1]
        records[name] = {"requests": requests, "ranks": sorted(snapshots, key=lambda row: row["rank"])}
        write({"status": "running", "records": records})
        print(f"RunCheck captured {name}", flush=True)
        return signature

    reference_check.rlhf_server = observed_server
    reference_check.generation_signature = capture
    npu_ipc.generation_signature = capture
    HTTPVLLMWeightSyncClient.finish_weight_update = finish
    npu_ipc.run_npu_ipc_weight_transfer_transaction(case, packed=False, distinct_updates=True)

    def checks(record):
        return {row["rank"]: {name: {key: val for key, val in state.items() if key != "derived_pointer"}
                             for name, state in row["layers"].items()} for row in record["ranks"]}

    for live, cold in (("kimi-b", "cold-B"), ("kimi-c", "cold-C")):
        assert checks(records[live]) == checks(records[cold]), (live, "KDA state differs from cold load")
        assert [(row["tokens"], row["logprobs"]) for row in records[live]["requests"]] == [
            (row["tokens"], row["logprobs"]) for row in records[cold]["requests"]]
    for b, c in zip(records["kimi-b"]["ranks"], records["kimi-c"]["ranks"]):
        assert b["rank"] == c["rank"]
        assert all(b["layers"][name]["derived_sha256"] != state["derived_sha256"]
                   for name, state in c["layers"].items())
    write({"status": "passed", "records": records})


if __name__ == "__main__":
    main()
