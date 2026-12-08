import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

from rl_fault_proxy.cli import main
from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.iteration import next_experiment
from rl_fault_proxy.launch_trace import audit_canary
from test_tool_benchmark import fixture


def trace_fixture():
    spec = dict(run_id="canary", config_sha256="c"*64, base_policy="p0", next_policy="p1",
                ranks=2, group_size=2, requires_reference=True, requires_critic=False, max_logprob_abs_delta=.03)
    trace = dict(run_id=spec["run_id"], config_sha256=spec["config_sha256"], events=[
        dict(stage="rank_ready", members=[1,0]), dict(stage="base_loaded", policy="p0", actor_digest="a"*64),
        dict(stage="first_sync", policy="p0", worker_digest="a"*64),
        dict(stage="rollout",policy="p0",trajectory_ids=["a","b"]),
        dict(stage="score",policy="p0",rewards={"a":1,"b":0},reference_logprobs={"a":-.2,"b":-.8},
             max_logprob_abs_delta=.01),
        dict(stage="update",source_policy="p0",policy="p1",loss=.4,optimizer_stepped=True,actor_digest="b"*64),
        dict(stage="publish",policy="p1",worker_digest="b"*64),
        dict(stage="resumed_rollout",policy="p1",trajectory_ids=["c","d"])])
    return spec, trace


class WorkflowTests(unittest.TestCase):
    def test_canary_valid_prefix_and_wrong_sync(self):
        spec, trace = trace_fixture()
        self.assertEqual(audit_canary(spec, trace)["status"], "canary_observed")
        for i in range(8):
            verdict = audit_canary(spec, {**trace,"events":trace["events"][:i]})
            self.assertEqual(verdict["next_stage"], trace["events"][i]["stage"])
            self.assertEqual(verdict["status"], "awaiting_evidence")
        for i, edit in [(0, {"members":[0,0]}), (2,{"worker_digest":"c"*64}), (3,{"policy":"p1"}),
                        (4,{"reference_logprobs":{}}), (4,{"max_logprob_abs_delta":.04}),
                        (5,{"optimizer_stepped":False}), (6,{"worker_digest":"a"*64}),
                        (7,{"trajectory_ids":["a","e"]})]:
            broken = copy.deepcopy(trace)
            broken["events"][i].update(edit)
            self.assertEqual(audit_canary(spec,broken)["status"], "blocked")

    def test_cli_checks_run_identity(self):
        spec, trace = trace_fixture()
        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder)/"spec", Path(folder)/"events"
            a.write_text(json.dumps(spec)); b.write_text(json.dumps(trace))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(["check-launch", str(a), str(b)]),0)
            self.assertEqual(json.loads(out.getvalue())["next_stage"],None)
        with self.assertRaises(ContractError):
            audit_canary(spec,{**trace,"run_id":"other"})

    def test_accounting_veto(self):
        suite, baseline, candidate = fixture()
        mapping = {"schema_version":1,"resource":"gres/gpu","baseline":{"run_id":"baseline","job_ids":["1"]},
                   "candidate":{"run_id":"candidate","job_ids":["2"]}}
        base = "JobID|State|ElapsedRaw|AllocTRES|Comment\n1|COMPLETED|21600|gres/gpu=1|baseline\n"
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)/"manifest"
            work.write_bytes(b"frozen workload fixture bytes v1\n")
            raw = Path(folder)/"accounting"
            def result(data):
                raw.write_text(data)
                return next_experiment(suite, baseline, candidate, workload_manifest=work,
                                       accounting_path=raw,attempt_map=mapping)
            success = base+"2|COMPLETED|10800|gres/gpu=1|candidate\n"
            self.assertEqual(result(success)["decision"],"no_regression_candidate_for_target_check")
            missing = result(success+"3|FAILED|14000|gres/gpu=1|candidate\n")
            self.assertEqual(missing["decision"],"retest")
            self.assertIn("candidate_allocation_inventory_not_reconciled",missing["reasons"])
            self.assertEqual(result(success+"3|FAILED|14000|gres/gpu=1|\n")["decision"], "retest")
            self.assertEqual(result(base+"2|COMPLETED|43200|gres/gpu=1|candidate\n")["decision"],"keep_baseline")
            self.assertEqual(result(base+"2|FAILED|10800||candidate\n")["decision"],"retest")
            mapping["candidate"]["job_ids"]=["1"]
            with self.assertRaisesRegex(ContractError,"shared allocation"):
                result(success)
