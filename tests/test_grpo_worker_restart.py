import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from rl_fault_proxy.cli import main
from rl_fault_proxy.grpo_job_receipt import collect, settle
from rl_fault_proxy.grpo_worker_restart import JOB_RECEIPT, JOB_SCHEMA


FIXTURE = Path(__file__).resolve().parents[1] / "examples/publication-roster/a800-grpo-worker-restart.json"
INTERRUPTION = FIXTURE.with_name("a800-first-loss-interruption.json")
ALL_RANKS_UNSEALED = FIXTURE.with_name("a800-all-ranks-unsealed-loss.json")
HARD_EXIT = FIXTURE.with_name("a800-hard-exit-unsealed-loss.json")


def stage_interruption(temporary, receipt):
    run = Path(temporary) / f"job-{receipt['job_id']}"
    capture = run / "update-capture"
    capture.mkdir(parents=True)
    gate_scope = ("job_id", "replica", "step", "host", "update_id", "parameter", "full_bf16_digest")
    for gate in receipt["arm"]["gates"]:
        replica = gate["replica"]
        (capture / f"restart-release-{replica}.json").write_text(json.dumps(gate), encoding="utf-8")
        marker = {key: gate[key] for key in gate_scope}
        (capture / f"gate-0-healthy-verified-{replica}.json").write_text(json.dumps(marker), encoding="utf-8")
    (run / JOB_RECEIPT).write_text(json.dumps(receipt), encoding="utf-8")
    return run


def diagnose_interruption(run):
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        status = main(["diagnose", "--exit-policy", "ci", "capture", str(run)])
    return status, json.loads(stdout.getvalue())


class GrpoWorkerRestartTests(unittest.TestCase):
    def test_all_ranks_unsealed_first_loss(self):
        receipt = json.loads(INTERRUPTION.read_text(encoding="utf-8"))["receipt"]
        receipt["first_loss_unsealed"] = True
        receipt["accounting"] = None
        arm = receipt["arm"]
        rows = arm["first_batch_loss_rows"]
        seen = {row["trajectory"] for row in rows}
        unseen = [row for row in arm["first_batch_replies"] if row["trajectory"] not in seen]
        rows.extend({"trajectory": row["trajectory"], "tokens": row["tokens"], "rank": 3} for row in unseen[:4])
        arm["first_policy_batch"]["matched_exactly_once"] = 16
        consumed = {row["trajectory"] for row in rows}
        for first in arm["first_requests"]:
            first["loss_matches"] = int(first["trajectory"] in consumed)
        for scenario, expected in (("partial", 20), ("wrong_policy", 10), ("duplicate", 10),
                                   ("duplicate_with_unknown_request", 10),
                                   ("all_rows_unsealed", 20), ("all_rows_sealed", 0)):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as temporary:
                candidate = copy.deepcopy(receipt)
                candidate_arm = candidate["arm"]
                if scenario == "wrong_policy":
                    candidate_arm["first_batch_replies"][-1]["policy"] = 1
                elif scenario in ("duplicate", "duplicate_with_unknown_request"):
                    candidate_arm["first_batch_loss_rows"].append(candidate_arm["first_batch_loss_rows"][0])
                    if scenario == "duplicate_with_unknown_request":
                        first_ids = {row["request"] for row in candidate_arm["first_requests"]}
                        reply = next(row for row in candidate_arm["first_batch_replies"] if row["request"] not in first_ids)
                        reply["request"] = None
                elif scenario.startswith("all_rows"):
                    candidate_arm["first_batch_loss_rows"].extend(
                        {"trajectory": row["trajectory"], "tokens": row["tokens"], "rank": offset % 4}
                        for offset, row in enumerate(unseen[4:])
                    )
                    candidate_arm["first_policy_batch"]["matched_exactly_once"] = 32
                    for first in candidate_arm["first_requests"]:
                        first["loss_matches"] = 1
                    if scenario == "all_rows_sealed":
                        candidate.pop("first_loss_unsealed")
                run = stage_interruption(temporary, candidate)
                status, report = diagnose_interruption(run)
                summary = report["grpo_run_evidence"]
                loss = summary["first_batch_actual_loss"]
                self.assertEqual(status, expected, report)
                self.assertEqual(summary["publication_release"], "verified")
                if scenario == "all_rows_sealed":
                    self.assertEqual(loss["status"], "verified_exactly_once")
                    self.assertEqual(loss["matched_exactly_once"], 32)
                    continue
                self.assertEqual(loss["status"], "missing_evidence" if expected == 20 else "failed_check")
                self.assertEqual(loss["observed_loss_ranks"], [0, 1, 2, 3])
                self.assertEqual(loss["missing_loss_ranks"], [])
                self.assertTrue(loss["first_loss_unsealed"])
                self.assertNotIn("matched_exactly_once", loss)
                if scenario == "partial":
                    self.assertEqual(loss["observed_matching_trajectories"], 16)
                    self.assertEqual(loss["observed_loss_rows_by_rank"], {str(rank): 4 for rank in range(4)})
                elif scenario == "wrong_policy":
                    self.assertEqual(loss["policy_mismatch_replicas"], [candidate_arm["first_batch_replies"][-1]["replica"]])

    def test_first_loss_interruption_archive(self):
        archive = json.loads(INTERRUPTION.read_text(encoding="utf-8"))
        receipt = archive["receipt"]
        job = receipt["job_id"]
        with tempfile.TemporaryDirectory() as temporary:
            run = stage_interruption(temporary, receipt)
            (run / "driver-phase").write_text(archive["phase"] + "\n", encoding="utf-8")
            exit_code = archive["launcher_exit"]
            (run / "exit.tsv").write_text(f"job_id\t{job}\nhead_srun\t{exit_code}\nworker_srun\t137\n"
                                         f"exit_code\t{exit_code}\n", encoding="utf-8")
            status, report = diagnose_interruption(run)
            result = report["grpo_run_evidence"]
            self.assertEqual(status, 10, result)
            self.assertEqual(result["publication_release"], "verified")
            self.assertEqual(result["first_abnormal"]["stage"], "launcher_after_publication")
            self.assertEqual(result["launcher_exit"]["phase"], "first-loss-before-seal")
            loss = result["first_batch_actual_loss"]
            self.assertEqual(loss["status"], "missing_evidence")
            self.assertEqual(loss["observed_loss_ranks"], [0, 1, 2])
            self.assertEqual(loss["missing_loss_ranks"], [3])
            self.assertEqual(loss["observed_matching_trajectories"], sum(archive["rank_loss_rows"].values()))
            self.assertNotIn("matched_exactly_once", loss)
            self.assertEqual(result["slurm_parent"]["status"], "verified")

    def test_all_ranks_unsealed_archive(self):
        archive = json.loads(ALL_RANKS_UNSEALED.read_text(encoding="utf-8"))
        receipt = archive["receipt"]
        with tempfile.TemporaryDirectory() as temporary:
            run = stage_interruption(temporary, {**receipt, "accounting": None})
            code, report = diagnose_interruption(run)
            self.assertEqual(code, 20, report)
            loss = report["grpo_run_evidence"]["first_batch_actual_loss"]
            self.assertEqual(loss["status"], "missing_evidence")
            self.assertEqual(loss["observed_loss_rows_by_rank"], {"0": 4, "1": 4, "2": 4, "3": 4})
            self.assertEqual(loss["observed_matching_trajectories"], 16)
            self.assertEqual(loss["missing_loss_ranks"], [])
            self.assertNotIn("matched_exactly_once", loss)
            (run / JOB_RECEIPT).write_text(json.dumps(receipt), encoding="utf-8")
            (run / "driver-phase").write_text(archive["phase"] + "\n", encoding="utf-8")
            job, exit_code = receipt["job_id"], archive["launcher_exit"]
            (run / "exit.tsv").write_text(f"job_id\t{job}\nhead_srun\t{exit_code}\nworker_srun\t137\n"
                                         f"exit_code\t{exit_code}\n", encoding="utf-8")
            code, report = diagnose_interruption(run)
            summary = report["grpo_run_evidence"]
            self.assertEqual(code, 10, report)
            self.assertEqual(summary["publication_release"], "verified")
            self.assertEqual(summary["first_batch_actual_loss"], loss)
            self.assertEqual(summary["first_abnormal"]["stage"], "launcher_after_publication")
            self.assertEqual(summary["slurm_parent"]["status"], "verified")

    def test_unsealed_native_stream_after_hard_exit(self):
        receipt = json.loads(ALL_RANKS_UNSEALED.read_text(encoding="utf-8"))["receipt"]
        job, arm = receipt["job_id"], receipt["arm"]
        gates = arm["gates"]
        for scenario, expected in (("missing_exit", 20), ("truncated_tail", 20),
                                   ("invalid_middle", 10), ("invalid_middle_shape", 10),
                                   ("invalid_middle_nested", 10), ("tail_and_wrong_policy", 10),
                                   ("tail_and_orphan_wrong_policy", 10)):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as temporary:
                run = stage_interruption(temporary, receipt)
                (run / JOB_RECEIPT).unlink()
                root = run / "update-capture"
                events = []
                for offset, observed in enumerate(arm["first_batch_replies"]):
                    reply = dict(observed)
                    gate = gates[reply["replica"]]
                    timestamp = gate["released_ns"] + 1 + offset * 2
                    scope = {"job_id": job, "step": 0, "replica": reply["replica"],
                             "host": gate["host"], "pid": gate["server_pid"]}
                    if scenario != "tail_and_orphan_wrong_policy" or offset != 0:
                        events.append({"event": "normal_entry", "request": reply["request"], "ns": timestamp, **scope})
                    if scenario in ("tail_and_wrong_policy", "tail_and_orphan_wrong_policy") and offset == 0:
                        reply["policy"] = 1
                    events.append({"event": "normal_reply", "ns": timestamp + 1, **reply, **scope})
                (root / "coordinator-native-replies.jsonl").write_text(
                    "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
                loss_events = []
                for rank in range(4):
                    gate = gates[rank // 2]
                    rows = [{key: row[key] for key in ("trajectory", "tokens")}
                            for row in arm["first_batch_loss_rows"] if row["rank"] == rank]
                    loss_events.append(json.dumps({"event": "actual_policy_loss", "job_id": job,
                                                   "actor_step": 1, "publication_id": gate["update_id"],
                                                   "rank": rank, "host": gate["host"], "world": 4, "finite": True,
                                                   "ns": gate["released_ns"] + 1000, "rows": rows}).encode() + b"\n")
                issue = None
                damaged = {
                    "invalid_middle": b'{"event": corrupt}\n',
                    "invalid_middle_shape": b'{"event":"actual_policy_loss"}\n',
                    "invalid_middle_nested": json.dumps({**json.loads(loss_events[0]), "rows": None}).encode() + b"\n",
                }
                if scenario in damaged:
                    loss_events.insert(1, damaged[scenario])
                    issue = {"file": "coordinator-native-loss.jsonl", "line": 2, "kind": "invalid_line"}
                elif scenario in ("truncated_tail", "tail_and_wrong_policy", "tail_and_orphan_wrong_policy"):
                    loss_events.append(b'{"event":"actual_policy_loss","payload":"\xf0\x9f')
                    issue = {"file": "coordinator-native-loss.jsonl", "line": 5, "kind": "truncated_tail"}
                (root / "coordinator-native-loss.jsonl").write_bytes(b"".join(loss_events))
                archived = collect(run, job, actor_step=1, unsealed=True)
                code, report = diagnose_interruption(run)
                self.assertEqual(code, expected, report)
                evidence = report["grpo_run_evidence"]
                loss = evidence["first_batch_actual_loss"]
                self.assertEqual(evidence["publication_release"], "verified")
                self.assertEqual(evidence["slurm_parent"]["status"], "deferred")
                self.assertEqual(loss["status"], "missing_evidence" if expected == 20 else "failed_check")
                self.assertEqual(loss["observed_matching_trajectories"], 16)
                self.assertEqual(loss["observed_loss_rows_by_rank"], {str(rank): 4 for rank in range(4)})
                self.assertEqual(loss.get("native_event_issues", []), [issue] if issue else [])
                if scenario in ("tail_and_wrong_policy", "tail_and_orphan_wrong_policy"):
                    self.assertIn("policy_mismatch_replicas", loss)
                original = json.loads(archived.read_text())
                self.assertEqual(collect(run, job, actor_step=1, unsealed=True), archived)
                billing = Path(temporary) / "sacct.psv"
                billing.write_text("".join(f"{job}+{part}|FAILED|0:9|240|gres/gpu=2\n"
                                           for part in (0, 1)), encoding="utf-8")
                settle(run, job, billing)
                code, report = diagnose_interruption(run)
                self.assertEqual(code, 10, report)
                evidence = report["grpo_run_evidence"]
                self.assertEqual(evidence["first_batch_actual_loss"], loss)
                self.assertEqual(evidence["slurm_parent"]["card_seconds"], 960)
                self.assertEqual(len(evidence["scheduler_termination"]), 2)
                settled = json.loads(archived.read_text())
                self.assertEqual({**settled, "accounting": None}, original)
                self.assertFalse((run / "exit.tsv").exists())
                if scenario == "missing_exit":
                    components = settled["accounting"]["rows"]
                    foreign = {**components[0], "job_id": "999+0"}
                    for row in components:
                        row.update(state="COMPLETED", exit_code="0:0")
                    settled["accounting"]["rows"].append(foreign)
                    archived.write_text(json.dumps(settled), encoding="utf-8")
                    code, report = diagnose_interruption(run)
                    self.assertEqual(code, 20, report)
                    self.assertNotIn("scheduler_termination", report["grpo_run_evidence"])

    def test_hard_exit_archive(self):
        archive = json.loads(HARD_EXIT.read_text(encoding="utf-8"))
        result = archive["receipt"]
        with tempfile.TemporaryDirectory() as temporary:
            run = stage_interruption(temporary, {**result, "accounting": None})
            code, report = diagnose_interruption(run)
            self.assertEqual(code, 20, report)
            previous = report["grpo_run_evidence"]
            loss = previous["first_batch_actual_loss"]
            self.assertEqual(loss["status"], "missing_evidence")
            self.assertEqual(loss["observed_matching_trajectories"], 16)
            self.assertEqual(loss["observed_loss_rows_by_rank"], {str(i): 4 for i in range(4)})
            self.assertEqual(previous["publication_release"], "verified")
            self.assertEqual(previous["slurm_parent"]["status"], "deferred")

            (run / JOB_RECEIPT).write_text(json.dumps(result), encoding="utf-8")
            code, report = diagnose_interruption(run)
            self.assertEqual(code, 10, report)
            settled = report["grpo_run_evidence"]
            self.assertEqual(settled["first_batch_actual_loss"], loss)
            self.assertEqual(settled["publication_release"], previous["publication_release"])
            self.assertEqual(settled["slurm_parent"]["status"], "verified")
            self.assertEqual(settled["first_abnormal"]["stage"], "scheduler_termination")
            self.assertTrue(any(item["exit_code"].endswith(":9") for item in settled["scheduler_termination"]))
            self.assertNotIn("launcher_exit", settled)
            self.assertFalse((run / "exit.tsv").exists())

    def test_native_directory_capture(self):
        archive = json.loads(FIXTURE.read_text(encoding="utf-8"))
        for arm, expected_job in (("healthy", "1024913"), ("recovery", "1024915")):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary) / f"job-{expected_job}" / "update-capture"
                root.mkdir(parents=True)
                gates = [{**gate, "released_ns": 123} for gate in archive[arm]["gates"]]

                def save(name, value):
                    (root / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")

                for replica, gate in enumerate(gates):
                    save(f"restart-release-{replica}", gate)
                    scope = {key: gate[key] for key in ("job_id", "replica", "step", "host", "update_id",
                                                         "parameter", "full_bf16_digest")}
                    if arm == "healthy":
                        save(f"gate-0-healthy-verified-{replica}", scope)
                    else:
                        for stage in ("pre-restart", "late-checked", "fresh-verified"):
                            save(f"gate-0-{stage}-{replica}", scope)
                        for stage in ("held", "late"):
                            probe = dict(archive["recovery"]["holds"][stage][replica])
                            probe.pop("replica")
                            save(f"restart-{stage}-{replica}", probe)
                args = ["diagnose", "--exit-policy", "ci", "capture", str(root.parent),
                        "--job-id", expected_job, "--step", "0"]

                def run(*extra):
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        code = main([*args, *extra])
                    return code, json.loads(out.getvalue())

                code, report = run()
                self.assertEqual(code, 0, report)
                self.assertEqual(report["check_status"], "worker_observed")
                self.assertEqual(report["run_id"], expected_job)
                self.assertEqual(report["grpo_run_evidence"]["first_batch_actual_loss"]["status"], "not_provided")
                receipt_args = ("--restart-receipt", str(FIXTURE))
                code, report = run(*receipt_args)
                self.assertEqual(code, 0, report)
                joined = report["grpo_run_evidence"]
                self.assertEqual(joined["publication_release"], "verified")
                self.assertEqual(joined["first_batch_actual_loss"]["status"], "verified_exactly_once")
                self.assertEqual(joined["first_batch_actual_loss"]["matched_exactly_once"], 32)
                self.assertEqual(joined["slurm_parent"]["job_id"], expected_job)
                self.assertEqual(joined["slurm_parent"]["card_seconds"], 1528 if arm == "healthy" else 1616)
                automatic = root.parent / JOB_RECEIPT
                fields = ("job_id", "gates", "first_requests", "first_policy_batch",
                          "first_batch_replies", "first_batch_loss_rows")
                components = [row for row in archive["accounting"]["rows"]
                              if row["job_id"].startswith(f"{expected_job}+")]
                single = {"schema": JOB_SCHEMA, "job_id": expected_job,
                          "arm": {field: archive[arm][field] for field in fields},
                          "accounting": {"rows": components}}
                single["arm"]["gates"] = gates
                first_requests = archive[arm]["first_requests"]
                events = []
                for offset, reply in enumerate(archive[arm]["first_batch_replies"]):
                    replica = reply["replica"]
                    gate = gates[replica]
                    entry_ns = 124 if reply["request"] == first_requests[replica]["request"] else 200 + offset
                    scope = {"host": gate["host"], "pid": gate["server_pid"], "replica": replica, "step": 0}
                    events.append({"event": "normal_entry", "request": reply["request"], "ns": entry_ns, **scope})
                    events.append({"event": "normal_reply", **reply, "ns": entry_ns + 1, **scope})
                for rank in range(4):
                    losses = [{key: row[key] for key in ("trajectory", "tokens")}
                              for row in archive[arm]["first_batch_loss_rows"] if row["rank"] == rank]
                    events.append({"event": "actual_policy_loss", "rank": rank, "world": 4,
                                   "finite": True, "rows": losses, "host": gates[rank // 2]["host"], "ns": 300})
                for gate in gates:
                    events.append({"event": "normal_entry", "step": 1, "replica": gate["replica"],
                                   "host": gate["host"], "ns": 400})
                events.append({"event": "loss_inputs_unavailable", "host": gates[0]["host"], "ns": 500})
                observer = root / "coordinator-native-case.jsonl"
                events[0]["job_id"] = expected_job
                observer.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "mixes events"):
                    collect(root.parent, expected_job)
                del events[0]["job_id"]
                observer.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
                self.assertEqual(collect(root.parent, expected_job), automatic)
                code, report = run()
                self.assertEqual(code, 0, report)
                self.assertEqual(report["grpo_run_evidence"]["first_batch_actual_loss"]["matched_exactly_once"], 32)
                self.assertEqual(report["grpo_run_evidence"]["slurm_parent"]["status"], "deferred")
                if arm == "healthy":
                    stamped = [{**event, "job_id": expected_job} for event in events
                               if event.get("step", 0) == 0 and event["event"] != "loss_inputs_unavailable"]
                    for event in stamped:
                        if event["event"] == "actual_policy_loss":
                            event.update(actor_step=1, publication_id=f"{expected_job}:0")
                    for case, code_expected in (("healthy", 0), ("missing_rank", 20),
                                                ("wrong_policy_and_missing_rank", 10), ("duplicate_partial", 10),
                                                ("duplicate", 10), ("extra_foreign_row", 10), ("later_rank", 20)):
                        with self.subTest(first_actor_step=case):
                            candidate = copy.deepcopy(stamped)
                            last = candidate[-1]
                            if case in ("missing_rank", "wrong_policy_and_missing_rank", "duplicate_partial"):
                                candidate.pop()
                                if case == "wrong_policy_and_missing_rank":
                                    reply = next(event for event in candidate if event["event"] == "normal_reply")
                                    reply["policy"] = 1
                                elif case == "duplicate_partial":
                                    candidate[-1]["rows"].append(candidate[-1]["rows"][0])
                            elif case == "duplicate":
                                last["rows"].append(last["rows"][0])
                            elif case == "extra_foreign_row":
                                last["rows"].append({"trajectory": hashlib.sha256(b"foreign").hexdigest(), "tokens": 1})
                            elif case == "later_rank":
                                last.update(actor_step=2, publication_id=f"{expected_job}:1")
                            automatic.unlink(missing_ok=True)
                            observer.write_text("".join(json.dumps(event) + "\n" for event in candidate),
                                                encoding="utf-8")
                            self.assertEqual(collect(root.parent, expected_job, actor_step=1), automatic)
                            code, report = run()
                            self.assertEqual(code, code_expected, report)
                            state = report["grpo_run_evidence"]
                            self.assertEqual(state["first_batch_actual_loss"]["actor_step"], 1)
                            self.assertEqual(state["slurm_parent"]["status"], "deferred")
                            self.assertEqual(state["publication_release"], "verified")
                            if case in ("missing_rank", "wrong_policy_and_missing_rank", "duplicate_partial"):
                                loss = state["first_batch_actual_loss"]
                                self.assertEqual(loss["observed_loss_ranks"], [0, 1, 2])
                                self.assertEqual(loss["missing_loss_ranks"], [3])
                                self.assertNotIn("matched_exactly_once", loss)
                                if case == "wrong_policy_and_missing_rank":
                                    self.assertEqual(loss["status"], "failed_check")
                                    self.assertEqual(loss["policy_mismatch_replicas"], [reply["replica"]])
                                    self.assertEqual(state["first_abnormal"]["kind"], "failed_check")
                                    out = io.StringIO()
                                    with contextlib.redirect_stdout(out):
                                        self.assertEqual(main([args[0], "--format", "text", *args[1:]]), 10)
                                    self.assertIn(f"policy mismatch on replicas [{reply['replica']}]", out.getvalue())
                                    self.assertIn("Actor loss ranks observed: [0, 1, 2]. Missing: [3].", out.getvalue())
                                elif case == "missing_rank":
                                    self.assertEqual(loss["status"], "missing_evidence")
                                    self.assertEqual(loss["observed_matching_trajectories"], 24)
                                    phase = root.parent / "driver-phase"
                                    exit_file = root.parent / "exit.tsv"
                                    phase.write_text("first-loss-before-seal\n", encoding="utf-8")
                                    exit_file.write_text(f"job_id\t{expected_job}\nhead_srun\t1\n"
                                                         "worker_srun\t137\nexit_code\t1\n", encoding="utf-8")
                                    code, stopped = run()
                                    self.assertEqual(code, 10, stopped)
                                    observed = stopped["grpo_run_evidence"]
                                    self.assertEqual(observed["launcher_exit"]["phase"], "first-loss-before-seal")
                                    self.assertEqual(observed["first_abnormal"]["stage"], "launcher_after_publication")
                                    self.assertEqual(observed["publication_release"], "verified")
                                    self.assertEqual(observed["first_batch_actual_loss"], loss)
                                    phase.unlink()
                                    exit_file.unlink()
                            if case in ("healthy", "duplicate"):
                                phase = root.parent / "driver-phase"
                                exit_file = root.parent / "exit.tsv"
                                phase.write_text("first-loss-sealed\n", encoding="utf-8")
                                exit_file.write_text(f"job_id\t{expected_job}\nhead_srun\t1\n"
                                                     "worker_srun\t137\nexit_code\t1\n", encoding="utf-8")
                                code, stopped = run()
                                self.assertEqual(code, 10, stopped)
                                verdict = stopped["grpo_run_evidence"]
                                self.assertEqual(verdict["launcher_exit"]["phase"], "first-loss-sealed")
                                if case == "healthy":
                                    self.assertEqual(verdict["first_abnormal"]["stage"], "launcher_after_publication")
                                    self.assertEqual(verdict["first_batch_actual_loss"]["matched_exactly_once"], 32)
                                else:
                                    self.assertEqual(stopped["observed_boundary"]["stage"], "first_batch_actual_loss")
                                    self.assertEqual(verdict["first_abnormal"]["stage"], "first_batch_actual_loss")
                                self.assertEqual(verdict["slurm_parent"]["status"], "deferred")
                                phase.unlink()
                                exit_file.unlink()
                automatic.write_text(json.dumps(single), encoding="utf-8")
                code, report = run()
                self.assertEqual(code, 0, report)
                self.assertEqual(report["grpo_run_evidence"], joined)
                for scenario in ("foreign_job", "wrong_update", "wrong_release_time",
                                 "missing_loss_rank", "missing_reply_row", "wrong_policy_without_loss", "pending_bill"):
                    invalid = copy.deepcopy(single)
                    if scenario == "foreign_job":
                        invalid["job_id"] = "999"
                    elif scenario == "wrong_update":
                        invalid["arm"]["gates"][0]["update_id"] = f"{expected_job}:1"
                    elif scenario == "wrong_release_time":
                        invalid["arm"]["gates"][0]["released_ns"] += 1
                    elif scenario == "missing_loss_rank":
                        for row in invalid["arm"]["first_batch_loss_rows"]:
                            if row["rank"] == 3:
                                row["rank"] = 2
                    elif scenario in ("missing_reply_row", "wrong_policy_without_loss"):
                        first_ids = {row["request"] for row in invalid["arm"]["first_requests"]}
                        index = next(pos for pos, row in enumerate(invalid["arm"]["first_batch_replies"])
                                     if row["request"] not in first_ids)
                        if scenario == "missing_reply_row":
                            invalid["arm"]["first_batch_replies"][index] = None
                        else:
                            invalid["first_actor_step"] = 1
                            invalid["arm"]["first_batch_loss_rows"] = None
                            wrong_replica = invalid["arm"]["first_batch_replies"][index]["replica"]
                            invalid["arm"]["first_batch_replies"][index]["policy"] = 1
                    else:
                        invalid["accounting"]["rows"][1]["state"] = "RUNNING"
                    automatic.write_text(json.dumps(invalid), encoding="utf-8")
                    code, report = run()
                    self.assertEqual(code, {"pending_bill": 0, "missing_loss_rank": 20,
                                            "missing_reply_row": 20}.get(scenario, 10), report)
                    state = report["grpo_run_evidence"]
                    self.assertEqual(state["publication_release"], "verified")
                    if scenario == "wrong_policy_without_loss" and arm == "healthy":
                        self.assertEqual(state["first_abnormal"]["stage"], "first_batch_actual_loss")
                    else:
                        self.assertEqual(state["first_abnormal"], joined["first_abnormal"])
                    if scenario == "pending_bill":
                        self.assertEqual(state["first_batch_actual_loss"]["matched_exactly_once"], 32)
                        self.assertEqual(state["slurm_parent"]["status"], "deferred")
                        self.assertIsNone(state["slurm_parent"]["card_seconds"])
                    elif scenario in ("missing_loss_rank", "missing_reply_row"):
                        self.assertEqual(state["first_batch_actual_loss"]["status"], "missing_evidence")
                    elif scenario == "wrong_policy_without_loss":
                        loss = state["first_batch_actual_loss"]
                        self.assertEqual(loss["status"], "failed_check")
                        self.assertEqual(loss["policy_mismatch_replicas"], [wrong_replica])
                        self.assertEqual(loss["observed_loss_ranks"], [])
                        self.assertEqual(loss["missing_loss_ranks"], [0, 1, 2, 3])
                    else:
                        self.assertEqual(state["first_batch_actual_loss"]["status"], "invalid_receipt")
                automatic.write_text(json.dumps(single), encoding="utf-8")
                if arm == "healthy":
                    self.assertIsNone(joined["first_abnormal"])
                if arm == "recovery":
                    self.assertEqual(joined["first_abnormal"]["stage"], "late_worker_rejection")
                    history = report["grpo_restart_capture"]["historical_stale_rejection"]
                    self.assertEqual(history["late_missing_ranks"], [1])
                    self.assertEqual(history["injected_tp_rank"], 1)
                    self.assertEqual(history["update_id"], "1024915:0")
                    self.assertIn("reopening", history["next_action"])
                    broken = copy.deepcopy(gates[1])
                    broken["verified_workers"]["1"]["pid"] += 10
                    save("restart-release-1", broken)
                    code, report = run()
                    self.assertEqual(code, 10, report)
                    self.assertIsNone(report["grpo_restart_capture"]["historical_stale_rejection"])
                    save("restart-release-1", gates[1])
                    modified = root.parent / "alternate-receipt.json"
                    for scenario in ("pending_bill", "partial_bill", "duplicate_loss", "wrong_update", "wrong_worker"):
                        with self.subTest(scenario=scenario):
                            receipt = copy.deepcopy(archive)
                            accounting = receipt["accounting"]
                            row = next(row for row in accounting["rows"] if row["job_id"] == "1024915+1")
                            expected_exit = 0
                            if scenario == "pending_bill":
                                row.update(state="RUNNING", elapsed_seconds=17)
                            elif scenario == "partial_bill":
                                accounting["rows"].remove(row)
                            elif scenario == "duplicate_loss":
                                losses = receipt["recovery"]["first_batch_loss_rows"]
                                losses.append(losses[0])
                                expected_exit = 10
                            elif scenario == "wrong_update":
                                receipt["recovery"]["gates"][1]["update_id"] = "1024915:1"
                                expected_exit = 10
                            else:
                                receipt["recovery"]["gates"][1]["verified_workers"]["1"]["start_tick"] += 1
                                expected_exit = 10
                            modified.write_text(json.dumps(receipt), encoding="utf-8")
                            code, report = run("--restart-receipt", str(modified))
                            self.assertEqual(code, expected_exit, report)
                            joined = report["grpo_run_evidence"]
                            self.assertEqual(joined["publication_release"], "verified")
                            self.assertEqual(joined["first_abnormal"]["stage"], "late_worker_rejection")
                            if expected_exit == 0:
                                self.assertEqual(joined["first_batch_actual_loss"]["matched_exactly_once"], 32)
                                self.assertEqual(joined["slurm_parent"]["status"], "deferred")
                                self.assertIsNone(joined["slurm_parent"]["card_seconds"])
                            else:
                                status = "failed_check" if scenario == "duplicate_loss" else "invalid_receipt"
                                self.assertEqual(joined["first_batch_actual_loss"]["status"], status)
                                self.assertEqual(joined["slurm_parent"]["card_seconds"], 1616)
                    broken = copy.deepcopy(gates[1])
                    del broken["verified_workers"]["1"]
                    save("restart-release-1", broken)
                    code, report = run(*receipt_args)
                    self.assertEqual(code, 20, report)
                    joined = report["grpo_run_evidence"]
                    self.assertIn("release-1: TP rank 1 readback", report["capture_missing"])
                    self.assertEqual(joined["publication_release"], "unverified")
                    self.assertEqual(joined["first_batch_actual_loss"]["status"], "unverified_release")
                    self.assertEqual(joined["slurm_parent"]["card_seconds"], 1616)
                    code, auto_report = run()
                    self.assertEqual(code, 20, auto_report)
                    self.assertEqual(auto_report["grpo_run_evidence"], joined)
                    save("restart-release-1", gates[1])
                (root / "restart-release-0.json").unlink()
                code, report = run()
                self.assertEqual(code, 20, report)
                self.assertEqual(report["check_status"], "awaiting_evidence")
                save("restart-release-0", {**gates[0], "job_id": "999"})
                code, report = run()
                self.assertEqual(code, 10, report)
                self.assertEqual(report["check_status"], "blocked")
                (root / "restart-release-0.json").unlink()
                (root / "restart-release-1.json").unlink()
                code, report = run()
                self.assertEqual(code, 20, report)

        with tempfile.TemporaryDirectory() as temporary:
            job = Path(temporary) / "job-1024906"
            job.mkdir()
            (job / "driver-phase").write_text("train\n", encoding="utf-8")
            (job / "exit.tsv").write_text(
                "job_id\t1024906\nhead_srun\t1\nworker_srun\t137\nexit_code\t1\n", encoding="utf-8")
            sacct = Path(temporary) / "sacct.psv"
            sacct.write_text("1024906+0|FAILED|1:0|244|gres/gpu=2\n1024906+1|FAILED|1:0|244|gres/gpu=2\n",
                             encoding="utf-8")
            settle(job, "1024906", sacct)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main(["diagnose", "--exit-policy", "ci", "capture", str(job)])
            report = json.loads(out.getvalue())
            joined = report["grpo_run_evidence"]
            self.assertEqual(code, 10, report)
            self.assertEqual(joined["first_abnormal"]["stage"], "launcher_before_publication")
            self.assertEqual(joined["publication_release"], "not_reached")
            self.assertEqual(joined["first_batch_actual_loss"]["status"], "not_reached")
            self.assertEqual(joined["slurm_parent"]["card_seconds"], 976)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main(["diagnose", "--format", "text", "--exit-policy", "ci", "capture", str(job), *receipt_args])
            self.assertEqual(code, 10)
            self.assertIn("First observed abnormal boundary: launcher_before_publication", out.getvalue())
            self.assertIn("Slurm parent 1024906: 976 card-seconds", out.getvalue())
            (job / "driver-phase").write_text("placement\n", encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main(["diagnose", "--exit-policy", "ci", "capture", str(job)])
            self.assertEqual(code, 10)
            placed = json.loads(out.getvalue())
            self.assertEqual(placed["grpo_startup_capture"]["driver_phase"], "placement")
            self.assertIn("placement.log", placed["next_action"]["detail"])

    def run_receipt(self, path, *, ci=True, text=False):
        args = ["diagnose"]
        if ci:
            args.extend(["--exit-policy", "ci"])
        if text:
            args.extend(["--format", "text"])
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main([*args, "publication-roster", str(path)])
        self.assertEqual(stderr.getvalue(), "")
        return code, stdout.getvalue()

    def test_native_pair_replays_loss_and_accounting(self):
        code, output = self.run_receipt(FIXTURE)
        self.assertEqual(code, 0, output)
        report = json.loads(output)
        self.assertEqual(report["source_sha256"]["receipt"], hashlib.sha256(FIXTURE.read_bytes()).hexdigest())
        self.assertEqual(report["check_status"], "worker_observed")
        self.assertEqual(report["last_verified_stage"], "device_time")
        summary = report["grpo_worker_restart"]
        self.assertEqual(summary["late_accepted_ranks"], [0])
        self.assertEqual(summary["total_card_seconds"], 4944)
        self.assertEqual(summary["card_seconds_by_job"], {"1024881": 824, "1024906": 976,
                                                         "1024913": 1528, "1024915": 1616})
        for arm in ("healthy", "recovery"):
            self.assertEqual(summary["first_policy_batch"][arm]["matched_exactly_once"], 32)
        for window in ("held", "late"):
            self.assertEqual(summary["holds"][window], [
                {"replica": replica, "native_counters_frozen": True, "generated_tokens": 0, "delivered_tokens": 0}
                for replica in (0, 1)
            ])
        self.assertEqual([row["tokens"] for row in summary["first_requests"]["recovery"]], [102, 351])
        code, text = self.run_receipt(FIXTURE, text=True)
        self.assertEqual(code, 0)
        self.assertIn("4,944 card-seconds (1.3733 card-hours)", text)

    def test_bad_checks_and_missing_evidence_remain_distinct(self):
        restart = ("recovery", "gates", 1, "restart")
        held = ("recovery", "holds", "held", 0)
        late = ("recovery", "holds", "late", 1)
        cases = (
            (held + ("counter_after",), {"44ddd78014ca": 1}, 10, "held_before_restart"),
            (held + ("counter_after",), None, 20, "held_before_restart"),
            (late + ("delivered_tokens",), 1, 10, "held_after_late_receipt"),
            (late + ("scope", "replica"), 0, 10, "held_after_late_receipt"),
            (restart + ("late_accepted_ranks",), [0, 1], 10, "late_worker_rejection"),
            (restart + ("injected_readback", "pid"), 1, 10, "late_worker_rejection"),
            (restart + ("injected_readback", "digest"), "f" * 64, 10, "late_worker_rejection"),
            (restart + ("injected_readback", "update_id"), "1024915:1", 10, "late_worker_rejection"),
            (restart + ("injected_readback",), None, 20, "late_worker_rejection"),
            (("recovery", "gates", 0, "verified_workers", "1"), None, 20, "fresh_readback"),
            (("recovery", "gates", 1, "from_late_probe_to_release_ns"), 10**12, 10, "fresh_readback"),
            (restart + ("rebuild_ns",), 10**12, 10, "fresh_readback"),
            (("healthy", "first_batch_loss_rows"), None, 20, "worker_loss"),
            (("accounting", "total_card_seconds"), 4945, 10, "device_time"),
            (("accounting", "total_card_seconds"), None, 20, "device_time"),
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "worker-restart.json"
            for keys, value, expected, stage in cases:
                with self.subTest(keys=keys, expected=expected):
                    receipt = json.loads(FIXTURE.read_bytes())
                    target = receipt
                    for key in keys[:-1]:
                        target = target[key]
                    target[keys[-1]] = value
                    path.write_text(json.dumps(receipt), encoding="utf-8")
                    code, output = self.run_receipt(path)
                    self.assertEqual(code, expected, output)
                    report = json.loads(output)
                    self.assertEqual(report["observed_boundary"]["stage"], stage)
                    self.assertEqual(report["check_status"], "blocked" if expected == 10 else "awaiting_evidence")
                    default_code, default_output = self.run_receipt(path, ci=False)
                    self.assertEqual(default_code, 0)
                    self.assertEqual(json.loads(default_output), report)

    def test_repeated_loss_and_missing_heterogeneous_component(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "worker-restart.json"
            for stage, expected in (("worker_loss", 10), ("device_time", 20)):
                with self.subTest(stage=stage):
                    receipt = json.loads(FIXTURE.read_bytes())
                    if stage == "worker_loss":
                        rows = receipt["recovery"]["first_batch_loss_rows"]
                        rows.append(rows[0])
                    else:
                        receipt["accounting"]["rows"].pop()
                    path.write_text(json.dumps(receipt), encoding="utf-8")
                    code, output = self.run_receipt(path)
                    self.assertEqual(code, expected, output)
                    self.assertEqual(json.loads(output)["observed_boundary"]["stage"], stage)

    def test_retired_workers_cannot_reappear_on_different_ranks(self):
        receipt = json.loads(FIXTURE.read_bytes())
        restart = receipt["recovery"]["gates"][1]["restart"]
        for old_rank, current_rank in (("0", "1"), ("1", "0")):
            restart["before"][old_rank].update(
                (field, restart["after"][current_rank][field]) for field in ("pid", "start_tick")
            )
        restart["injected_readback"] = restart["before"]["1"]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "worker-restart.json"
            path.write_text(json.dumps(receipt), encoding="utf-8")
            code, output = self.run_receipt(path)
            self.assertEqual(code, 10, output)
            self.assertEqual(json.loads(output)["observed_boundary"]["stage"], "late_worker_rejection")

    def test_independent_conflicts_and_partial_evidence(self):
        def first_reply(receipt):
            arm = receipt["healthy"]
            request = arm["first_requests"][0]["request"]
            return next(row for row in arm["first_batch_replies"] if row["request"] == request)

        def duplicate_trajectory(receipt):
            arm = receipt["recovery"]
            a, b = arm["first_batch_replies"][:2]
            loss = next(row for row in arm["first_batch_loss_rows"] if row["trajectory"] == b["trajectory"])
            b["trajectory"] = loss["trajectory"] = a["trajectory"]

        def failed_component(receipt):
            rows = receipt["accounting"]["rows"]
            rows.pop()
            rows[-1].update(state="FAILED", exit_code="1:0")

        def imbalanced_components(receipt):
            first, second = receipt["accounting"]["rows"][-2:]
            first["gpu_count"], second["gpu_count"] = 1, 3

        cases = (
            (lambda receipt: first_reply(receipt).update(replica=None), 20, "worker_loss"),
            (duplicate_trajectory, 10, "worker_loss"),
            (failed_component, 10, "device_time"),
            (imbalanced_components, 10, "device_time"),
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "worker-restart.json"
            for mutate, expected, stage in cases:
                with self.subTest(stage=stage, expected=expected):
                    receipt = json.loads(FIXTURE.read_bytes())
                    mutate(receipt)
                    path.write_text(json.dumps(receipt), encoding="utf-8")
                    code, output = self.run_receipt(path)
                    self.assertEqual(code, expected, output)
                    self.assertEqual(json.loads(output)["observed_boundary"]["stage"], stage)

    def test_healthy_replica_scope_must_agree_even_when_local_readbacks_match(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "worker-restart.json"
            for field, value in (("update_id", "1024913:1"), ("parameter", "model.layers.1.mlp.down_proj.weight")):
                with self.subTest(field=field):
                    receipt = json.loads(FIXTURE.read_bytes())
                    gate = receipt["healthy"]["gates"][1]
                    gate[field] = value
                    for row in gate["verified_workers"].values():
                        row[field] = value
                    path.write_text(json.dumps(receipt), encoding="utf-8")
                    code, output = self.run_receipt(path)
                    self.assertEqual(code, 10, output)
                    self.assertEqual(json.loads(output)["observed_boundary"]["stage"], "healthy_readback")


if __name__ == "__main__":
    unittest.main()
