import csv
import hashlib
import io
import json

import unittest

from rl_fault_proxy.rl_kernel_archive import audit


def packed(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def spec(archive, rounds, validation, n=2):
    return {"schema_version": 1, "archive": archive, "source_commit": "a" * 40,
            "rounds_sha256": hashlib.sha256(rounds).hexdigest(),
            "validation_sha256": hashlib.sha256(validation).hexdigest(),
            "expected_steps": n, "gpu_count": 8, "samples_per_step": 2}


def cuda():
    rows = []
    runs = []
    for group, route, revision in (("G10", "P/P", "a" * 40), ("G11", "R/R", "b" * 40)):
        runs.append({"group": group, "phase": "convergence", "seed": "1234", "rollout_seed": "1234",
                     "num_rollout": "2", "rounds_observed": "2", "run_id": group,
                     "prompt_data_sha256": "c" * 64, "rl_kernel_revision": revision,
                     "vime_revision": revision, "validation_passed": "True", "cudagraph_passed": "True"})
        for step in range(2):
            rows.append({"group": group, "phase": "convergence", "seed": "1234", "rollout_seed": "1234",
                         "run_id": group, "operator_case": route, "step": str(step),
                         "mismatch_count": "1" if group == "G10" else "0", "active_token_count": "10",
                         "mean_abs_dlogp": "0.1" if group == "G10" else "0",
                         "max_abs_dlogp": "0.2" if group == "G10" else "0",
                         "step_time": "2", "raw_reward": "0.5"})
    return rows, runs


def rocm():
    rows = []
    for step in range(2):
        row = {"step": str(step + 1), "log_step_index": str(step)}
        for group in ("g10", "g11"):
            row.update({f"{group}_mismatch_count": "0.5" if group == "g10" else "0",
                        f"{group}_raw_train_train_current_rollout_logprob_numel": "4",
                        f"{group}_max_abs_diff": "0.1" if group == "g10" else "0",
                        f"{group}_step_time_s": "2" if group == "g10" else "4",
                        f"{group}_response_len_mean_tokens": "8" if group == "g10" else "6",
                        f"{group}_raw_rollout_raw_reward": "0.5"})
        rows.append(row)
    validation = {"common": {"steps": 2, "frozen_inputs_equal": True, "frozen_sources_equal": True}}
    for arm, mismatch, maximum, passed in (("g10_pp", 2, 0.2, False), ("g11_rr", 0, 0, True)):
        validation[arm] = {"sample_count": 4, "frozen_sources_match": True,
                           "launcher_returncode": 0, "mismatch_count": mismatch,
                           "element_count": 16, "max_abs_diff": maximum,
                           "validation_passed": passed, "torch_equal": passed}
    return rows, validation


class KernelArchiveTests(unittest.TestCase):
    def test_cuda_recomputes_and_blocks_unmatched_timing(self):
        rows, runs = cuda()
        r, v = packed(rows), packed(runs)
        result = audit(r, v, spec("h100-convergence", r, v))
        self.assertEqual(result["groups"]["g10"]["mismatch_count"], 2)
        self.assertIs(result["groups"]["g11"]["dispatch"]["upstream_validated"], True)
        self.assertIs(result["groups"]["g11"]["dispatch"]["fallback_count"], None)
        self.assertIs(result["performance_comparison_eligible"], False)


    def test_rocm_recomputes_counts_and_pooled_throughput(self):
        rows, validation = rocm()
        r, v = packed(rows), json.dumps(validation).encode()
        result = audit(r, v, spec("mi300x-pr396", r, v))
        self.assertEqual(result["groups"]["g10"]["mismatch_count"], 2)
        self.assertEqual(result["groups"]["g10"]["pooled_tokens_per_gpu_s_after_step_0"], 1)
        self.assertEqual(result["groups"]["g11"]["pooled_tokens_per_gpu_s_after_step_0"], 0.375)
        self.assertIs(result["same_token_workload"], False)
        self.assertIs(result["performance_comparison_eligible"], False)
        self.assertEqual(result["archived_timing_comparison"], "descriptive")

    def test_gpu_count_cannot_rescale_the_pinned_archive(self):
        rows, validation = rocm()
        r, v = packed(rows), json.dumps(validation).encode()
        lock = spec("mi300x-pr396", r, v)
        lock["gpu_count"] = 1
        with self.assertRaisesRegex(ValueError, "eight GPUs"):
            audit(r, v, lock)


    def test_pin_and_steps_and_cohort_and_route_rejected(self):
        rows, runs = cuda()
        r, v = packed(rows), packed(runs)
        bad = spec("h100-convergence", r, v)
        bad["rounds_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            audit(r, v, bad)
        for edit in (lambda rs: rs.pop(0),
                     lambda rs: rs[0].update(seed="999"),
                     lambda rs: rs[0].update(operator_case="R/R")):
            changed = [dict(row) for row in rows]
            edit(changed)
            rr = packed(changed)
            with self.assertRaises(ValueError):
                audit(rr, v, spec("h100-convergence", rr, v))


    def test_rocm_validation_crosswire_rejected(self):
        rows, validation = rocm()
        validation["g11_rr"]["mismatch_count"] = 2
        r, v = packed(rows), json.dumps(validation).encode()
        with self.assertRaises(ValueError):
            audit(r, v, spec("mi300x-pr396", r, v))
