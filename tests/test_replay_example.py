import contextlib
import copy
import io
import json
import unittest
from importlib import resources
from unittest.mock import MagicMock, patch

from rl_fault_proxy.cli import main
from rl_fault_proxy.contracts import ContractError, parse_json
from rl_fault_proxy.replay_example import evaluate_packet, evaluate_surrogate_packet


def packet():
    data = resources.files("rl_fault_proxy").joinpath("data/critic_backend.json").read_bytes()
    return parse_json(data)


class ReplayExampleTests(unittest.TestCase):
    def test_surrogate_replay_retains_fault_without_promoting_proxy(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["replay-example", "small-to-large"]), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report["retained_fault"]["first_iteration"], 4)
        self.assertEqual(report["retained_fault"]["optimizer_updates_before_rejection"], 3)
        self.assertLess(report["candidate_to_reference"]["healthy"]["wall_time_s"], 1)
        self.assertGreater(report["candidate_to_reference"]["injected"]["wall_time_s"], 1)
        self.assertEqual(report["gpu_seconds_for_four_trial_allocation"], 60)
        self.assertEqual(report["next_action"], "validate_reward_signal_before_selecting_proxy")

    def test_surrogate_replay_rejects_missing_trigger_and_underreported_allocation(self):
        raw = resources.files("rl_fault_proxy").joinpath("data/small_to_large.json").read_bytes()
        bad = parse_json(raw)
        bad["trials"]["candidate-injected"]["first_nonfinite_iteration"] = None
        with self.assertRaises(ContractError):
            evaluate_surrogate_packet(bad)
        bad = parse_json(raw)
        bad["allocation"]["elapsed_s"] = 3
        with self.assertRaises(ContractError):
            evaluate_surrogate_packet(bad)

    def test_cli_replays_synthetic_evidence(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = main(["replay-example", "critic-backend"])
        self.assertEqual(status, 0)
        report = json.loads(out.getvalue())
        self.assertEqual(report["mode"], "synthetic_replay")
        self.assertEqual(report["status"], "synthetic_packet_consistent")
        self.assertEqual(report["preflight"]["baseline"]["passed"], "flash_attention_2")
        self.assertEqual(report["preflight"]["fixed"]["passed"], "sdpa")
        self.assertEqual([step["global_step"] for step in report["ppo_steps"]], [1, 2])
        self.assertEqual(report["attempts"]["failed_training"]["gpu_seconds"], 5)
        self.assertEqual(report["attempts"]["staging_failure"]["gpu_seconds"], 1)
        self.assertEqual(report["attempts"]["successful_training"]["gpu_seconds"], 24)
        self.assertEqual(report["ppo_branch_allocated_gpu_seconds"], 30)

    def test_corrupt_preflight_fails_closed(self):
        mutations = [
            ("baseline", "loader_sha256", ""),
            ("baseline", "backend_requested", "eager"),
            ("baseline", "call_count", 0),
            ("baseline", "matches", True),
            ("fixed", "backend_passed", "flash_attention_2"),
        ]
        for side, field, replacement in mutations:
            with self.subTest(side=side, field=field):
                bad = copy.deepcopy(packet())
                bad["preflight"][side][field] = replacement
                with self.assertRaises(ContractError):
                    evaluate_packet(bad)

    def test_missing_step_or_exit_fails_closed(self):
        bad = packet()
        del bad["steps"][1]["critic_update_s"]
        with self.assertRaises(ContractError):
            evaluate_packet(bad)
        bad = packet()
        bad["attempts"]["successful_training"]["receipt_exit"] = 1
        with self.assertRaises(ContractError):
            evaluate_packet(bad)

    def test_metric_meanings_and_derived_gpu_seconds(self):
        evidence = packet()
        evidence["steps"][0]["actor_grad_norm"] = 0
        evidence["steps"][1]["critic_grad_norm"] = 0
        evidence["attempts"]["failed_training"]["elapsed_s"] = 6
        report = evaluate_packet(evidence)
        self.assertEqual(report["attempts"]["failed_training"]["gpu_seconds"], 6)
        self.assertEqual(report["ppo_branch_allocated_gpu_seconds"], 31)
        for field, invalid in (("values_s", 0), ("critic_update_s", -1), ("actor_update_s", 0),
                               ("critic_grad_norm", -1), ("actor_grad_norm", float("nan"))):
            with self.subTest(field=field):
                bad = packet()
                bad["steps"][0][field] = invalid
                with self.assertRaises(ContractError):
                    evaluate_packet(bad)
        for field, invalid in (("elapsed_s", -1), ("elapsed_s", 1.5), ("gpu_count", 2)):
            with self.subTest(field=field, invalid=invalid):
                bad = packet()
                bad["attempts"]["staging_failure"][field] = invalid
                with self.assertRaises(ContractError):
                    evaluate_packet(bad)

    def test_invalid_bundled_json_is_error(self):
        with self.assertRaises(ContractError):
            parse_json('{"case":"critic-backend","case":"other"}')

    def test_cli_returns_nonzero_for_corrupt_packet(self):
        bad = packet()
        bad["steps"][0]["values_s"] = 0
        stdout, stderr = io.StringIO(), io.StringIO()
        fake = MagicMock()
        fake.joinpath.return_value.read_bytes.return_value = json.dumps(bad).encode()
        with patch("rl_fault_proxy.replay_example.resources.files", return_value=fake):
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                status = main(["replay-example", "critic-backend"])
        self.assertEqual(status, 2)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("expected positive phase time", stderr.getvalue())
