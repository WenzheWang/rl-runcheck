import json
from pathlib import Path
import unittest

from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.derived_state import audit


class DerivedStateTests(unittest.TestCase):
    cases = Path(__file__).resolve().parents[1] / "examples/kimi-k3-kda"

    def receipt(self, name):
        return json.loads((self.cases / f"{name}.json").read_bytes())

    def test_native_controls(self):
        self.assertEqual(audit(self.receipt("stale")),
                         (["worker"], "derived_state", "matches_previous_derived"))
        self.assertEqual(audit(self.receipt("repaired")),
                         (["worker", "derived_state", "fixed_input_output"], None, None))

    def test_missing_derived_is_not_a_stale_diagnosis(self):
        evidence = self.receipt("stale")
        del evidence["active"]["digests"]["derived_weight_sha256"]
        self.assertEqual(audit(evidence), (["worker"], "derived_state", "missing_evidence"))

    def test_source_weight_must_match_before_diagnosing_derived_state(self):
        evidence = self.receipt("stale")
        evidence["active"]["digests"]["source_weight_sha256"] = "1" * 64
        self.assertEqual(audit(evidence), ([], "worker", "digest_mismatch"))

    def test_source_and_derived_digests_do_not_prove_output_match(self):
        evidence = self.receipt("repaired")
        evidence["active"]["digests"]["output_sha256"] = "1" * 64
        self.assertEqual(audit(evidence), (["worker", "derived_state"], "fixed_input_output", "digest_mismatch"))

    def test_previous_match_needs_previous_evidence(self):
        evidence = self.receipt("stale")
        del evidence["previous"]
        self.assertEqual(audit(evidence), (["worker"], "derived_state", "digest_mismatch"))

    def test_rejects_foreign_scope_even_if_the_bytes_match(self):
        for field, value in (("update", 0), ("rank", 1), ("input_sha256", "0" * 64),
                             ("runtime_sha256", "0" * 64), ("layout_sha256", "0" * 64)):
            with self.subTest(field=field):
                evidence = self.receipt("repaired")
                evidence["active"]["scope"][field] = value
                with self.assertRaisesRegex(ContractError, "foreign update"):
                    audit(evidence)

    def test_rejects_current_update_as_prior(self):
        evidence = self.receipt("stale")
        evidence["previous"]["scope"]["update"] = evidence["target"]["update"]
        with self.assertRaisesRegex(ContractError, "earlier update"):
            audit(evidence)

    def test_rejects_reusing_the_active_observation_as_reference(self):
        evidence = self.receipt("stale")
        evidence["cold_reference"] = evidence["active"]
        with self.assertRaisesRegex(ContractError, "observation reused"):
            audit(evidence)

    def test_rejects_reusing_active_origin_for_the_prior_update(self):
        evidence = self.receipt("stale")
        evidence["previous"]["origin"] = evidence["active"]["origin"]
        with self.assertRaisesRegex(ContractError, "observation reused"):
            audit(evidence)

    def test_rejects_malformed_digest_even_after_other_checks_fail(self):
        evidence = self.receipt("stale")
        evidence["active"]["digests"]["output_sha256"] = False
        with self.assertRaisesRegex(ContractError, "SHA-256"):
            audit(evidence)
