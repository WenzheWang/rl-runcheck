"""Study contract checks that need no model, CUDA device, or trial process."""
from contextlib import redirect_stderr
import copy
import hashlib
from io import StringIO
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from rl_fault_proxy.cli import main
from rl_fault_proxy.contracts import ContractError
from rl_fault_proxy.backends import MockBackend
from rl_fault_proxy.checks import assess
from rl_fault_proxy.contracts import load_json
from rl_fault_proxy.study import (_admit_model, _crosscheck_progress_events, model_source_inventory, validate_study,
                                  run_study, render_study_markdown)


class StudyContractTests(unittest.TestCase):
    def setUp(self):
        self.spec = {'schema_version': 1, 'study_id': 'pilot',
            'backend': 'hf_reinforce_pilot',
            'model': {'path': '/nonexistent/model', 'revision': 'a' * 40,
                      'weights_sha256': 'b' * 64},
            'candidate': {'keep_layers': [0, 2]},
            'execution': {'device': 'cuda', 'steps': 6, 'seed': 17, 'fault_step': 4},
            'failure_origin': 'injected'}

    def test_hf_trial_cli_explains_missing_top_level_dependencies(self):
        for missing, modules in (
            ("torch", {"torch": None}),
            ("transformers", {"torch": ModuleType("torch"), "transformers": None}),
        ):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as directory:
                out = Path(directory) / "trial"
                stderr = StringIO()
                with patch.dict(sys.modules, modules), redirect_stderr(stderr):
                    code = main(["run-hf-trial", "/nonexistent/model", "--out", str(out)])
                self.assertEqual(code, 2)
                self.assertIn(f"run-hf-trial requires {missing}", stderr.getvalue())
                self.assertIn("CUDA/BF16 PyTorch and Transformers", stderr.getvalue())
                self.assertFalse(out.exists())

    def test_exact_contract_and_boolean_rejection(self):
        self.assertIs(validate_study(self.spec), self.spec)
        mutations = (
            ('schema_version', True), ('study_id', ''), ('backend', 'mock'),
            ('failure_origin', 'natural'))
        for key, value in mutations:
            with self.subTest(key=key):
                changed = copy.deepcopy(self.spec)
                changed[key] = value
                with self.assertRaises(ContractError):
                    validate_study(changed)
        for field, value in (('steps', True), ('seed', -1), ('fault_step', 1),
                             ('device', 'cpu')):
            with self.subTest(field=field):
                changed = copy.deepcopy(self.spec)
                changed['execution'][field] = value
                with self.assertRaises(ContractError):
                    validate_study(changed)

    def test_candidate_and_model_binding(self):
        for keep in ([], [2, 0], [0, 0], [True], [-1]):
            with self.subTest(keep=keep):
                changed = copy.deepcopy(self.spec)
                changed['candidate']['keep_layers'] = keep
                with self.assertRaises(ContractError):
                    validate_study(changed)
        changed = copy.deepcopy(self.spec)
        changed['model']['path'] = 'relative/model'
        with self.assertRaises(ContractError):
            validate_study(changed)
        changed = copy.deepcopy(self.spec)
        changed['model']['weights_sha256'] = 'z' * 64
        with self.assertRaises(ContractError):
            validate_study(changed)

    def test_admission_failure_precedes_output_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'study'
            with self.assertRaises(ContractError):
                run_study(self.spec, out)
            self.assertFalse(out.exists())

    def test_source_inventory_binds_optional_tokenizer_asset(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            for name in ('config.json', 'tokenizer_config.json', 'model.safetensors', 'tokenizer.json'):
                (model / name).write_bytes(name.encode())
            spec = copy.deepcopy(self.spec)
            spec['model']['path'] = str(model)
            spec['model']['weights_sha256'] = hashlib.sha256(b'model.safetensors').hexdigest()
            admission = _admit_model(spec)
            original = admission['source_inventory']
            (model / 'tokenizer.json').write_bytes(b'changed tokenizer')
            changed = model_source_inventory(model)
            self.assertNotEqual(changed, original)
            self.assertEqual(changed['model.safetensors'], original['model.safetensors'])
            (model / 'tokenizer.json').unlink()
            (model / 'tokenizer.json').symlink_to(model / 'config.json')
            with self.assertRaises(ContractError):
                model_source_inventory(model)

    def test_markdown_does_not_call_healthy_overall_pass(self):
        trial = {'overall': 'uncovered', 'optimizer_updates': 6,
                 'parameter_count': 100, 'cuda_max_memory_allocated': 1000,
                 'wall_time_s': 2.0}
        summary = {'study_id': 'pilot', 'trials': {
            'reference-healthy': trial, 'candidate-healthy': trial,
            'reference-injected': {**trial, 'overall': 'anomaly'},
            'candidate-injected': {**trial, 'overall': 'anomaly'}},
            'limitations': ['Injected fault only.']}
        rendered = render_study_markdown(summary)
        self.assertIn('| reference-healthy | uncovered |', rendered)
        self.assertNotIn('| reference-healthy | pass |', rendered)
        self.assertIn('Injected fault only.', rendered)

    def test_exposure_shortfall_is_uncovered_when_version_metric_is_clean(self):
        """Mirror the HF injected trace: one fewer update than the declared exposure."""
        manifest = load_json(Path(__file__).resolve().parents[1] / 'examples/mock-healthy.json')
        evidence = MockBackend().execute(manifest)
        case = manifest['cases'][0]
        record = evidence['cases'][case['id']]
        case['checks'] = [{'metric': 'policy_version_error_count', 'max': 0}]
        case['min_exposure'] = {'optimizer_updates': 6}
        record['metrics'] = {'policy_version_error_count': [0]}
        record['exposure'] = {'optimizer_updates': 3}
        from rl_fault_proxy.contracts import canonical_hash
        evidence['manifest_sha256'] = canonical_hash(manifest)
        verdicts = {item['id']: item['verdict'] for item in assess(manifest, evidence)['cases']}
        self.assertEqual(verdicts[case['id']], 'uncovered')

    def test_progress_event_crosscheck_rejects_reward_and_state_tampering(self):
        """A small injected final step retains the prior policy version."""
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            health = {'nonfinite_count': 1, 'missing_tensor_count': 0, 'element_count': 2}
            step = {'samples': [{'response_mask_count': 2}, {'response_mask_count': 1}],
                    'from_state_sha256': 'initial', 'to_state_sha256': 'initial',
                    'generated_tokens': 3, 'mean_reward': 0.6, 'gradient_health': health,
                    'norm_nonfinite_count': 0, 'optimizer_step': 0, 'applied': False}
            records = [
                {'kind': 'run_start', 'payload': {'initial_policy_version': 'initial',
                                                  'initial_state_id': 'initial'}},
                {'kind': 'rollout', 'payload': {'iteration': 0, 'rollout_id': 'r0',
                    'policy_version': 'initial', 'sample_count': 2, 'generated_tokens': 3}},
                {'kind': 'reward', 'payload': {'iteration': 0, 'rollout_id': 'r0',
                    'reward_count': 2, 'mean_reward': 0.6}},
                {'kind': 'optimizer_step', 'payload': {'iteration': 0, 'rollout_id': 'r0',
                    'from_policy_version': 'initial', 'to_policy_version': 'initial',
                    'optimizer_step': 0, 'applied': False, 'nonfinite_count': 1,
                    'measurements': {'missing_tensor_count': 0, 'element_count': 2,
                                     'norm_nonfinite_count': 0}}}]
            (folder / 'events.jsonl').write_text(''.join(json.dumps(item) + '\n' for item in records))
            summary = {'initial_state_sha256': 'initial', 'final_state_sha256': 'initial'}
            _crosscheck_progress_events(folder, [step], summary)
            altered = copy.deepcopy(step)
            altered['mean_reward'] = 0.7
            with self.assertRaises(ContractError):
                _crosscheck_progress_events(folder, [altered], summary)
            altered = copy.deepcopy(step)
            altered['to_state_sha256'] = 'different'
            with self.assertRaises(ContractError):
                _crosscheck_progress_events(folder, [altered], summary)


if __name__ == '__main__':
    unittest.main()
