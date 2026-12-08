"""Four-trial, injected-fault HF pilot with reproducible bundle reassessment."""
from __future__ import annotations

import hashlib
import json
import math
import re
import stat
import subprocess
import sys
from pathlib import Path

from .contracts import ContractError, canonical_hash, load_json, object_keys, nonempty, parse_json
from .verification import verify_events

TRIALS = ('reference-healthy', 'candidate-healthy', 'reference-injected', 'candidate-injected')
FILES = ('manifest.json', 'run-identity.json', 'summary.json', 'progress.json', 'events.jsonl',
         'plan.json', 'evidence.json', 'report.json', 'report.md', 'events-receipt.json')
MAX_FILE = 64 * 1024 * 1024
SOURCE_FILES = ('config.json', 'generation_config.json', 'tokenizer_config.json',
                'tokenizer.json', 'vocab.json', 'merges.txt', 'special_tokens_map.json',
                'added_tokens.json', 'tokenizer.model', 'chat_template.jinja',
                'model.safetensors')
REQUIRED_SOURCE_FILES = {'config.json', 'tokenizer_config.json', 'model.safetensors'}


def _integer(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        raise ContractError(f'{label}: expected integer in {low}..{high}')


def validate_study(spec):
    object_keys(spec, {'schema_version', 'study_id', 'backend', 'model', 'candidate',
                       'execution', 'failure_origin'}, set(), 'study')
    if spec['schema_version'] != 1 or type(spec['schema_version']) is not int:
        raise ContractError('study schema_version must be 1')
    nonempty(spec['study_id'], 'study_id')
    if spec['backend'] != 'hf_reinforce_pilot':
        raise ContractError('backend must be hf_reinforce_pilot')
    object_keys(spec['model'], {'path', 'revision', 'weights_sha256'}, set(), 'model')
    model = spec['model']
    if type(model['path']) is not str or not Path(model['path']).is_absolute():
        raise ContractError('model.path must be an absolute local path')
    for key, length in (('revision', 40), ('weights_sha256', 64)):
        if type(model[key]) is not str or not re.fullmatch(r'[0-9a-f]{' + str(length) + r'}', model[key]):
            raise ContractError(f'model.{key} must be {length} lowercase hex digits')
    object_keys(spec['candidate'], {'keep_layers'}, set(), 'candidate')
    keep = spec['candidate']['keep_layers']
    if (type(keep) is not list or not keep or any(type(i) is not int or i < 0 for i in keep)
            or keep != sorted(set(keep))):
        raise ContractError('candidate.keep_layers must be unique ascending nonnegative integers')
    object_keys(spec['execution'], {'device', 'steps', 'seed', 'fault_step'}, set(), 'execution')
    exe = spec['execution']
    if exe['device'] != 'cuda':
        raise ContractError('execution.device must be cuda')
    _integer(exe['steps'], 2, 20, 'execution.steps')
    if type(exe['seed']) is not int or exe['seed'] < 0:
        raise ContractError('execution.seed must be a nonnegative integer')
    _integer(exe['fault_step'], 2, exe['steps'], 'execution.fault_step')
    if spec['failure_origin'] != 'injected':
        raise ContractError('failure_origin must be injected')
    canonical_hash(spec)
    return spec


def _bounded(path, limit=MAX_FILE):
    try:
        info = path.lstat()
    except OSError as exc:
        raise ContractError(f'missing file: {path}') from exc
    if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
        raise ContractError(f'nonregular or oversized file: {path}')
    return info


def _hash_file(path, limit=MAX_FILE):
    before = _bounded(path, limit)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    after = _bounded(path, limit)
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise ContractError(f'file changed while hashing: {path}')
    return {'sha256': digest.hexdigest(), 'size': after.st_size}


def _save(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')


def model_source_inventory(model_path):
    """Hash the local top-level assets this HF pilot can load; reject file links."""
    model = Path(model_path)
    if model.is_symlink() or not model.is_dir():
        raise ContractError('model.path must be a regular directory')
    inventory = {}
    for name in SOURCE_FILES:
        path = model / name
        if path.is_symlink():
            raise ContractError(f'model source symlink: {name}')
        if path.exists():
            inventory[name] = _hash_file(path, 4 * 1024**3 if name == 'model.safetensors' else MAX_FILE)
        elif name in REQUIRED_SOURCE_FILES:
            raise ContractError(f'missing model source: {name}')
    return inventory


def _admit_model(spec):
    inventory = model_source_inventory(spec['model']['path'])
    weights = inventory['model.safetensors']
    if weights['sha256'] != spec['model']['weights_sha256']:
        raise ContractError('model.safetensors SHA256 mismatch')
    return {'declared_revision': spec['model']['revision'], 'source_inventory': inventory,
            'weights': weights, 'config': inventory['config.json'],
            'tokenizer_config': inventory['tokenizer_config.json'],
            'scope': 'local file integrity; revision is declared metadata, not authenticated'}


def _trial_expected(name, spec):
    candidate = name.startswith('candidate')
    injected = name.endswith('injected')
    return candidate, injected, spec['execution']['fault_step'] if injected else None


def _crosscheck_progress_events(folder, progress, summary):
    """Bind HF progress and state fingerprints to the reassessed event trace."""
    trace = folder / 'events.jsonl'
    _bounded(trace)
    with trace.open('rb') as stream:
        records = [parse_json(line, str(trace)) for line in stream]
    if not records or records[0].get('kind') != 'run_start':
        raise ContractError('missing event header')
    header = records[0]['payload']
    if (summary['initial_state_sha256'] != header['initial_policy_version'] or
            summary['initial_state_sha256'] != header['initial_state_id']):
        raise ContractError('summary initial state disagrees with event header')
    by_kind = {}
    for record in records[1:]:
        kind = record['kind']
        if kind in ('rollout', 'reward', 'optimizer_step'):
            index = record['payload']['iteration']
            key = (index, kind)
            if key in by_kind:
                raise ContractError(f'duplicate trial event: {key}')
            by_kind[key] = record['payload']
    if len(by_kind) != 3 * len(progress):
        raise ContractError('trial event count disagrees with progress')
    for index, step in enumerate(progress):
        try:
            rollout = by_kind[index, 'rollout']
            reward = by_kind[index, 'reward']
            optimizer = by_kind[index, 'optimizer_step']
            samples = step['samples']
            health = step['gradient_health']
            measurements = optimizer['measurements']
            expected_measurements = {**{k: v for k, v in health.items() if k != 'nonfinite_count'},
                                     'norm_nonfinite_count': step['norm_nonfinite_count']}
            matching = (
                rollout['rollout_id'] == reward['rollout_id'] == optimizer['rollout_id'] and
                rollout['policy_version'] == step['from_state_sha256'] and
                rollout['sample_count'] == reward['reward_count'] == len(samples) and
                rollout['generated_tokens'] == step['generated_tokens'] ==
                    sum(item['response_mask_count'] for item in samples) and
                reward['mean_reward'] == step['mean_reward'] and
                optimizer['from_policy_version'] == step['from_state_sha256'] and
                optimizer['to_policy_version'] == step['to_state_sha256'] and
                optimizer['optimizer_step'] == step['optimizer_step'] and
                optimizer['applied'] is step['applied'] and
                optimizer['nonfinite_count'] == health['nonfinite_count'] + step['norm_nonfinite_count'] and
                measurements == expected_measurements)
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractError(f'invalid trial progress/event fields at step {index}') from exc
        if not matching:
            raise ContractError(f'trial progress disagrees with events at step {index}')
    if (progress[0]['from_state_sha256'] != summary['initial_state_sha256'] or
            progress[-1]['to_state_sha256'] != summary['final_state_sha256'] or
            by_kind[len(progress) - 1, 'optimizer_step']['to_policy_version'] != summary['final_state_sha256']):
        raise ContractError('trial summary state disagrees with progress/events')


def assemble_summary(spec, root):
    """Reassess the four saved event traces and compare their actual HF summaries."""
    validate_study(spec)
    root = Path(root)
    admission = load_json(root / 'model-admission.json')
    if admission['declared_revision'] != spec['model']['revision'] or admission['weights']['sha256'] != spec['model']['weights_sha256']:
        raise ContractError('model admission disagrees with study spec')
    if (admission['source_inventory']['model.safetensors'] != admission['weights'] or
            admission['source_inventory']['config.json'] != admission['config'] or
            admission['source_inventory']['tokenizer_config.json'] != admission['tokenizer_config']):
        raise ContractError('model admission inventory mismatch')
    trials = {}
    baseline = None
    initial_states = {}
    for name in TRIALS:
        folder = root / name
        if folder.is_symlink() or not folder.is_dir():
            raise ContractError(f'missing trial directory: {name}')
        fingerprints = {file: _hash_file(folder / file) for file in FILES}
        fresh = verify_events(folder, folder / 'events.jsonl')
        manifest, identity, summary, report = (load_json(folder / file) for file in
            ('manifest.json', 'run-identity.json', 'summary.json', 'report.json'))
        candidate, injected, fault_step = _trial_expected(name, spec)
        comparable = {key: identity.get(key) for key in ('model_path', 'model_config_sha256',
            'model_type', 'original_layers', 'device', 'dtype', 'seed', 'torch_version',
            'transformers_version', 'source_sha256', 'model_source_inventory')}
        comparable.update({key: manifest['evaluation'].get(key) for key in ('dataset_id', 'oracle_id')})
        comparable.update({key: manifest['event_contract'].get(key) for key in ('algorithm_id', 'reward_id', 'sampling_id')})
        if baseline is None:
            baseline = comparable
        elif comparable != baseline:
            raise ContractError(f'trial identity mismatch: {name}')
        if (identity['model_path'] != spec['model']['path'] or
                identity['model_config_sha256'] != admission['config']['sha256'] or
                identity.get('model_source_inventory') != admission['source_inventory'] or
                identity['seed'] != spec['execution']['seed'] or identity['device'] != 'cuda' or
                identity['dtype'] != 'bfloat16' or
                identity.get('all_parameters_trainable') is not True):
            raise ContractError(f'trial model/execution mismatch: {name}')
        expected_map = spec['candidate']['keep_layers'] if candidate else list(range(identity['original_layers']))
        if identity['layer_map'] != expected_map or summary['layer_map'] != expected_map:
            raise ContractError(f'layer map mismatch: {name}')
        transforms = manifest['proxy']['transforms']
        expected_transforms = ([{'kind': 'layer_prune', 'parameters': {
            'original_layers': identity['original_layers'], 'keep_indices': expected_map}}]
            if candidate else [])
        if transforms != expected_transforms:
            raise ContractError(f'manifest transform mismatch: {name}')
        if candidate and (len(expected_map) >= identity['original_layers'] or expected_map[-1] >= identity['original_layers']):
            raise ContractError('candidate must be a smaller valid layer subset')
        expected_updates = fault_step - 1 if injected else spec['execution']['steps']
        expected_overall = 'anomaly' if injected else 'uncovered'
        progress = load_json(folder / 'progress.json')['steps']
        expected_length = fault_step if injected else spec['execution']['steps']
        if type(progress) is not list or len(progress) != expected_length:
            raise ContractError(f'progress length mismatch: {name}')
        for index, step in enumerate(progress, 1):
            fault_here = injected and index == fault_step
            if (step['iteration'] != index - 1 or step['fault_injected'] is not fault_here or
                    step['applied'] is fault_here or
                    step['optimizer_step'] != (index - 1 if fault_here else index)):
                raise ContractError(f'progress fault/update mismatch: {name} step {index}')
        _crosscheck_progress_events(folder, progress, summary)
        initial_states[name] = summary['initial_state_sha256']
        verdicts = {case['id']: case['verdict'] for case in report['cases']}
        if (summary['optimizer_updates'] != expected_updates or
                summary['requested_steps'] != spec['execution']['steps'] or
                summary['status'] != 'verified' or summary['origin'] != 'imported' or
                summary['fault_injected'] is not injected or
                summary['checkpoint_reload_verified'] is not True or
                summary['overall'] != report['overall'] or report['overall'] != expected_overall or
                summary['case_verdicts'] != verdicts or
                verdicts.get('full-optimizer-unobserved') != 'uncovered' or
                verdicts.get('numeric') != ('anomaly' if injected else 'pass') or
                verdicts.get('control') != ('anomaly' if injected else 'pass') or
                verdicts.get('version') != ('uncovered' if injected else 'pass') or
                summary['bundle_verification'] != fresh or
                summary['parameter_count'] != identity['parameter_count']):
            raise ContractError(f'trial result mismatch: {name}')
        for metric in ('parameter_count', 'cuda_max_memory_allocated', 'wall_time_s'):
            value = summary[metric]
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ContractError(f'invalid trial telemetry: {name}.{metric}')
        trials[name] = {'overall': report['overall'], 'case_verdicts': verdicts,
            'optimizer_updates': expected_updates, 'fault_injected': injected,
            'parameter_count': summary['parameter_count'],
            'cuda_max_memory_allocated': summary['cuda_max_memory_allocated'],
            'wall_time_s': summary['wall_time_s'], 'files': fingerprints,
            'event_verification': fresh}
        trials[name].update(gradient_alert_timing(progress, summary['wall_time_s']))
    if not (trials['candidate-healthy']['parameter_count'] < trials['reference-healthy']['parameter_count'] and
            trials['candidate-injected']['parameter_count'] < trials['reference-injected']['parameter_count']):
        raise ContractError('candidate parameter count must be smaller')
    for prefix in ('reference', 'candidate'):
        if initial_states[prefix + '-healthy'] != initial_states[prefix + '-injected']:
            raise ContractError(f'{prefix} healthy/injected initial states differ')
        if trials[prefix + '-healthy']['parameter_count'] != trials[prefix + '-injected']['parameter_count']:
            raise ContractError(f'{prefix} healthy/injected parameter counts differ')
    ratios = {}
    for suffix in ('healthy', 'injected'):
        ref, cand = trials['reference-' + suffix], trials['candidate-' + suffix]
        ratios[suffix] = {key: cand[key] / ref[key] for key in
                           ('parameter_count', 'cuda_max_memory_allocated', 'wall_time_s')}
    return {'schema_version': 1, 'study_id': spec['study_id'], 'spec_sha256': canonical_hash(spec),
        'model_admission_sha256': _hash_file(root / 'model-admission.json'),
        'failure_origin': 'injected', 'result': 'injected_fault_retained', 'trials': trials,
        'candidate_to_reference_ratios': ratios,
        'limitations': ['Injected gradient fault only; no natural-fault recall or generalization claim.',
            'Healthy overall remains uncovered because full optimizer state is unobserved.',
            'Telemetry ratios are observations from these runs, not a performance benchmark or confidence interval.',
            'Bundle verification does not recertify saved checkpoint payloads or authenticate model revision.']}


def gradient_alert_timing(progress, wall_time_s):
    """Return telemetry for instrumented trials while preserving the archived v1 summary."""
    field = 'gradient_alert_since_trial_start_s'
    if not any(field in step for step in progress):
        return {}
    alerts = []
    for step in progress:
        if field not in step:
            raise ContractError('partial gradient alert timing')
        elapsed = step[field]
        if step['applied']:
            if elapsed is not None:
                raise ContractError('successful update recorded a gradient alert')
        elif type(elapsed) not in (float, int) or not math.isfinite(elapsed) or not 0 < elapsed <= wall_time_s:
            raise ContractError('invalid gradient alert time since trial start')
        else:
            alerts.append(elapsed)
    return {'first_detection_time_s': min(alerts, default=None)}


def render_study_markdown(summary):
    lines = [f"# Study: {summary['study_id']}", '',
             'Result: injected fault retained in reference and candidate.', '',
             '| Trial | Overall | Updates | Parameters | Peak allocated bytes | Wall seconds |',
             '| --- | --- | ---: | ---: | ---: | ---: |']
    for name in TRIALS:
        trial = summary['trials'][name]
        lines.append(f"| {name} | {trial['overall']} | {trial['optimizer_updates']} | {trial['parameter_count']} | {trial['cuda_max_memory_allocated']} | {trial['wall_time_s']:.3f} |")
    lines.extend(['', 'Ratios are candidate/reference observations for each condition.', ''])
    lines.extend(f'- {item}' for item in summary['limitations'])
    return '\n'.join(lines) + '\n'


def run_study(spec, out):
    validate_study(spec)
    admission = _admit_model(spec)
    root = Path(out).expanduser().absolute()
    try:
        root.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        raise ContractError(f'cannot create exclusive study output: {exc}') from exc
    _save(root / 'study-spec.json', spec)
    _save(root / 'model-admission.json', admission)
    for name in TRIALS:
        candidate, injected, fault = _trial_expected(name, spec)
        command = [sys.executable, '-m', 'rl_fault_proxy', 'run-hf-trial', spec['model']['path'],
                   '--out', str(root / name), '--device', 'cuda', '--steps', str(spec['execution']['steps']),
                   '--seed', str(spec['execution']['seed'])]
        if candidate:
            command.extend(['--keep-layers', ','.join(map(str, spec['candidate']['keep_layers']))])
        if injected:
            command.extend(['--fault-step', str(fault)])
        completed = subprocess.run(command, capture_output=True, text=True)
        (root / f'{name}.stdout').write_text(completed.stdout, encoding='utf-8')
        (root / f'{name}.stderr').write_text(completed.stderr, encoding='utf-8')
        if completed.returncode:
            _save(root / 'study-status.json', {'status': 'failed', 'trial': name,
                'returncode': completed.returncode})
            raise ContractError(f'trial {name} failed with exit code {completed.returncode}')
        if model_source_inventory(spec['model']['path']) != admission['source_inventory']:
            _save(root / 'study-status.json', {'status': 'failed', 'trial': name,
                'reason': 'model source changed'})
            raise ContractError(f'model source changed during trial {name}')
    if model_source_inventory(spec['model']['path']) != admission['source_inventory']:
        _save(root / 'study-status.json', {'status': 'failed', 'reason': 'model source changed'})
        raise ContractError('model source changed during study')
    summary = assemble_summary(spec, root)
    _save(root / 'study-summary.json', summary)
    (root / 'study-report.md').write_text(render_study_markdown(summary), encoding='utf-8')
    _save(root / 'study-status.json', {'status': 'verified'})
    return summary


def verify_study(out, *, benchmark=False):
    root = Path(out)
    if root.is_symlink() or not root.is_dir():
        raise ContractError('study output must be a regular directory')
    for file in ('study-spec.json', 'model-admission.json', 'study-summary.json',
                 'study-report.md', 'study-status.json'):
        _bounded(root / file)
    spec = load_json(root / 'study-spec.json')
    summary = assemble_summary(spec, root)
    if load_json(root / 'study-summary.json') != summary:
        raise ContractError('study summary mismatch')
    if (root / 'study-report.md').read_text(encoding='utf-8') != render_study_markdown(summary):
        raise ContractError('study report mismatch')
    if load_json(root / 'study-status.json') != {'status': 'verified'}:
        raise ContractError('study status mismatch')
    receipt = {'status': 'verified', 'result': summary['result'],
            'scope': 'saved bundle integrity and event reassessment; checkpoint payload not recertified',
            'study_id': spec['study_id'], 'spec_sha256': summary['spec_sha256']}
    if benchmark:
        from .iteration import benchmark_verified_study
        receipt['tool_benchmark'] = benchmark_verified_study(spec, summary)
    return receipt
