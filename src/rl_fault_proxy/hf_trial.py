"""Bounded local Hugging Face causal-LM REINFORCE trial."""
from __future__ import annotations

import hashlib
import json
import gc
import math
from pathlib import Path
import time
import uuid

from .checks import assess
from .contracts import ContractError
from .event_contracts import PROTOCOL, make_header
from .event_writer import EventWriter
from .online_events import import_event_trace
from .planner import make_plan
from .report import render_markdown
from .study import model_source_inventory
from .torch_observations import summarize_tensors
from .verification import verify_events


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _save(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')


def _fingerprint(named):
    h = hashlib.sha256()
    for name, value in sorted(named):
        t = value.detach().cpu().contiguous()
        h.update(name.encode() + b'\0')
        h.update(str(t.dtype).encode() + b'\0')
        h.update(json.dumps(list(t.shape)).encode() + b'\0')
        h.update(t.view(__import__('torch').uint8).numpy().tobytes())
    return h.hexdigest()


def _optimizer_inventory(optimizer):
    result = {}
    for state in optimizer.state.values():
        for key, value in state.items():
            if hasattr(value, 'dtype'):
                label = f'{key}:{value.dtype}'
                result[label] = result.get(label, 0) + 1
    return result


def run_trial(model_path, out, *, device='cuda', keep_layers=None, steps=6, seed=17, fault_step=None):
    """Run a fresh, one-rank functional RL trial on an existing local snapshot."""
    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ModuleNotFoundError as exc:
        if exc.name not in {"torch", "transformers"}:
            raise
        raise ContractError(
            f"run-hf-trial requires {exc.name}. Use an environment with CUDA/BF16 PyTorch and Transformers."
        ) from exc

    source = Path(model_path).expanduser().resolve()
    if not source.is_dir() or not (source / 'config.json').is_file():
        raise ValueError('model_path must be a local model directory with config.json')
    source_inventory = model_source_inventory(source)
    if device != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('CUDA with BF16 is required; no CPU fallback')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA device does not support BF16')
    if type(steps) is not int or not 1 <= steps <= 20:
        raise ValueError('steps must be 1..20')
    if type(seed) is not int or type(fault_step) not in (int, type(None)) or (fault_step is not None and not 1 <= fault_step <= steps):
        raise ValueError('invalid seed or fault_step')
    if keep_layers is not None and (not isinstance(keep_layers, (list, tuple)) or not keep_layers or
        any(type(i) is not int or i < 0 for i in keep_layers) or list(keep_layers) != sorted(set(keep_layers))):
        raise ValueError('keep_layers must be unique ascending nonnegative indices')
    output = Path(out).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    config_sha = _sha((source / 'config.json').read_bytes())
    tokenizer = AutoTokenizer.from_pretrained(str(source), trust_remote_code=False, local_files_only=True,
                                               padding_side='left')
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    actor = AutoModelForCausalLM.from_pretrained(str(source), trust_remote_code=False,
                local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation='eager')
    family = getattr(actor.config, 'model_type', None)
    if family not in ('qwen2', 'qwen3') or not hasattr(actor, 'model') or not hasattr(actor.model, 'layers'):
        raise ValueError('only Qwen2/Qwen3-family .model.layers causal models are supported')
    layers = actor.model.layers
    if not isinstance(layers, torch.nn.ModuleList):
        raise ValueError('model.layers must be ModuleList')
    original_count = len(layers)
    chosen = list(range(original_count)) if keep_layers is None else list(keep_layers)
    if not chosen or chosen[-1] >= original_count:
        raise ValueError('keep_layers indices outside original layers')
    if keep_layers is not None:
        actor.model.layers = torch.nn.ModuleList([layers[i] for i in chosen])
        for cfg in (actor.config, actor.model.config):
            cfg.num_hidden_layers = len(chosen)
            layer_types = getattr(cfg, 'layer_types', None)
            if isinstance(layer_types, list) and len(layer_types) == original_count:
                cfg.layer_types = [layer_types[i] for i in chosen]
        for new_index, layer in enumerate(actor.model.layers):
            if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, 'layer_idx'):
                layer.self_attn.layer_idx = new_index
    del layers
    gc.collect()
    actor.to('cuda')
    for p in actor.parameters():
        p.requires_grad_(True)
    parameter_count = sum(p.numel() for p in actor.parameters())
    optimizer = torch.optim.AdamW(actor.parameters(), lr=1e-5, eps=1e-8, weight_decay=0)
    initial = _fingerprint(actor.state_dict().items())
    repo_root = Path(__file__).resolve().parents[2]
    source_files = sorted((repo_root / 'src').glob('**/*.py'))
    script = repo_root / 'scripts' / 'run_hf_trial.py'
    identity = {str(p.relative_to(repo_root)): _sha(p.read_bytes()) for p in source_files}
    identity['scripts/run_hf_trial.py'] = _sha(script.read_bytes()) if script.is_file() else None
    producer = _sha(json.dumps(identity, sort_keys=True).encode())
    prompt_texts = [f'Reply with only the digit {n}.' for n in range(1, 5)]
    dataset_id = 'four-digit-instruction-v1-' + _sha(json.dumps(prompt_texts).encode())[:16]
    algorithm, reward_id, sampling_id = 'reinforce-adamw-full-v1', 'functional-digit-v1', 'two-samples-temp1-top-p1-eight-tokens-v1'
    execution = {'protocol': PROTOCOL, 'mode': 'S', 'expected_train_ranks': [0],
        'expected_rollout_workers': ['local-rollout'], 'initial_policy_version': initial,
        'initial_optimizer_step': 0, 'initial_state_id': initial, 'algorithm_id': algorithm,
        'reward_id': reward_id, 'sampling_id': sampling_id}
    cases = [('control', [{'metric':'trace_complete','min':1},{'metric':'protocol_error_count','max':0},{'metric':'failed_run_count','max':0}]),
             ('numeric', [{'metric':'train_nonfinite_count','max':0},{'metric':'train_missing_tensor_count','max':0},{'metric':'train_element_count','min':1}]),
             ('version', [{'metric':'policy_version_error_count','max':0}])]
    manifest = {'schema_version':1,'run_id':'hf-trial-'+uuid.uuid4().hex,'backend':'import',
        'model':{'id':str(source),'revision':initial},
        'proxy':{'id':f'qwen-layers-{len(chosen)}-{initial[:12]}','update_scope':'full_parameter',
                 'transforms':[{'kind':'layer_prune','parameters':{'original_layers':original_count,
                                                                  'keep_indices':chosen}}] if keep_layers is not None else [],
                 'mapping_id':'local-qwen-layer-map-' + _sha(json.dumps(chosen).encode())[:16]},
        'evaluation':{'dataset_id':dataset_id,'split':'development','oracle_id':reward_id,'checker_version':'v1'},
        'event_contract':execution,
        'cases':[{'id':name,'mode':'S','requires_conditions':['online_event_trace'],
                  'requires_capabilities':[],'min_exposure':{'optimizer_updates':steps},'checks':checks}
                 for name,checks in cases] +
                [{'id':'full-optimizer-unobserved','mode':'S','requires_conditions':['online_event_trace'],
                  'requires_capabilities':['full_optimizer'],'min_exposure':{},
                  'checks':[{'metric':'train_nonfinite_count','max':0}]}]}
    _save(output/'manifest.json',manifest)
    _save(output/'run-identity.json', {'model_path':str(source),'model_config_sha256':config_sha,
        'model_source_inventory':source_inventory,
        'model_revision_metadata':getattr(actor.config,'_commit_hash',None),'model_type':family,
        'original_layers':original_count,'layer_map':chosen,'parameter_count':parameter_count,
        'all_parameters_trainable':all(p.requires_grad for p in actor.parameters()),
        'parameter_dtype_inventory':{str(k):sum(p.numel() for p in actor.parameters() if p.dtype == k)
                                      for k in {p.dtype for p in actor.parameters()}},
        'device':'cuda','dtype':'bfloat16','seed':seed,'torch_version':torch.__version__,
        'transformers_version':transformers.__version__,'source_sha256':identity,
        'reward_note':'0.1 functional floor, plus 1.0 for exact digit; not a convergence recommendation',
        'scope':'local pretrained HF RL pilot; no verl training, distributed copy proof, original-model stability, or natural-fault proof'})
    header=make_header(manifest,mode='S',origin='imported',expected_train_ranks=[0],
        expected_rollout_workers=['local-rollout'],initial_policy_version=initial,initial_optimizer_step=0,
        initial_state_id=initial,producer_revision=producer,algorithm_id=algorithm,
        reward_id=reward_id,sampling_id=sampling_id,mapping_valid=True)
    progress=[]
    updates=0
    previous=initial
    with EventWriter(output/'events.jsonl',header) as writer:
        for iteration in range(steps):
            tic=time.perf_counter()
            if _fingerprint(actor.state_dict().items()) != previous:
                raise RuntimeError('local actor state changed before rollout')
            actor.eval()
            samples=[]
            for digit,prompt in enumerate(prompt_texts,1):
                rendered=tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,
                    add_generation_prompt=True) if tokenizer.chat_template else prompt
                encoded=tokenizer(rendered,return_tensors='pt',truncation=True,max_length=96,padding=True).to('cuda')
                prompt_ids=encoded['input_ids'][0]
                prompt_mask=encoded['attention_mask'][0]
                for _ in range(2):
                    with torch.no_grad():
                        seq=actor.generate(input_ids=encoded['input_ids'],attention_mask=encoded['attention_mask'],
                            do_sample=True,temperature=1.0,top_p=1.0,max_new_tokens=8,
                            pad_token_id=tokenizer.pad_token_id)[0]
                    continuation=seq[len(prompt_ids):]
                    eos=tokenizer.eos_token_id
                    eos_positions=(continuation==eos).nonzero(as_tuple=False).flatten().tolist() if eos is not None else []
                    if eos_positions:
                        continuation=continuation[:eos_positions[0]+1]
                    if continuation.numel()==0:
                        raise RuntimeError('generation returned zero response tokens')
                    decoded=tokenizer.decode(continuation,skip_special_tokens=True).strip()
                    reward=1.1 if decoded==str(digit) else 0.1
                    samples.append({'prompt':prompt,'target':str(digit),'response':decoded,'reward':reward,
                        'prompt_ids':prompt_ids,'prompt_mask':prompt_mask,'response_ids':continuation})
            rollout_id=f'rollout-{iteration}'
            generated_tokens=sum(s['response_ids'].numel() for s in samples)
            writer.emit('rollout',{'iteration':iteration,'rollout_id':rollout_id,'policy_version':previous,
                'generated_tokens':generated_tokens,'sample_count':len(samples)})
            mean_reward=sum(s['reward'] for s in samples)/len(samples)
            writer.emit('reward',{'iteration':iteration,'rollout_id':rollout_id,'reward_id':reward_id,
                'reward_count':len(samples),'mean_reward':mean_reward})
            actor.train()
            optimizer.zero_grad(set_to_none=True)
            losses=[]
            for sample in samples:
                ids=torch.cat([sample['prompt_ids'],sample['response_ids']])[None,:]
                mask=torch.cat([sample['prompt_mask'],torch.ones_like(sample['response_ids'])])[None,:]
                logits=actor(input_ids=ids,attention_mask=mask,use_cache=False).logits
                start_index=sample['prompt_ids'].numel()-1
                selected=logits[:,start_index:-1,:].float()
                logprob=torch.log_softmax(selected,dim=-1).gather(-1,sample['response_ids'][None,:,None]).squeeze(-1)
                loss=-sample['reward']*logprob.mean()/len(samples)
                loss.backward()
                losses.append(float(loss.detach()))
                del ids, mask, logits, selected, logprob, loss
            fault_here=fault_step==iteration+1
            if fault_here:
                first=next(p for p in actor.parameters() if p.grad is not None)
                first.grad.view(-1)[0]=float('inf')
            health=summarize_tensors({name:p.grad for name,p in actor.named_parameters()})
            applied=health['nonfinite_count']==0 and health['missing_tensor_count']==0 and health['element_count']>0
            clip_norm=None
            norm_nonfinite_count=0
            if applied:
                clip_norm=float(torch.nn.utils.clip_grad_norm_(actor.parameters(),1.0).item())
                if math.isfinite(clip_norm):
                    optimizer.step()
                    updates+=1
                    parameter_health=summarize_tensors(dict(actor.named_parameters()))
                    if parameter_health['nonfinite_count'] or parameter_health['missing_tensor_count']:
                        _save(output/'post-update-failure.json', {'iteration':iteration,
                            'optimizer_step':updates,'parameter_health':parameter_health})
                        raise RuntimeError('post-update parameters are nonfinite or missing')
                else:
                    applied=False
                    norm_nonfinite_count=1
            # Use the same trial clock as wall_time_s, before hashing or saving the checkpoint.
            alert_time_s = None if applied else time.perf_counter() - start
            after=_fingerprint(actor.state_dict().items())
            if applied and after==previous or not applied and after!=previous:
                raise RuntimeError('optimizer application disagrees with full state fingerprint')
            writer.emit('optimizer_step',{'iteration':iteration,'rollout_id':rollout_id,'rank':0,
                'applied':applied,'from_policy_version':previous,'to_policy_version':after,
                'optimizer_step':updates,'nonfinite_count':health['nonfinite_count']+norm_nonfinite_count,
                'measurements':{**{k:v for k,v in health.items() if k!='nonfinite_count'},
                                'norm_nonfinite_count':norm_nonfinite_count}})
            torch.cuda.synchronize()
            progress.append({'iteration':iteration,'loss':sum(losses),'mean_reward':mean_reward,
                'samples':[{'prompt':s['prompt'],'target':s['target'],'response':s['response'],
                            'reward':s['reward'],'response_mask_count':int(s['response_ids'].numel())} for s in samples],
                'generated_tokens':generated_tokens,'gradient_health':health,'preclip_grad_norm':clip_norm,
                'norm_nonfinite_count':norm_nonfinite_count,
                'gradient_alert_since_trial_start_s':alert_time_s,
                'fault_injected':fault_here,
                'fault_type':'gradient_inf' if fault_here else None,'applied':applied,
                'optimizer_step':updates,'from_state_sha256':previous,'to_state_sha256':after,
                'elapsed_s':time.perf_counter()-tic})
            _save(output/'progress.json',{'steps':progress})
            if not applied:
                writer.finish('failed','nonfinite or missing gradient; optimizer update withheld')
                break
            if _fingerprint(actor.state_dict().items())!=after:
                raise RuntimeError('local rollout readback differs from updated actor')
            writer.emit('weight_sync',{'iteration':iteration,'policy_version':after,
                'acknowledged_rollout_workers':['local-rollout']})
            previous=after
    checkpoint=output/'checkpoint'
    checkpoint.mkdir()
    actor.save_pretrained(checkpoint,safe_serialization=True)
    tokenizer.save_pretrained(checkpoint)
    if not (checkpoint/'config.json').is_file() or not list(checkpoint.glob('*.safetensors')):
        raise RuntimeError('checkpoint config or safetensors missing')
    final_state=after
    optimizer_dtype_inventory=_optimizer_inventory(optimizer)
    torch.cuda.synchronize()
    peak_allocated=torch.cuda.max_memory_allocated()
    peak_reserved=torch.cuda.max_memory_reserved()
    optimizer.zero_grad(set_to_none=True)
    del optimizer, actor, samples
    gc.collect()
    torch.cuda.empty_cache()
    reloaded=AutoModelForCausalLM.from_pretrained(str(checkpoint),trust_remote_code=False,
        local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='eager')
    if reloaded.config.num_hidden_layers != len(chosen) or _fingerprint(reloaded.state_dict().items()) != final_state:
        raise RuntimeError('saved checkpoint reload differs from final actor state or layer count')
    del reloaded
    gc.collect()
    if model_source_inventory(source) != source_inventory:
        raise RuntimeError('model source assets changed during trial')
    evidence,receipt=import_event_trace(manifest,output/'events.jsonl')
    report=assess(manifest,evidence)
    for name,data in [('plan.json',make_plan(manifest)),('evidence.json',evidence),
                      ('report.json',report),('events-receipt.json',receipt)]:
        _save(output/name,data)
    (output/'report.md').write_text(render_markdown(report),encoding='utf-8')
    verification=verify_events(output,output/'events.jsonl')
    verdicts={x['id']:x['verdict'] for x in report['cases']}
    expected='anomaly' if fault_step is not None else 'uncovered'
    if report['overall']!=expected or verdicts['full-optimizer-unobserved']!='uncovered' or updates!=(fault_step-1 if fault_step else steps):
        raise RuntimeError(f'unexpected trial verdict or updates: {report["overall"]}, {verdicts}, {updates}')
    summary={'status':'verified','origin':'imported','fault_injected':fault_step is not None,
        'overall':report['overall'],'case_verdicts':verdicts,'optimizer_updates':updates,
        'requested_steps':steps,'initial_state_sha256':initial,'final_state_sha256':final_state,
        'parameter_count':parameter_count,'layer_map':chosen,'checkpoint':str(checkpoint),
        'checkpoint_reload_verified':True,'optimizer_state_dtype_inventory':optimizer_dtype_inventory,
        'wall_time_s':time.perf_counter()-start,'cuda_max_memory_allocated':peak_allocated,
        'cuda_max_memory_reserved':peak_reserved,'bundle_verification':verification,
        'scope':'local pretrained HF RL pilot; no verl full training or distributed copy proof'}
    _save(output/'summary.json',summary)
    return summary
