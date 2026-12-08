#!/usr/bin/env python3
"""Run a bounded pretrained Hugging Face causal-LM RL trial."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from rl_fault_proxy.hf_trial import run_trial


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model_path')
    parser.add_argument('--out',required=True)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--steps',type=int,default=6)
    parser.add_argument('--keep-layers',help='Comma-separated original layer indices, ascending')
    parser.add_argument('--fault-step',type=int)
    parser.add_argument('--seed',type=int,default=17)
    args=parser.parse_args(argv)
    keep=[int(x) for x in args.keep_layers.split(',')] if args.keep_layers is not None else None
    summary=run_trial(args.model_path,args.out,device=args.device,keep_layers=keep,
                      steps=args.steps,seed=args.seed,fault_step=args.fault_step)
    print(json.dumps(summary,sort_keys=True,allow_nan=False))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
