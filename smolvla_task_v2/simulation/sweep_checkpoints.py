"""Closed-loop success sweep over training snapshots on development seeds.

Development seeds are disjoint from demonstration seeds and from any final
evaluation seeds, so this curve may inform which checkpoint to carry forward
without touching the frozen final protocol.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors.torch import load_file

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent));sys.path.insert(0,str(ROOT))
import evaluate_closed_loop as ECL
from train_sim import configure_policy, DATA
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',type=int,nargs='+',default=list(range(1500,1510)))
    parser.add_argument('--checkpoints',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'results/snapshot_sweep')
    args=parser.parse_args()
    proto_file=json.loads((DATA/'protocol.json').read_text())
    protocol={**proto_file,'evaluation_seeds':args.seeds}
    used={d['seed'] for d in proto_file['demonstrations']}|set(proto_file['evaluation_seeds'])
    if used&set(args.seeds):raise ValueError('development seeds overlap demos or final evaluation seeds')
    args.output.mkdir(parents=True,exist_ok=False)
    ECL.OUT=args.output
    torch.set_num_threads(4)
    model=configure_policy(protocol)
    processor,postprocessor=make_smolvla_pre_post_processors(model.config,protocol['stats'])
    parameters={n:p for n,p in model.named_parameters() if p.requires_grad}
    table={}
    for ckpt in args.checkpoints:
        weights=load_file(str(ckpt))
        if set(weights)!=set(parameters):raise ValueError(f'keys differ: {ckpt}')
        with torch.no_grad():
            for n,p in parameters.items():p.copy_(weights[n].to(p.device))
        rows=ECL.evaluate(f'{ckpt.parent.name}__{ckpt.stem}',protocol,model,processor,postprocessor)
        successes=sum(r['success'] for r in rows)
        table[f'{ckpt.parent.name}/{ckpt.name}']={'successes':successes,'episodes':len(rows),'success_rate':successes/len(rows),
                          'lifted':sum(r['final_info']['lifted'] for r in rows)}
        print(ckpt.parent.name,ckpt.name,'success',successes,'/',len(rows),flush=True)
    (args.output/'sweep_metrics.json').write_text(json.dumps({'seeds':args.seeds,'table':table},indent=2))
    print(json.dumps(table,indent=2))


if __name__=='__main__':main()
