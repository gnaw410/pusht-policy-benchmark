"""Diagnose a trained checkpoint: generated-action quality vs flow loss.

Part 1: on validation anchors, generate 20-step chunks and compare with expert
targets in raw radians, against a hold-state trivial baseline.
Part 2: on a fresh closed-loop initial state, compare the first generated chunk
with the scripted expert's first chunk.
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
from so100_env import SO100Env
from expert_probe import expert_actions
from train_sim import configure_policy, DATA, CACHE
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors


def raw_from_arrays(state,images_chw,task):
    raw={'observation.state':torch.from_numpy(np.asarray(state,dtype=np.float32)),'task':task}
    for i,key in enumerate(['camera1','camera2']):
        arr=np.asarray(images_chw[i],dtype=np.uint8).copy()
        if arr.ndim==3 and arr.shape[-1]==3:arr=arr.transpose(2,0,1)
        raw[f'observation.images.{key}']=torch.from_numpy(arr).float()/255
    return raw


def generate(model,processor,postprocessor,raw,noise_seed,horizon):
    torch.manual_seed(noise_seed);torch.cuda.manual_seed_all(noise_seed)
    batch=processor(raw)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        prediction=model.predict_action_chunk(batch)
    commands=postprocessor(prediction.float()).cpu().numpy()[0,:horizon]
    if not np.isfinite(commands).all():raise ValueError('nonfinite actions')
    return commands


def rmse(pred,target):
    return np.sqrt(np.mean((np.asarray(pred)-np.asarray(target))**2,axis=0))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,default=ROOT/'runs/adaptation_v2')
    parser.add_argument('--seed',type=int,default=2000)
    parser.add_argument('--max-anchors',type=int,default=80)
    args=parser.parse_args()
    protocol=json.loads((DATA/'protocol.json').read_text())
    horizon=protocol['horizon'];task=protocol['task']
    torch.set_num_threads(4)
    model=configure_policy(protocol)
    parameters={n:p for n,p in model.named_parameters() if p.requires_grad}
    weights=load_file(str(args.run/'best_trainable.safetensors'))
    if set(weights)!=set(parameters):raise ValueError('checkpoint keys differ')
    with torch.no_grad():
        for n,p in parameters.items():p.copy_(weights[n].to(p.device))
    model.eval()
    processor,postprocessor=make_smolvla_pre_post_processors(model.config,protocol['stats'])

    arrays=np.load(CACHE/'arrays.npz')
    images=np.load(CACHE/'images.npy',mmap_mode='r')
    val_idx=np.flatnonzero(arrays['splits']=='validation')[:args.max_anchors]
    rows=[]
    for k,j in enumerate(val_idx):
        raw=raw_from_arrays(arrays['states'][j],images[j],task)
        pred=generate(model,processor,postprocessor,raw,70000+k,horizon)
        target=arrays['targets'][j]
        hold=np.repeat(arrays['states'][j][None],horizon,axis=0)
        rows.append({'model':rmse(pred,target),'hold':rmse(hold,target),
                     'model_first5':rmse(pred[:5],target[:5]),'pred':pred,'target':target})
    model_rmse=np.mean([r['model'] for r in rows],axis=0)
    hold_rmse=np.mean([r['hold'] for r in rows],axis=0)
    model5_rmse=np.mean([r['model_first5'] for r in rows],axis=0)
    print('validation anchors:',len(rows))
    print('dim           model    hold   model(1st5)')
    for i,name in enumerate(protocol['joint_order']):
        print(f'{name:<12}{model_rmse[i]:8.4f}{hold_rmse[i]:8.4f}{model5_rmse[i]:8.4f}')

    env=SO100Env(render=True)
    try:
        obs=env.reset(args.seed)
        images_now=[obs['observation.images.top'],obs['observation.images.wrist']]
        raw=raw_from_arrays(obs['observation.state'],images_now,task)
        first_chunk=generate(model,processor,postprocessor,raw,90000+args.seed,horizon)
        tcp0=env.data.site_xpos[env.tcp].copy();cube0=env.initial_cube.copy()
    finally:
        env.close()
    probe=SO100Env(render=False)
    try:
        probe.reset(args.seed)
        import itertools
        expert=[a for _,a in itertools.islice(expert_actions(probe),horizon)]
    finally:
        probe.close()
    expert=np.asarray(expert)
    print('\nfirst chunk at seed',args.seed,' tcp0',tcp0.round(3).tolist(),'cube0',cube0.round(3).tolist())
    print('dim           expert[0]  expert[19]  policy[0]  policy[19]')
    for i,name in enumerate(protocol['joint_order']):
        print(f'{name:<12}{expert[0,i]:10.3f}{expert[horizon-1,i]:12.3f}{first_chunk[0,i]:11.3f}{first_chunk[horizon-1,i]:11.3f}')
    out={'run':str(args.run),'seed':args.seed,
         'val_anchor_rmse':{'model':model_rmse.tolist(),'hold':hold_rmse.tolist(),'model_first5':model5_rmse.tolist(),
                            'joint_order':protocol['joint_order'],'anchors':len(rows)},
         'first_chunk':{'expert':expert.tolist(),'policy':first_chunk.tolist(),'tcp0':tcp0.tolist(),'cube0':cube0.tolist()}}
    (args.run/f'diagnosis_seed{args.seed}.json').write_text(json.dumps(out,indent=2))
    print('\nsaved',args.run/f'diagnosis_seed{args.seed}.json')


if __name__=='__main__':main()
