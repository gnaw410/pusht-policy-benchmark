"""Boundary-state audit: expert rolls to held+inside+rested, then policy takes over.

Compares the expert release label with the model chunk at the exact boundary,
and checks whether closed-loop continuation from that state releases and succeeds.
Development seeds only; not a final evaluation.
"""
import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors.torch import load_file

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from so100_env import SO100Env
from expert_probe import expert_actions
from train_sim import configure_policy, DATA
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors


def boundary_rollout(env,seed):
    obs=env.reset(seed)
    gen=expert_actions(env)
    for step in range(400):
        p=env.data.xpos[env.cube];tcp=env.data.site_xpos[env.tcp]
        jawq=float(env.data.qpos[5]);goal=env.data.xpos[env.tray]
        held=np.linalg.norm(p-tcp)<0.035 and jawq<0.5
        inside=abs(p[0]-goal[0])<.025 and abs(p[1]-goal[1])<.025
        rested=inside and p[2]<.045 and np.linalg.norm(env.data.qvel[6:9])<.06
        if held and rested:return obs,step
        try:_,action=next(gen)
        except StopIteration:break
        obs,info=env.step(action)
    return None,None


def chunk_at(env,obs,model,processor,postprocessor,seed):
    raw={'observation.state':torch.from_numpy(obs['observation.state']),'task':obs['task']}
    for camera,key in [('top','camera1'),('wrist','camera2')]:
        raw[f'observation.images.{key}']=torch.from_numpy(obs[f'observation.images.{camera}'].copy()).permute(2,0,1).float()/255
    batch=processor(raw)
    torch.manual_seed(90000+seed);torch.cuda.manual_seed_all(90000+seed)
    model.reset()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        prediction=model.predict_action_chunk(batch)
    return postprocessor(prediction.float()).cpu().numpy()[0]


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--runs',type=Path,nargs='+',default=[ROOT/'runs/adaptation_v7',ROOT/'runs/adaptation_v3'])
    parser.add_argument('--seeds',type=int,nargs='+',default=[1500,1502,1505])
    parser.add_argument('--continue-steps',type=int,default=150)
    parser.add_argument('--output',type=Path,default=ROOT/'results/boundary_audit_v7')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    protocol=json.loads((DATA/'protocol.json').read_text())
    torch.set_num_threads(4)
    model=configure_policy(protocol)
    processor,postprocessor=make_smolvla_pre_post_processors(model.config,protocol['stats'])
    parameters={n:p for n,p in model.named_parameters() if p.requires_grad}
    report={}
    for run in args.runs:
        weights=load_file(str(run/'best_trainable.safetensors'))
        if set(weights)!=set(parameters):raise ValueError('Checkpoint keys differ')
        with torch.no_grad():
            for n,p in parameters.items():p.copy_(weights[n].to(p.device))
        del weights
        rows=[]
        for seed in args.seeds:
            env=SO100Env(True)
            try:
                obs,at=boundary_rollout(env,seed)
                if obs is None:
                    print(run.name,seed,'expert never reached boundary; skipped',flush=True)
                    continue
                env.initial_cube=env.data.xpos[env.cube].copy()
                label=np.asarray([a for _,a in itertools.islice(expert_actions(env),20)])
                chunk=chunk_at(env,obs,model,processor,postprocessor,seed)
                cache=list(chunk[:protocol['execute_steps']]);info={};traj=[]
                for step in range(args.continue_steps):
                    if not cache:
                        c=chunk_at(env,obs,model,processor,postprocessor,seed)
                        cache=list(c[:protocol['execute_steps']])
                    action=cache.pop(0)
                    obs,info=env.step(action)
                    traj.append({'step':step,'jaw_cmd':float(action[5]),'jaw_q':float(env.data.qpos[5]),
                                 'cube_z':float(info['cube_pos'][2]),'success':bool(info['success'])})
                    if info['success']:break
                rows.append({'seed':seed,'boundary_at_step':at,
                             'label_jaw':label[:,5].tolist(),'model_jaw':chunk[:,5].tolist(),
                             'label_opens':bool(label[:,5].max()>0.6),'model_opens':bool(chunk[:,5].max()>0.6),
                             'arm_rmse_label_vs_model':float(np.sqrt(((label[:,:5]-chunk[:,:5])**2).mean())),
                             'continued_success':bool(info['success']),'continued_steps':len(traj),
                             'final_jaw_q':float(env.data.qpos[5]),'trajectory':traj})
                print(run.name,seed,'boundary@',at,'label_opens',rows[-1]['label_opens'],
                      'model_opens',rows[-1]['model_opens'],'continue_success',rows[-1]['continued_success'],
                      'final_jaw_q',round(rows[-1]['final_jaw_q'],3),flush=True)
            finally:env.close()
        report[run.name]=rows
        (args.output/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (args.output/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':main()