"""DAgger collection: roll out a trained policy, label visited states with the
privileged scripted expert re-planning from the current cube pose.

Labels are 20-step expert action chunks queried at every replan point, so the
training set gains exactly the off-manifold states (early jaw close, pushed
cube, tracking lag) that pure behavior cloning never sees.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import imageio.v2 as imageio
import numpy as np
import torch
from safetensors.torch import load_file

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent));sys.path.insert(0,str(ROOT))
from so100_env import SO100Env
from expert_probe import expert_actions
from train_sim import configure_policy, DATA
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,default=ROOT/'runs/adaptation_v2')
    parser.add_argument('--seeds',type=int,nargs='+',default=list(range(200,240)))
    parser.add_argument('--out',type=Path,default=ROOT/'data_dagger')
    args=parser.parse_args()
    protocol=json.loads((DATA/'protocol.json').read_text())
    horizon=protocol['horizon'];execute=protocol['execute_steps'];max_steps=protocol['max_episode_steps']
    if args.out.exists():raise ValueError(f'refusing to overwrite {args.out}')
    train_seeds={d['seed'] for d in protocol['demonstrations']}|set(protocol['evaluation_seeds'])
    if train_seeds&set(args.seeds):raise ValueError('DAgger seeds overlap demos or evaluation seeds')
    args.out.mkdir(parents=True)
    torch.set_num_threads(4)
    model=configure_policy(protocol)
    parameters={n:p for n,p in model.named_parameters() if p.requires_grad}
    weights=load_file(str(args.run/'best_trainable.safetensors'))
    if set(weights)!=set(parameters):raise ValueError('checkpoint keys differ')
    with torch.no_grad():
        for n,p in parameters.items():p.copy_(weights[n].to(p.device))
    model.eval()
    processor,postprocessor=make_smolvla_pre_post_processors(model.config,protocol['stats'])
    accepted=[];records=[]
    env=SO100Env(render=True)
    try:
        for seed in args.seeds:
            obs=env.reset(seed)
            torch.manual_seed(90000+seed);torch.cuda.manual_seed_all(90000+seed)
            states=[];labels=[];images=[];policy_actions=[];cache=[];info={};skipped=0
            writer=imageio.get_writer(str(args.out/f'rollout_{seed}.mp4'),fps=30) if seed==args.seeds[0] else None
            started=time.perf_counter()
            try:
                for step in range(max_steps):
                    if not cache:
                        env.initial_cube=env.data.xpos[env.cube].copy()
                        try:
                            import itertools
                            plan=[a for _,a in itertools.islice(expert_actions(env),horizon)]
                        except ValueError:
                            plan=None;skipped+=1  # expert IK unreachable from this state; skip label, keep rolling
                        if plan is not None:
                            states.append(obs['observation.state'].copy())
                            labels.append(np.asarray(plan,dtype=np.float32))
                            images.append(np.stack([obs['observation.images.top'],obs['observation.images.wrist']]))
                        raw={'observation.state':torch.from_numpy(obs['observation.state']),'task':obs['task']}
                        for i,key in enumerate(['camera1','camera2']):
                            raw[f'observation.images.{key}']=torch.from_numpy(obs[f'observation.images.{"top" if i==0 else "wrist"}'].copy()).permute(2,0,1).float()/255
                        batch=processor(raw)
                        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                            prediction=model.predict_action_chunk(batch)
                        commands=postprocessor(prediction.float()).cpu().numpy()[0,:execute]
                        if not np.isfinite(commands).all():raise ValueError('nonfinite policy action')
                        cache.extend(commands)
                    action=cache.pop(0);policy_actions.append(action.copy())
                    obs,info=env.step(action)
                    if writer:writer.append_data(np.concatenate([obs['observation.images.top'],obs['observation.images.wrist']],axis=1))
                    if info['success']:break
            finally:
                if writer:writer.close()
            record={'seed':seed,'success':bool(info['success']),'steps':len(policy_actions),
                    'final_info':info,'labels':len(labels),'skipped_labels':skipped,'seconds':time.perf_counter()-started}
            records.append(record)
            np.savez(args.out/f'episode_{seed}.npz',states=np.asarray(states,dtype=np.float32),
                     actions=np.asarray(labels,dtype=np.float32),images=np.asarray(images,dtype=np.uint8),
                     policy_actions=np.asarray(policy_actions,dtype=np.float32))
            accepted.append({'seed':seed,'frames':len(labels),'rollout_success':bool(info['success'])})
            print(seed,'success',info['success'],'labels',len(labels),flush=True)
    finally:
        env.close()
    (args.out/'manifest.json').write_text(json.dumps({'source_run':str(args.run),
        'checkpoint_sha256':None,'accepted':accepted,'records':records,
        'labeler':'privileged IK expert re-planning from current cube pose at each replan point',
        'note':'training data only; statistics stay frozen at data/protocol.json stats'},indent=2))
    print('rollout success rate',np.mean([r['success'] for r in records]).round(3),'episodes',len(records))


if __name__=='__main__':main()
