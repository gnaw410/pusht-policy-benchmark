"""Frozen new-seed physical evaluation: expert, hold, base, matched SmolVLA.

Policies receive rendered RGB and arm joints only. Privileged cube state is
used exclusively by the scripted expert and environment metric calculation.
"""
import json
import math
from pathlib import Path
import sys
import time
import argparse

import imageio.v2 as imageio
import numpy as np
import torch
from safetensors.torch import load_file

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from so100_env import SO100Env, build_model
from expert_probe import expert_actions
from train_sim import configure_policy, RUN, DATA
from finetune import sha256
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

OUT=ROOT/'results/closed_loop_v1'


def wilson(successes: int,n: int) -> list[float]:
    z=1.959963984540054;p=successes/n;den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    width=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [mid-width,mid+width]


def evaluate(method: str,protocol: dict,policy=None,processor=None,postprocessor=None) -> list[dict]:
    target=OUT/method;target.mkdir(exist_ok=False)
    env=SO100Env(render=policy is not None or method=='expert')
    records=[]
    try:
        for seed in protocol['evaluation_seeds']:
            obs=env.reset(seed);initial=env.initial_cube.copy()
            noise_seed=protocol['policy_noise_seed_offset']+seed
            torch.manual_seed(noise_seed);torch.cuda.manual_seed_all(noise_seed)
            if policy is not None:policy.reset()
            cache=[];trajectory=[];latencies=[];clipped=np.zeros(6,dtype=int);peak_height=float(initial[2]);success=False
            cube_contacts=0;unsafe_contacts=0
            writer=imageio.get_writer(str(target/f'seed_{seed}.mp4'),fps=30) if seed==protocol['evaluation_seeds'][0] and env.renderer else None
            expert=iter(expert_actions(env)) if method=='expert' else None
            hold=env.data.qpos[:6].copy();started=time.perf_counter();info={}
            try:
                for step in range(protocol['max_episode_steps']):
                    stage=None
                    if policy is not None:
                        if not cache:
                            raw={'observation.state':torch.from_numpy(obs['observation.state']), 'task':obs['task']}
                            for camera,key in [('top','camera1'),('wrist','camera2')]:
                                raw[f'observation.images.{key}']=torch.from_numpy(obs[f'observation.images.{camera}'].copy()).permute(2,0,1).float()/255
                            batch=processor(raw)
                            torch.cuda.synchronize();tic=time.perf_counter()
                            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                                prediction=policy.predict_action_chunk(batch)
                            torch.cuda.synchronize();latencies.append((time.perf_counter()-tic)*1000)
                            commands=postprocessor(prediction.float()).cpu().numpy()[0,:protocol['execute_steps']]
                            if not np.isfinite(commands).all():raise ValueError('Nonfinite policy action')
                            cache.extend(commands)
                        action=cache.pop(0)
                    elif expert is not None:
                        try:stage,action=next(expert)
                        except StopIteration:action=env.data.ctrl.copy();stage='wait'
                    else:action=hold
                    if policy is not None:clipped+=((action<env.limits[:,0])|(action>env.limits[:,1])).astype(int)
                    obs,info=env.step(action,observe=env.renderer is not None)
                    peak_height=max(peak_height,info['cube_pos'][2])
                    success=success or info[protocol.get('success_key','success')]
                    for contact in env.data.contact:
                        names=[env.model.geom(int(g)).name for g in [contact.geom1,contact.geom2]]
                        if 'cube_geom' in names and any(name not in ['cube_geom','table','tray_bottom',''] for name in names):cube_contacts+=1
                        # Contact with table by an arm geom (not cube or tray) is a diagnostic only.
                        if 'table' in names and 'cube_geom' not in names and any(g>0 for g in [contact.geom1,contact.geom2]):
                            other=int(contact.geom2 if names[0]=='table' else contact.geom1)
                            body_name=env.model.body(int(env.model.geom_bodyid[other])).name
                            if body_name not in ['world','tray','Base']:unsafe_contacts+=1
                    trajectory.append({'step':step,'stage':stage,'action':np.asarray(action).tolist(),'joints':env.data.qpos[:6].tolist(),**info})
                    if writer:writer.append_data(np.concatenate([obs['observation.images.top'],obs['observation.images.wrist']],axis=1))
                    if success:break
                record={'method':method,'seed':seed,'noise_seed':noise_seed,'success':bool(success),'steps':len(trajectory),
                        'initial_cube':initial.tolist(),'final_info':info,'peak_cube_height':peak_height,
                        'distance_xy_to_tray':float(np.linalg.norm(env.data.xpos[env.cube,:2]-env.data.xpos[env.tray,:2])),
                        'clipped_executed_targets_per_joint':clipped.tolist(),'cube_contact_observations':cube_contacts,'arm_table_contact_observations':unsafe_contacts,
                        'model_chunk_latency_ms':latencies,'wall_seconds':time.perf_counter()-started}
                records.append(record)
                (target/f'seed_{seed}_trajectory.json').write_text(json.dumps(trajectory),encoding='utf-8')
                with (target/'episodes.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(record)+'\n')
                print(method,seed,'success',success,'lifted',info['lifted'],'inside',info['inside_tray'],flush=True)
            finally:
                if writer:writer.close()
    finally:env.close()
    return records


def main() -> None:
    global OUT
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT/'results/closed_loop_v1');parser.add_argument('--seeds',type=int,nargs='+',default=list(range(1000,1020)));parser.add_argument('--v2-run',type=Path,default=ROOT/'runs/adaptation_v1');parser.add_argument('--v3-run',type=Path,default=ROOT/'runs/adaptation_v2')
    parser.add_argument('--protocol',type=Path,default=DATA/'protocol.json')
    parser.add_argument('--v2-ckpt',default='best_trainable.safetensors');parser.add_argument('--v3-ckpt',default='best_trainable.safetensors')
    args=parser.parse_args();OUT=args.output
    OUT.mkdir(parents=True,exist_ok=False)
    protocol=json.loads(args.protocol.read_text())
    protocol['evaluation_seeds']=args.seeds
    if len(set(args.seeds))!=len(args.seeds):raise ValueError('duplicate seeds')
    for run,ckpt in [(args.v2_run,args.v2_ckpt),(args.v3_run,args.v3_ckpt)]:
        if not (run/'metrics.json').exists() or not (run/ckpt).exists():raise ValueError(f'Training not finished: {run}')
    train_seeds={r['seed'] for r in protocol['demonstrations']}
    if train_seeds&set(protocol['evaluation_seeds']):raise ValueError('Evaluation seeds overlap demonstrations')
    import hashlib
    if hashlib.sha256(build_model().encode()).hexdigest()!=protocol['scene_xml_sha256']:raise ValueError('Scene changed since collection')
    evaluation_protocol={**protocol,'v2_checkpoint_sha256':sha256(args.v2_run/args.v2_ckpt),
                         'v3_checkpoint_sha256':sha256(args.v3_run/args.v3_ckpt),
                         'methods':['expert','hold','base','adapted_v2','adapted_v3'],
                         'selection_locked':{str(r):json.loads((r/'metrics.json').read_text()) for r in [args.v2_run,args.v3_run]},
                         'evaluation_definition':'actual MuJoCo dynamics and newly rendered observations after every control step'}
    (OUT/'protocol.json').write_text(json.dumps(evaluation_protocol,indent=2))
    torch.set_num_threads(4)
    results={}
    results['expert']=evaluate('expert',protocol)
    results['hold']=evaluate('hold',protocol)
    model=configure_policy(protocol)
    processor,postprocessor=make_smolvla_pre_post_processors(model.config,protocol['stats'])
    results['base']=evaluate('base',protocol,model,processor,postprocessor)
    parameters={n:p for n,p in model.named_parameters() if p.requires_grad}
    for label,run,ckpt in [('adapted_v2',args.v2_run,args.v2_ckpt),('adapted_v3',args.v3_run,args.v3_ckpt)]:
        weights=load_file(str(run/ckpt))
        if set(weights)!=set(parameters):raise ValueError('Checkpoint keys differ')
        with torch.no_grad():
            for n,p in parameters.items():p.copy_(weights[n].to(p.device))
        del weights
        results[label]=evaluate(label,protocol,model,processor,postprocessor)
    reference=results['expert']
    for method,rows in results.items():
        if len(rows)!=len(reference):raise ValueError('Missing episodes')
        for a,b in zip(reference,rows,strict=True):
            if a['seed']!=b['seed'] or not np.allclose(a['initial_cube'],b['initial_cube'],atol=1e-12):raise ValueError('Initial conditions differ')
    summary={}
    for method,rows in results.items():
        n=len(rows);s=sum(r['success'] for r in rows)
        summary[method]={'successes':s,'episodes':n,'success_rate':s/n,'wilson_95ci':wilson(s,n),
                         'lifted_episodes':sum(r['final_info']['lifted'] for r in rows),
                         'inside_at_end':sum(r['final_info']['inside_tray'] for r in rows),
                         'mean_final_distance_xy':float(np.mean([r['distance_xy_to_tray'] for r in rows])),
                         'arm_table_contact_episodes':sum(r['arm_table_contact_observations']>0 for r in rows),
                         'clipped_executed_targets_per_joint':np.sum([r['clipped_executed_targets_per_joint'] for r in rows],axis=0).tolist()}
    comparisons={}
    base=np.array([r['success'] for r in results['base']],dtype=int)
    for label in ['adapted_v2','adapted_v3']:
        adapted=np.array([r['success'] for r in results[label]],dtype=int)
        gained=int(((base==0)&(adapted==1)).sum());lost=int(((base==1)&(adapted==0)).sum());discordant=gained+lost
        mcnemar=min(1.,2*sum(math.comb(discordant,k) for k in range(min(gained,lost)+1))/2**discordant) if discordant else 1.
        rng=np.random.default_rng(42);delta=adapted-base
        ci=np.percentile(delta[rng.integers(0,len(delta),size=(20000,len(delta)))].mean(1),[2.5,97.5]).tolist()
        comparisons[f'base_to_{label}']={'failure_to_success':gained,'success_to_failure':lost,
             'success_rate_difference':float(delta.mean()),'episode_bootstrap_95ci':ci,'mcnemar_exact_two_sided_p':mcnemar}
    report={'summary':summary,'paired_comparisons':comparisons,
            'limitations':['20 initial seeds, one policy sampling seed per initial condition','one task and narrow initial-position distribution',
                           'simulation only; no real-world transfer or language disambiguation evidence',
                           'oracle expert observes privileged state; learned policies see images and arm state only'],
            'all_initial_conditions_matched':True}
    (OUT/'metrics.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
