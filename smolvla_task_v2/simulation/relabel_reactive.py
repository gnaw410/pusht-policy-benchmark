"""Re-label every anchor with the reactive expert to remove cross-source label conflicts.

Script-phased labels disagree at identical observable states (lower tail says
close, release head says open; descend tail says close, pick replan says approach).
Replay executed actions to recover cube state, then label each anchor with the
state-reactive expert chunk so the target is a function of observable state only.
"""
import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from so100_env import SO100Env
from expert_probe import expert_actions

HORIZON=20


def relabel(source: Path,out: Path,executed_key: str,stride: int,live_expert: bool=False) -> None:
    out.mkdir(exist_ok=False)
    manifest=json.loads((source/'manifest.json').read_text()) if (source/'manifest.json').exists() else None
    episodes=manifest['accepted'] if manifest else json.loads((ROOT/'data/protocol.json').read_text())['demonstrations']
    episodes=[e for e in episodes if e.get('split','train')=='train']
    env=SO100Env(False)
    accepted=[];triggers=0;total=0
    try:
        for ep in episodes:
            seed=ep['seed']
            arr=np.load(source/f'episode_{seed}.npz')
            executed=arr[executed_key];images=arr['images'];states=arr['states']
            env.reset(seed)
            new_states=[];new_labels=[];new_images=[]
            if live_expert:
                # Saved demo actions are float32; replaying them drifts through contacts.
                # Regenerate the float64 expert stream, which is unchanged from reset.
                gen=expert_actions(env)
                for t in range(len(states)):
                    if t%stride==0 and t+HORIZON<=len(states):
                        q=env.data.qpos[:6].copy()
                        if not np.allclose(q,states[t],atol=1e-5):raise ValueError(f'expert regeneration drift seed {seed} anchor {t}')
                        p=env.data.xpos[env.cube];tcp=env.data.site_xpos[env.tcp]
                        goal=env.data.xpos[env.tray];jawq=float(env.data.qpos[5])
                        held=np.linalg.norm(p-tcp)<0.035 and jawq<0.5
                        inside=abs(p[0]-goal[0])<.025 and abs(p[1]-goal[1])<.025
                        if held and inside and p[2]<.045 and np.linalg.norm(env.data.qvel[6:9])<.06:triggers+=1
                        env.initial_cube=p.copy()
                        label=np.asarray([a for _,a in itertools.islice(expert_actions(env),HORIZON)])
                        new_states.append(states[t]);new_labels.append(label);new_images.append(images[t])
                        total+=1
                    _,act=next(gen)
                    env.step(act)
            else:
                # DAgger states/images are per recorded replan; skipped-label replans
                # leave no state, so align replan events (every 5 steps) by state match.
                execute=5;k=0
                for t in range(len(executed)):
                    if t%execute==0 and k<len(states):
                        q=env.data.qpos[:6].copy()
                        if np.allclose(q,states[k],atol=1e-4):
                            p=env.data.xpos[env.cube];tcp=env.data.site_xpos[env.tcp]
                            goal=env.data.xpos[env.tray];jawq=float(env.data.qpos[5])
                            held=np.linalg.norm(p-tcp)<0.035 and jawq<0.5
                            inside=abs(p[0]-goal[0])<.025 and abs(p[1]-goal[1])<.025
                            if held and inside and p[2]<.045 and np.linalg.norm(env.data.qvel[6:9])<.06:triggers+=1
                            env.initial_cube=p.copy()
                            label=np.asarray([a for _,a in itertools.islice(expert_actions(env),HORIZON)])
                            new_states.append(states[k]);new_labels.append(label);new_images.append(images[k])
                            total+=1;k+=1
                    env.step(executed[t])
                if k!=len(states):raise ValueError(f'anchor alignment failed seed {seed}: {k}/{len(states)}')
            np.savez(out/f'episode_{seed}.npz',states=np.asarray(new_states,dtype=np.float32),
                     actions=np.asarray(new_labels,dtype=np.float32),images=np.asarray(new_images,dtype=np.uint8))
            accepted.append({'seed':seed,'split':'train','frames':len(new_labels)})
            print(source.name,seed,'anchors',len(new_labels),'triggers so far',triggers,flush=True)
    finally:env.close()
    (out/'manifest.json').write_text(json.dumps({'accepted':accepted,
                                                 'relabel_rule':'every anchor labeled by state-reactive expert from replayed cube state',
                                                 'release_trigger_anchors':triggers,'total_anchors':total},indent=2),encoding='utf-8')


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--stride',type=int,default=2)
    args=parser.parse_args()
    jobs=[(ROOT/'data',ROOT/'data_demos_reactive','actions',args.stride,True),
          (ROOT/'data_dagger',ROOT/'data_dagger1_reactive','policy_actions',1,False),
          (ROOT/'data_dagger5',ROOT/'data_dagger5_reactive','policy_actions',1,False)]
    for source,out,key,stride,live in jobs:
        if (out/'manifest.json').exists():
            print('skip completed',out.name,flush=True);continue
        if out.exists():
            import shutil;shutil.rmtree(out)
        relabel(source,out,key,stride,live_expert=live)


if __name__=='__main__':main()