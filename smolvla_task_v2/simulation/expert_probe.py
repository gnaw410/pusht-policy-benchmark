"""Develop/test physical expert on development seeds only."""
import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image
from so100_env import SO100Env

ROOT=Path(__file__).resolve().parent


def expert_actions(env: SO100Env):
    cube=env.initial_cube.copy();goal=env.data.xpos[env.tray].copy()
    seed_guess=np.array([0.,-1.6,1.8,1.4,0.,.8])
    # Position IK remains a privileged scripted expert; policy observations exclude cube state.
    p=env.data.xpos[env.cube];tcp=env.data.site_xpos[env.tcp]
    jawq=float(env.data.qpos[5])
    held=np.linalg.norm(p-tcp)<0.035 and jawq<0.5
    inside=abs(p[0]-goal[0])<.025 and abs(p[1]-goal[1])<.025
    rested=inside and p[2]<.045 and np.linalg.norm(env.data.qvel[6:9])<.06
    if held and rested:
        # Release trigger must be grounded in observable physical state, not a script counter.
        stages=[('release',goal+[0,0,.038],.9,35),('retreat',goal+[0,0,.080],.9,35)]
    elif held:
        # Cube already held: re-planning a pick would teach squeeze/drop. Go straight to place.
        stages=[('carry',goal+[0,0,.078],-.13,55),('lower',goal+[0,0,.038],-.13,35),
                ('release',goal+[0,0,.038],.9,35),('retreat',goal+[0,0,.080],.9,35)]
    elif rested and jawq>0.5:
        stages=[('retreat',goal+[0,0,.080],.9,35)]
    elif np.linalg.norm(p-tcp)<0.035 and jawq>=0.5:
        # Hovering at the cube with open jaw: closing is next, not a new approach.
        stages=[('close',cube+[0,0,.003],-.13,30),('lift',cube+[0,0,.055],-.13,45),
                ('carry',goal+[0,0,.078],-.13,55),('lower',goal+[0,0,.038],-.13,35),
                ('release',goal+[0,0,.038],.9,35),('retreat',goal+[0,0,.080],.9,35)]
    else:
        stages=[('approach',cube+[0,0,.050],.8,35),('descend',cube+[0,0,.003],.8,35),
                ('close',cube+[0,0,.003],-.13,30),('lift',cube+[0,0,.055],-.13,45),
                ('carry',goal+[0,0,.078],-.13,55),('lower',goal+[0,0,.038],-.13,35),
                ('release',goal+[0,0,.038],.9,35),('retreat',goal+[0,0,.080],.9,35)]
    last=env.data.qpos[:6].copy()
    for stage,pos,jaw,steps in stages:
        target=env.ik(pos,seed_guess);target[5]=jaw;seed_guess=target.copy()
        for t in range(steps):
            u=(t+1)/steps;u=u*u*(3-2*u)
            yield stage,(1-u)*last+u*target
        last=target
    for _ in range(30):yield 'settle',last


def main() -> None:
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,default=0);parser.add_argument('--video',action='store_true')
    args=parser.parse_args()
    env=SO100Env(render=args.video);env.reset(args.seed)
    writer=imageio.get_writer(str(ROOT/f'expert_dev{args.seed}.mp4'),fps=30) if args.video else None
    last_stage=None;trace=[]
    try:
        for stage,action in expert_actions(env):
            obs,info=env.step(action,observe=args.video)
            trace.append({'stage':stage,'q':env.data.qpos[:6].tolist(),'action':action.tolist(),**info})
            if writer:writer.append_data(np.concatenate([obs['observation.images.top'],obs['observation.images.wrist']],axis=1))
            if last_stage!=stage:
                print(stage,'cube',info['cube_pos'],'tcp',env.data.site_xpos[env.tcp],'qjaw',env.data.qpos[5],flush=True)
                last_stage=stage
        print('FINAL',info,flush=True)
        (ROOT/f'expert_dev{args.seed}.json').write_text(json.dumps(trace),encoding='utf-8')
        if writer:
            for name in ['top','wrist']:Image.fromarray(obs[f'observation.images.{name}']).save(ROOT/f'{name}_final.png')
    finally:
        if writer:writer.close()
        env.close()


if __name__=='__main__':main()
