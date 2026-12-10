"""Collect actual expert-controlled MuJoCo observations/actions, separated seeds."""
import hashlib
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from so100_env import SO100Env, JOINTS, build_model
from expert_probe import expert_actions

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
HORIZON=20


def main() -> None:
    DATA.mkdir(exist_ok=False)
    env=SO100Env(True)
    records=[];accepted=[]
    try:
        for seed in range(100,160):
            obs=env.reset(seed)
            states=[];actions=[];images=[];stages=[];info={}
            video=imageio.get_writer(str(DATA/'expert_example.mp4'),fps=30) if not accepted else None
            try:
                for stage,action in expert_actions(env):
                    states.append(obs['observation.state']);actions.append(action.copy())
                    images.append(np.stack([obs['observation.images.top'],obs['observation.images.wrist']]))
                    stages.append(stage)
                    obs,info=env.step(action)
                    if video:video.append_data(np.concatenate([obs['observation.images.top'],obs['observation.images.wrist']],axis=1))
            finally:
                if video:video.close()
            record={'seed':seed,'success':info['success'],'final_info':info,'steps':len(actions)}
            records.append(record)
            if info['success']:
                split='train' if len(accepted)<40 else 'validation'
                np.savez(DATA/f'episode_{seed}.npz',states=np.asarray(states,dtype=np.float32),
                         actions=np.asarray(actions,dtype=np.float32),images=np.asarray(images,dtype=np.uint8),stages=np.asarray(stages))
                accepted.append({'seed':seed,'split':split,'frames':len(actions)})
            print(seed,info['success'],'accepted',len(accepted),flush=True)
            if len(accepted)==50:break
        if len(accepted)!=50:raise ValueError('not enough successful demonstrations')
        train=[r for r in accepted if r['split']=='train']
        stats={}
        for key,name in [('observation.state','states'),('action','actions')]:
            array=np.concatenate([np.load(DATA/f'episode_{r["seed"]}.npz')[name] for r in train]).astype(np.float64)
            stats[key]={'mean':array.mean(0).tolist(),'std':array.std(0).clip(1e-3).tolist(),
                        'min':array.min(0).tolist(),'max':array.max(0).tolist(),'count':[len(array)]}
        # Freeze before any model is evaluated. Final evaluation seeds remain unused in collection.
        protocol={'name':'SO100 cube-to-tray physical simulation v1','joint_order':JOINTS,'action_units':'absolute joint target radians',
                  'model_source':json.loads((ROOT/'vendor/so100/source.json').read_text()),
                  'scene_xml_sha256':hashlib.sha256(build_model().encode()).hexdigest(),
                  'fps':30,'physics_timestep':.002,'camera_resolution':[256,256],
                  'cameras':['top','wrist'],'policy_keys':['camera1','camera2'],
                  'policy_resize':[256,256],'horizon':HORIZON,'execute_steps':5,'max_episode_steps':400,
                  'task':'Pick up the red cube and place it in the blue tray.',
                  'initial_distribution':{'cube_x':[-.025,.025],'cube_y':[-.245,-.215],'cube_z':.02,'tray':[.10,-.22,0]},
                  'demonstrations':accepted,'attempts':records,'stats':stats,
                  'evaluation_seeds':list(range(1000,1020)),'policy_noise_seed_offset':90000,
                  'success':'cube lifted above .065m, center within .025m of tray xy, z in (.018,.045), speed<.035m/s, jaw>.35rad and tcp distance>.035m for15 frames',
                  'training_steps':1000,'batch_size':4,'lr':5e-5,'warmup_steps':50,'validation_every':200,
                  'scope':'new simulated task; no real-robot transfer claim; one language instruction; deterministic privileged expert only in demos/reference',
                  'selection':'best fixed-noise validation flow loss among 200-step checkpoints; final evaluation never used for model selection'}
        (DATA/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    finally:env.close()


if __name__=='__main__':main()
