"""Label-vs-model alignment on exact DAgger training anchors (saved images/state).

Release-labeled gripping anchors must produce opening jaw chunks; closed-label
gripping anchors serve as control. No env rollout: inputs are the training cache.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors.torch import load_file

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from train_sim import configure_policy, DATA
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,default=ROOT/'runs/adaptation_v7')
    parser.add_argument('--ckpt',default='best_trainable.safetensors',help='checkpoint file name inside --run')
    parser.add_argument('--dagger',type=Path,default=ROOT/'data_dagger5')
    parser.add_argument('--episodes',type=int,default=12)
    parser.add_argument('--output',type=Path,default=ROOT/'results/label_alignment_v7')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    protocol=json.loads((DATA/'protocol.json').read_text())
    torch.set_num_threads(4)
    model=configure_policy(protocol)
    processor,postprocessor=make_smolvla_pre_post_processors(model.config,protocol['stats'])
    parameters={n:p for n,p in model.named_parameters() if p.requires_grad}
    weights=load_file(str(args.run/args.ckpt))
    if set(weights)!=set(parameters):raise ValueError('Checkpoint keys differ')
    with torch.no_grad():
        for n,p in parameters.items():p.copy_(weights[n].to(p.device))
    del weights
    manifest=json.loads((args.dagger/'manifest.json').read_text())
    rows=[]
    for rec in manifest['accepted'][:args.episodes]:
        seed=rec['seed']
        arr=np.load(args.dagger/f'episode_{seed}.npz')
        states,labels,images=arr['states'],arr['actions'],arr['images']
        grip=states[:,5]<0.45
        rel_idx=np.where(grip&(labels[:,-1,5]>0.6))[0]
        closed_idx=np.where(grip&(labels[:,-1,5]<0.2))[0]
        pick=list(rel_idx[::max(1,len(rel_idx)//4)][:4])+list(closed_idx[::max(1,len(closed_idx)//2)][:2])
        for i in pick:
            raw={'observation.state':torch.from_numpy(states[i]),'task':protocol['task']}
            for cam,key in [(0,'camera1'),(1,'camera2')]:
                raw[f'observation.images.{key}']=torch.from_numpy(images[i,cam].copy()).permute(2,0,1).float()/255
            batch=processor(raw)
            torch.manual_seed(90000+seed);torch.cuda.manual_seed_all(90000+seed)
            model.reset()
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                prediction=model.predict_action_chunk(batch)
            chunk=postprocessor(prediction.float()).cpu().numpy()[0]
            kind='release' if labels[i,-1,5]>0.6 else 'closed'
            rows.append({'seed':seed,'anchor':int(i),'kind':kind,'jaw_q':float(states[i,5]),
                         'label_jaw':labels[i,:,5].tolist(),'model_jaw':chunk[:,5].tolist(),
                         'model_opens':bool(chunk[:,5].max()>0.6),
                         'jaw_rmse':float(np.sqrt(((labels[i,:,5]-chunk[:,5])**2).mean()))})
        print(seed,'done',len(rows),flush=True)
    summary={}
    for kind in ['release','closed']:
        sub=[r for r in rows if r['kind']==kind]
        summary[kind]={'n':len(sub),'model_opens':sum(r['model_opens'] for r in sub),
                       'mean_jaw_rmse':float(np.mean([r['jaw_rmse'] for r in sub])),
                       'mean_model_jaw_end':float(np.mean([r['model_jaw'][-1] for r in sub])),
                       'mean_label_jaw_end':float(np.mean([r['label_jaw'][-1] for r in sub]))}
    (args.output/'alignment.json').write_text(json.dumps({'run':str(args.run),'ckpt':args.ckpt,'dagger':str(args.dagger),
                                                          'summary':summary,'rows':rows},indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()