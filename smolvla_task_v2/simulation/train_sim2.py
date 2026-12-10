"""Full-budget behavior cloning on demos + DAgger labels.

Differences from train_sim.py: stride-2 anchors, optional DAgger source, cosine
lr decay, best+last checkpoints, configurable budget. Validation stays on the
frozen demo validation anchors with the same fixed noise for comparability.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time
import random

import numpy as np
import torch
from safetensors.torch import save_file,load_file
from torch.utils.data import Dataset,DataLoader

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent));sys.path.insert(0,str(ROOT))
from train_sim import configure_policy, validation
from finetune import sha256
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

DATA=ROOT/'data';DAGGER=ROOT/'data_dagger'


def build_cache(protocol: dict,daggers: list[Path],cache: Path,stride: int,demo_override: Path=None) -> None:
    if (cache/'arrays.npz').exists():return
    cache.mkdir(exist_ok=True,parents=True)
    sources=[(demo_override,'reactive') if demo_override else (DATA,'train'),(DATA,'validation')]
    for dagger in daggers:sources.append((dagger,'dagger'))
    selections=[]
    for directory,split in sources:
        manifest=protocol['demonstrations'] if directory==DATA else json.loads((directory/'manifest.json').read_text())['accepted']
        for ep in manifest:
            frames=ep['frames']
            if split in ('dagger','reactive'):
                # Chunk-per-anchor sources: 'actions' already holds 20-step expert chunks.
                anchors=np.arange(0,frames,stride)
            else:
                last=frames-protocol['horizon']
                if last<0:continue
                anchors=np.unique(np.linspace(0,last,8).astype(int)) if split=='validation' else np.arange(0,last+1,stride)
            selections.append((directory,split,ep,anchors))
    n=sum(len(a) for *_,a in selections)
    images=np.lib.format.open_memmap(cache/'images.npy',mode='w+',dtype=np.uint8,shape=(n,2,3,256,256))
    states=[];targets=[];splits=[];seeds=[];offset=0
    for directory,split,ep,anchors in selections:
        with np.load(directory/f'episode_{ep["seed"]}.npz') as arr:
            for a in anchors:
                images[offset]=arr['images'][a] if arr['images'].ndim==4 and arr['images'].shape[1]==3 else arr['images'][a].transpose(0,3,1,2)
                states.append(arr['states'][a])
                targets.append(arr['actions'][a] if split in ('dagger','reactive') else arr['actions'][a:a+protocol['horizon']])
                splits.append('train' if split=='reactive' else split);seeds.append(ep['seed']);offset+=1
    images.flush()
    np.savez(cache/'arrays.npz',states=np.asarray(states),targets=np.asarray(targets),
             splits=np.asarray(splits),seeds=np.asarray(seeds))
    print('cached',n,'anchors',dict(zip(*np.unique(np.asarray(splits),return_counts=True))),flush=True)


class SimExamples(Dataset):
    def __init__(self,split: str,protocol: dict,cache: Path):
        arrays=np.load(cache/'arrays.npz')
        self.states=arrays['states'];self.targets=arrays['targets']
        self.indices=np.flatnonzero(arrays['splits']==split)
        self.images=np.load(cache/'images.npy',mmap_mode='r');self.protocol=protocol
    def __len__(self):return len(self.indices)
    def __getitem__(self,i: int) -> dict:
        j=self.indices[i]
        return {'observation.state':torch.from_numpy(self.states[j].copy()),'action':torch.from_numpy(self.targets[j].copy()),
                'observation.images.camera1':torch.from_numpy(self.images[j,0].copy()).float()/255,
                'observation.images.camera2':torch.from_numpy(self.images[j,1].copy()).float()/255,'task':self.protocol['task']}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,default=ROOT/'runs/adaptation_v3')
    parser.add_argument('--dagger',type=Path,nargs='+',default=[DAGGER])
    parser.add_argument('--steps',type=int,default=20000)
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--lr',type=float,default=1e-4)
    parser.add_argument('--warmup',type=int,default=200)
    parser.add_argument('--val-every',type=int,default=1000)
    parser.add_argument('--stride',type=int,default=2)
    parser.add_argument('--snapshot-every',type=int,default=2500)
    parser.add_argument('--init',type=Path,default=None,help='resume trainable weights from checkpoint')
    parser.add_argument('--demo-override',type=Path,default=None,help='chunk-per-anchor relabeled demos replacing raw demo train split')
    args=parser.parse_args()
    protocol=json.loads((DATA/'protocol.json').read_text())
    if args.run.exists():raise ValueError(f'refusing to overwrite {args.run}')
    daggers=[d for d in args.dagger if d.exists()]
    cache=ROOT/f'cache_{args.run.name}'
    build_cache(protocol,daggers,cache,args.stride,args.demo_override)
    args.run.mkdir(parents=True)
    torch.set_num_threads(4);random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    model=configure_policy(protocol)
    if args.init is not None:
        parameters={n:p for n,p in model.named_parameters() if p.requires_grad}
        weights=load_file(str(args.init))
        if set(weights)!=set(parameters):raise ValueError('init keys differ')
        with torch.no_grad():
            for n,p in parameters.items():p.copy_(weights[n].to(p.device))
    processor,_=make_smolvla_pre_post_processors(model.config,protocol['stats'])
    training=DataLoader(SimExamples('train',protocol,cache),batch_size=args.batch_size,shuffle=True,num_workers=0,
                        generator=torch.Generator().manual_seed(42))
    dagger_loader=DataLoader(SimExamples('dagger',protocol,cache),batch_size=args.batch_size,shuffle=False,num_workers=0) if (cache/'arrays.npz').exists() and np.isin(np.load(cache/'arrays.npz')['splits'],'dagger').any() else None
    val=DataLoader(SimExamples('validation',protocol,cache),batch_size=4,shuffle=False,num_workers=0)
    parameters={n:p for n,p in model.named_parameters() if p.requires_grad}
    optimizer=torch.optim.AdamW(parameters.values(),lr=args.lr,betas=(.9,.95),weight_decay=1e-5)
    def lr_lambda(s):
        if s<args.warmup:return (s+1)/args.warmup
        progress=(s-args.warmup)/max(1,args.steps-args.warmup)
        return 0.1+0.9*0.5*(1+math.cos(math.pi*min(progress,1.)))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_lambda)
    before=validation(model,processor,val,protocol)
    print('BASE VALIDATION',before,'train anchors',len(training.dataset),
          'dagger anchors',len(dagger_loader.dataset) if dagger_loader else 0,'val anchors',len(val.dataset),flush=True)
    (args.run/'initial_validation.json').write_text(json.dumps({'flow_loss':before}))
    iterator=iter(training);best=float('inf');best_step=0;started=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with (args.run/'steps.jsonl').open('x') as stream:
        for step in range(1,args.steps+1):
            try:raw=next(iterator)
            except StopIteration:iterator=iter(training);raw=next(iterator)
            model.train();optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):loss,_=model(processor(raw))
            if not torch.isfinite(loss):raise ValueError('nonfinite loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(parameters.values(),10.)
            if not torch.isfinite(norm):raise ValueError('nonfinite gradient')
            optimizer.step();scheduler.step()
            record={'step':step,'training_flow_loss':loss.item(),'gradient_norm':norm.item(),'lr':scheduler.get_last_lr()[0]}
            if step%args.val_every==0 or step==args.steps:
                result=validation(model,processor,val,protocol);record['validation_flow_loss']=result
                if result<best:
                    best,best_step=result,step
                    save_file({n:p.detach().cpu().contiguous() for n,p in parameters.items()},str(args.run/'best_trainable.safetensors'))
                print('STEP',step,'train',loss.item(),'validation',result,'best',best_step,flush=True)
            if step%args.snapshot_every==0:
                save_file({n:p.detach().cpu().contiguous() for n,p in parameters.items()},str(args.run/f'snapshot_{step:06d}.safetensors'))
            elif step%200==0:print('STEP',step,'train',loss.item(),flush=True)
            stream.write(json.dumps(record)+'\n');stream.flush()
    save_file({n:p.detach().cpu().contiguous() for n,p in parameters.items()},str(args.run/'last_trainable.safetensors'))
    torch.cuda.synchronize()
    saved=load_file(str(args.run/'best_trainable.safetensors'))
    with torch.no_grad():
        for n,p in parameters.items():p.copy_(saved[n].to(p.device))
    restored=validation(model,processor,val,protocol)
    if not np.isclose(restored,best,rtol=2e-4):raise ValueError('reload failed')
    report={'base_validation':before,'best_validation':restored,'best_step':best_step,'steps':args.steps,
            'batch_size':args.batch_size,'lr':args.lr,'warmup':args.warmup,'schedule':'linear warmup + cosine to 10% lr',
            'stride':args.stride,'dagger_source':[str(d) for d in daggers],'demo_override':str(args.demo_override),
            'init':str(args.init),'trainable_parameters':sum(p.numel() for p in parameters.values()),
            'precision':'BF16 autocast, FP32 trainable weights and Adam moments; frozen native VLM',
            'seconds':time.perf_counter()-started,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
            'checkpoint_sha256':sha256(args.run/'best_trainable.safetensors'),
            'scope':'matched simulation; validation anchors identical to earlier runs; final evaluation never used for selection'}
    (args.run/'metrics.json').write_text(json.dumps(report,indent=2));model.config.save_pretrained(args.run/'config')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
