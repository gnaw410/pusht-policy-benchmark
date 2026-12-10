"""Train SmolVLA on matching physical simulation demos; isolated from real data."""
import json
from pathlib import Path
import sys
import time
import random

import numpy as np
import torch
from safetensors.torch import save_file,load_file
from torch.utils.data import Dataset,DataLoader

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from run_inference import load_policy
from finetune import sha256
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

DATA=ROOT/'data';CACHE=ROOT/'cache';RUN=ROOT/'runs/adaptation_v1'


def cache_demos(protocol: dict) -> None:
    if (CACHE/'arrays.npz').exists():return
    CACHE.mkdir(exist_ok=True)
    selections=[]
    for ep in protocol['demonstrations']:
        last=ep['frames']-protocol['horizon']
        anchors=np.arange(0,last+1,5) if ep['split']=='train' else np.unique(np.linspace(0,last,8).astype(int))
        selections.append((ep,anchors))
    n=sum(len(a) for _,a in selections)
    images=np.lib.format.open_memmap(CACHE/'images.npy',mode='w+',dtype=np.uint8,shape=(n,2,3,256,256))
    states=[];targets=[];splits=[];seeds=[];offset=0
    for ep,anchors in selections:
        with np.load(DATA/f'episode_{ep["seed"]}.npz') as arr:
            for a in anchors:
                images[offset]=arr['images'][a].transpose(0,3,1,2)
                states.append(arr['states'][a]);targets.append(arr['actions'][a:a+protocol['horizon']])
                splits.append(ep['split']);seeds.append(ep['seed']);offset+=1
    images.flush()
    np.savez(CACHE/'arrays.npz',states=np.asarray(states),targets=np.asarray(targets),splits=np.asarray(splits),seeds=np.asarray(seeds))
    print('Cached',n,'anchors',flush=True)


class SimExamples(Dataset):
    def __init__(self,split: str,protocol: dict):
        arrays=np.load(CACHE/'arrays.npz')
        self.states=arrays['states'];self.targets=arrays['targets'];self.indices=np.flatnonzero(arrays['splits']==split)
        self.images=np.load(CACHE/'images.npy',mmap_mode='r');self.protocol=protocol
    def __len__(self) -> int:return len(self.indices)
    def __getitem__(self,i: int) -> dict:
        j=self.indices[i]
        return {'observation.state':torch.from_numpy(self.states[j].copy()),'action':torch.from_numpy(self.targets[j].copy()),
                'observation.images.camera1':torch.from_numpy(self.images[j,0].copy()).float()/255,
                'observation.images.camera2':torch.from_numpy(self.images[j,1].copy()).float()/255,'task':self.protocol['task']}


def configure_policy(protocol: dict):
    model=load_policy()
    model.config.chunk_size=protocol['horizon'];model.config.n_action_steps=protocol['execute_steps']
    model.config.resize_imgs_with_padding=tuple(protocol['policy_resize'])
    model.model.config=model.config;model.reset()
    # FP32 trainable weights/moments; frozen VLM retains native checkpoint precision.
    for p in model.parameters():
        if p.requires_grad:p.data=p.data.float()
    return model


def validation(model,processor,loader,protocol: dict) -> float:
    model.eval();losses=[]
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        for i,raw in enumerate(loader):
            batch=processor(raw);b=batch['action'].shape[0]
            noise=torch.randn((b,protocol['horizon'],32),device='cuda',generator=torch.Generator(device='cuda').manual_seed(70000+i))
            t=torch.linspace(.1,.9,b,device='cuda')
            loss,_=model(batch,noise=noise,time=t)
            losses.extend([loss.item()]*b)
    if not np.isfinite(losses).all():raise ValueError('invalid validation')
    return float(np.mean(losses))


def main() -> None:
    RUN.mkdir(parents=True,exist_ok=False)
    protocol=json.loads((DATA/'protocol.json').read_text());cache_demos(protocol)
    (RUN/'protocol.json').write_text(json.dumps(protocol,indent=2))
    torch.set_num_threads(4);random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    model=configure_policy(protocol)
    processor,_=make_smolvla_pre_post_processors(model.config,protocol['stats'])
    training=DataLoader(SimExamples('train',protocol),batch_size=protocol['batch_size'],shuffle=True,num_workers=0,
                        generator=torch.Generator().manual_seed(42))
    val=DataLoader(SimExamples('validation',protocol),batch_size=4,shuffle=False,num_workers=0)
    parameters={n:p for n,p in model.named_parameters() if p.requires_grad}
    optimizer=torch.optim.AdamW(parameters.values(),lr=protocol['lr'],betas=(.9,.95),weight_decay=1e-5)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda s:min((s+1)/protocol['warmup_steps'],1))
    before=validation(model,processor,val,protocol)
    print('BASE VALIDATION',before,'training anchors',len(training.dataset),'validation anchors',len(val.dataset),flush=True)
    (RUN/'initial_validation.json').write_text(json.dumps({'flow_loss':before}))
    iterator=iter(training);best=float('inf');best_step=0;started=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with (RUN/'steps.jsonl').open('x') as stream:
        for step in range(1,protocol['training_steps']+1):
            try:raw=next(iterator)
            except StopIteration:iterator=iter(training);raw=next(iterator)
            model.train();optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):loss,_=model(processor(raw))
            if not torch.isfinite(loss):raise ValueError('nonfinite loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(parameters.values(),10.)
            if not torch.isfinite(norm):raise ValueError('nonfinite gradient')
            optimizer.step();scheduler.step()
            record={'step':step,'training_flow_loss':loss.item(),'gradient_norm':norm.item()}
            if step%protocol['validation_every']==0:
                result=validation(model,processor,val,protocol);record['validation_flow_loss']=result
                if result<best:
                    best,best_step=result,step
                    save_file({n:p.detach().cpu().contiguous() for n,p in parameters.items()},str(RUN/'best_trainable.safetensors'))
                print('STEP',step,'train',loss.item(),'validation',result,'best',best_step,flush=True)
            elif step%50==0:print('STEP',step,'train',loss.item(),flush=True)
            stream.write(json.dumps(record)+'\n');stream.flush()
    torch.cuda.synchronize()
    saved=load_file(str(RUN/'best_trainable.safetensors'))
    with torch.no_grad():
        for n,p in parameters.items():p.copy_(saved[n].to(p.device))
    restored=validation(model,processor,val,protocol)
    if not np.isclose(restored,best,rtol=2e-4):raise ValueError('reload failed')
    report={'base_validation':before,'best_validation':restored,'best_step':best_step,'steps':protocol['training_steps'],
            'trainable_parameters':sum(p.numel() for p in parameters.values()),'batch_size':protocol['batch_size'],
            'precision':'BF16 autocast, FP32 trainable weights and Adam moments; frozen native VLM',
            'seconds':time.perf_counter()-started,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
            'checkpoint_sha256':sha256(RUN/'best_trainable.safetensors'),'scope':'matched simulation; no final evaluation used for checkpoint selection'}
    (RUN/'metrics.json').write_text(json.dumps(report,indent=2));model.config.save_pretrained(RUN/'config')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
