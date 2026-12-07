"""Two-frame visual BC predicting eight future target positions.

Training uses valid same-episode targets only. Closed-loop execution consumes two
actions and replans, while observation history is updated at every environment step.
"""
import argparse
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from bc import SpatialFeatures, sha256


def sequence_indices(episodes: np.ndarray, history: int = 2, horizon: int = 8) -> tuple[np.ndarray,np.ndarray,np.ndarray]:
    if history < 1 or horizon < 1 or len(episodes) < 1:
        raise ValueError("Positive history/horizon and nonempty episodes required")
    starts=np.r_[0,np.flatnonzero(episodes[1:]!=episodes[:-1])+1]
    ends=np.r_[starts[1:],len(episodes)]
    if len(np.unique(episodes[starts]))!=len(starts):
        raise ValueError("Each episode must occupy one contiguous range")
    low=np.repeat(starts,ends-starts)
    high=np.repeat(ends,ends-starts)
    index=np.arange(len(episodes))
    previous=np.maximum(index[:,None]+np.arange(1-history,1),low[:,None])
    future=index[:,None]+np.arange(horizon)
    valid=future<high[:,None]
    future=np.minimum(future,high[:,None]-1)
    return previous,future,valid


def sequence_stats(state: np.ndarray, action: np.ndarray, anchors: np.ndarray, future: np.ndarray, valid: np.ndarray) -> dict:
    delta=action[future[anchors]]-state[anchors,None,:]
    delta=delta[valid[anchors]]
    return {"state_mean":state[anchors].mean(0).tolist(),"state_std":state[anchors].std(0).clip(1e-3).tolist(),
            "delta_mean":delta.mean(0).tolist(),"delta_std":delta.std(0).clip(1e-3).tolist()}


def masked_mse(prediction: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    weight=valid.unsqueeze(-1).to(prediction.dtype)
    return (((prediction-target)/scale).square()*weight).sum()/(weight.sum()*prediction.shape[-1]).clamp_min(1)


class SequenceDataset(Dataset):
    def __init__(self, cache: Path, split: str):
        self.images=np.load(cache/'images.npy',mmap_mode='r')
        arrays=np.load(cache/'arrays.npz')
        self.state,self.action,self.indices=arrays['state'],arrays['action'],arrays[split]
        self.previous,self.future,self.valid=sequence_indices(arrays['episode'])

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple:
        index=self.indices[item]
        previous,future=self.previous[index],self.future[index]
        return (torch.from_numpy(self.images[previous].copy()),torch.from_numpy(self.state[previous].copy()),
                torch.from_numpy(self.action[future].copy()),torch.from_numpy(self.valid[index].copy()))


class ChunkVisualBC(nn.Module):
    history=2
    horizon=8

    def __init__(self, stats: dict):
        super().__init__()
        for name in ['state_mean','state_std','delta_mean','delta_std']:
            self.register_buffer(name,torch.tensor(stats[name],dtype=torch.float32))
        self.encoder=nn.Sequential(
            nn.Conv2d(3,16,5,stride=2,padding=2),nn.ReLU(),
            nn.Conv2d(16,32,3,stride=2,padding=1),nn.ReLU(),
            nn.Conv2d(32,64,3,stride=2,padding=1),nn.ReLU(),
            nn.Conv2d(64,64,3,stride=2,padding=1),nn.ReLU(),SpatialFeatures())
        self.head=nn.Sequential(nn.Linear(260,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,16))

    def forward(self, images: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        batch=images.shape[0]
        features=self.encoder(images.reshape(batch*2,3,96,96).float()/255*2-1).reshape(batch,-1)
        normalized_states=((states-self.state_mean)/self.state_std).flatten(1)
        delta=self.head(torch.cat([features,normalized_states],dim=-1)).reshape(batch,8,2)
        return states[:,-1,None,:]+delta*self.delta_std+self.delta_mean


@torch.inference_mode()
def metrics(model: ChunkVisualBC, loader: DataLoader, device: str) -> dict:
    model.eval()
    squared,normalized,count,first_squared,first_count=0.,0.,0,0.,0
    for images,states,targets,valid in loader:
        images,states,targets,valid=images.to(device),states.to(device),targets.to(device),valid.to(device)
        error=model(images,states)-targets
        mask=valid.unsqueeze(-1)
        squared+=(error.square()*mask).sum().item()
        normalized+=((error/model.delta_std).square()*mask).sum().item()
        count+=valid.sum().item()*2
        first_squared+=error[:,0].square().sum().item()
        first_count+=error[:,0].numel()
    return {'normalized_mse':normalized/count,'sequence_rmse_px':(squared/count)**0.5,'first_action_rmse_px':(first_squared/first_count)**0.5}


def train(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True,exist_ok=False)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    arrays=np.load(args.cache/'arrays.npz')
    manifest=json.loads((args.cache/'manifest.json').read_text())
    previous,future,valid=sequence_indices(arrays['episode'])
    stats=sequence_stats(arrays['state'],arrays['action'],arrays['train'],future,valid)
    model=ChunkVisualBC(stats).to(args.device)
    generator=torch.Generator().manual_seed(args.seed)
    train_loader=DataLoader(SequenceDataset(args.cache,'train'),batch_size=args.batch_size,shuffle=True,generator=generator,num_workers=0,pin_memory=args.device=='cuda')
    val_loader=DataLoader(SequenceDataset(args.cache,'validation'),batch_size=args.batch_size,num_workers=0,pin_memory=args.device=='cuda')
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs,eta_min=args.lr/10)
    initial=metrics(model,val_loader,args.device)
    best,best_epoch=float('inf'),0
    if args.device=='cuda':
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    with (args.output/'epochs.jsonl').open('x',encoding='utf-8') as log:
        for epoch in range(1,args.epochs+1):
            epoch_start=time.perf_counter()
            model.train()
            train_sum,train_coordinates=0.,0
            for images,states,targets,mask in train_loader:
                images,states,targets,mask=images.to(args.device,non_blocking=True),states.to(args.device,non_blocking=True),targets.to(args.device,non_blocking=True),mask.to(args.device,non_blocking=True)
                prediction=model(images,states)
                loss=masked_mse(prediction,targets,mask,model.delta_std)
                if not torch.isfinite(loss):raise ValueError('Non-finite loss')
                optimizer.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
                coordinates=mask.sum().item()*2
                train_sum+=loss.detach().item()*coordinates
                train_coordinates+=coordinates
            result=metrics(model,val_loader,args.device)
            scheduler.step()
            record={'epoch':epoch,'train_normalized_mse':train_sum/train_coordinates,**result,'seconds':time.perf_counter()-epoch_start}
            log.write(json.dumps(record)+'\n');log.flush()
            if result['normalized_mse']<best:
                best,best_epoch=result['normalized_mse'],epoch
                torch.save({'architecture':'two_frame_eight_action_bc_v1','stats':stats,'state_dict':model.state_dict(),'epoch':epoch,
                            'validation':result,'history':2,'horizon':8,'execute_steps':2,
                            'source':'random initialization; all network parameters trained'},args.output/'best.pt')
            print(f"epoch={epoch:03d} train_loss={record['train_normalized_mse']:.4f} val_seq_rmse={result['sequence_rmse_px']:.2f}px val_first_rmse={result['first_action_rmse_px']:.2f}px seconds={record['seconds']:.2f} best_epoch={best_epoch}",flush=True)
    if args.device=='cuda':torch.cuda.synchronize()
    elapsed=time.perf_counter()-started
    checkpoint=torch.load(args.output/'best.pt',map_location=args.device,weights_only=True)
    model.load_state_dict(checkpoint['state_dict'],strict=True)
    restored=metrics(model,val_loader,args.device)
    if not np.isclose(restored['normalized_mse'],best,rtol=1e-5):raise ValueError('Checkpoint validation mismatch')
    report={'timestamp_utc':datetime.now(timezone.utc).isoformat(),'architecture':'two frame shared CNN + MLP; 8 target positions, execute first 2',
            'settings':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},'parameter_count':sum(p.numel() for p in model.parameters()),
            'stats':stats,'history':2,'horizon':8,'execute_steps':2,'split':manifest['split'],
            'train_frames':len(train_loader.dataset),'validation_frames':len(val_loader.dataset),
            'normalization':'training-only state and same-episode future action deltas; fixed RGB /255 -> [-1,1]',
            'padding':'history duplicates first frame; future repeats last target but padded coordinates excluded from loss',
            'initial_validation':initial,'best_epoch':best_epoch,'best_validation':restored,'selection':'minimum masked normalized sequence MSE on offline validation',
            'training_seconds':elapsed,'peak_allocated_mb':torch.cuda.max_memory_allocated()/2**20 if args.device=='cuda' else 0,
            'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0) if args.device=='cuda' else 'CPU',
            'checkpoint_sha256':sha256(args.output/'best.pt'),'cache_manifest_sha256':sha256(args.cache/'manifest.json'),
            'checkpoint_reload_verified':True,'simulation_seed_plan':{'development':list(range(2000,2010)),'final':list(range(3000,3030))}}
    (args.output/'training.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ['split','stats','settings']},indent=2),flush=True)


class ChunkBCPolicy:
    def __init__(self, checkpoint: Path, device: str='cuda'):
        artifact=torch.load(checkpoint,map_location=device,weights_only=True)
        if artifact['architecture']!='two_frame_eight_action_bc_v1':raise ValueError('Unexpected checkpoint architecture')
        self.device=device
        self.execute_steps=artifact['execute_steps']
        if not 1<=self.execute_steps<=8:raise ValueError('Invalid action execution count')
        self.policy=ChunkVisualBC(artifact['stats']).to(device)
        self.policy.load_state_dict(artifact['state_dict'],strict=True);self.policy.eval()
        self.parameter_count=sum(p.numel() for p in self.policy.parameters())
        self.reset()

    def reset(self) -> None:
        self.images=deque(maxlen=2)
        self.states=deque(maxlen=2)
        self.actions=deque()

    def needs_prediction(self) -> bool:
        return not self.actions

    @torch.inference_mode()
    def act(self, observation: dict) -> np.ndarray:
        self.images.append(np.asarray(observation['pixels']).copy())
        self.states.append(np.asarray(observation['agent_pos'],dtype=np.float32).copy())
        if len(self.images)==1:
            self.images.appendleft(self.images[0].copy());self.states.appendleft(self.states[0].copy())
        if not self.actions:
            images=torch.as_tensor(np.stack(self.images),device=self.device).permute(0,3,1,2).unsqueeze(0)
            states=torch.as_tensor(np.stack(self.states),device=self.device).unsqueeze(0)
            chunk=self.policy(images,states)[0,:self.execute_steps].clamp(0,512).cpu().numpy()
            self.actions.extend(chunk)
        return self.actions.popleft()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=Path('cache/bc'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--lr',type=float,default=0.001)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args=p.parse_args()
    if args.epochs<1 or args.batch_size<1 or args.lr<=0:p.error('Positive epochs/batch-size/lr required')
    train(args)
