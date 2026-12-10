"""Continue matched simulated-task adaptation; use v1 dev rollouts only for iteration."""
import json
from pathlib import Path
import sys
import time
import torch
from safetensors.torch import load_file,save_file
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from train_sim import DATA,CACHE,SimExamples,configure_policy,validation
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors
from finetune import sha256


def main() -> None:
    run=ROOT/'runs/adaptation_v2';run.mkdir(parents=True,exist_ok=False)
    initial=ROOT/'runs/adaptation_v1';protocol=json.loads((DATA/'protocol.json').read_text())
    (run/'protocol.json').write_text(json.dumps({**protocol,'initial_checkpoint_sha256':sha256(initial/'best_trainable.safetensors'),
        'purpose':'continued optimization after v1 failure on development seeds 1000-1019; final seeds 2000-2019 locked and untouched'},indent=2))
    torch.set_num_threads(4);torch.manual_seed(77);torch.cuda.manual_seed_all(77)
    model=configure_policy(protocol)
    trainable={n:p for n,p in model.named_parameters() if p.requires_grad}
    weight=load_file(str(initial/'best_trainable.safetensors'))
    if set(weight)!=set(trainable):raise ValueError('trainable checkpoint mismatch')
    with torch.no_grad():
        for n,p in trainable.items():p.copy_(weight[n].to(p.device))
    del weight
    pre,_=make_smolvla_pre_post_processors(model.config,protocol['stats'])
    train=DataLoader(SimExamples('train',protocol),batch_size=protocol['batch_size'],shuffle=True,num_workers=0,
                       generator=torch.Generator().manual_seed(77))
    val=DataLoader(SimExamples('validation',protocol),batch_size=4,shuffle=False,num_workers=0)
    optimizer=torch.optim.AdamW(trainable.values(),lr=2e-5,betas=(.9,.95),weight_decay=1e-5)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda s:min((s+1)/100,1))
    initial_loss=validation(model,pre,val,protocol);best=initial_loss;best_step=0
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter();iterator=iter(train)
    with (run/'steps.jsonl').open('x') as log:
        for step in range(1,5001):
            try:batch=next(iterator)
            except StopIteration:iterator=iter(train);batch=next(iterator)
            model.train();optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):loss,_=model(pre(batch))
            if not torch.isfinite(loss):raise ValueError('nonfinite flow loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(trainable.values(),10)
            if not torch.isfinite(norm):raise ValueError('nonfinite gradients')
            optimizer.step();scheduler.step()
            row={'step':step,'loss':loss.item(),'grad_norm':norm.item(),'lr':optimizer.param_groups[0]['lr']}
            if step%500==0:
                score=validation(model,pre,val,protocol);row['validation_loss']=score
                print('v2',step,'train',loss.item(),'val',score,'best',best_step,flush=True)
                if score<best:
                    best=score;best_step=step
                    save_file({n:p.detach().cpu().contiguous() for n,p in trainable.items()},str(run/'best_trainable.safetensors'))
            elif step%100==0:print('v2',step,'loss',loss.item(),flush=True)
            log.write(json.dumps(row)+'\n');log.flush()
    weights=load_file(str(run/'best_trainable.safetensors'))
    with torch.no_grad():
        for n,p in trainable.items():p.copy_(weights[n].to(p.device))
    restored=validation(model,pre,val,protocol)
    if abs(restored-best)>1e-5:raise ValueError('best checkpoint reload mismatch')
    torch.cuda.synchronize()
    result={'initial_v1_validation':initial_loss,'best_v2_validation':best,'best_step':best_step,
            'additional_steps':5000,'learning_rate':2e-5,'batch_size':4,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
            'seconds':time.perf_counter()-start,'checkpoint_sha256':sha256(run/'best_trainable.safetensors'),
            'scope':'development iteration after v1 matched-simulation failure; do not use seeds 1000-1019 for final claims'}
    (run/'metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
