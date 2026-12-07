"""Short supervised adaptation probe; freezes backbone, trains final action layer only.

This is a training-path verification, NOT a complete Diffusion Policy reproduction.
"""
import argparse
import json
from pathlib import Path
import time
import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from policy_adapter import PushTPolicy


def train(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "training.json").exists():
        raise FileExistsError(args.output)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    adapter = PushTPolicy(args.model, "cuda", 20)
    policy = adapter.policy
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    head = policy.diffusion.unet.final_conv[-1]
    for parameter in head.parameters():
        parameter.requires_grad_(True)
    # Keep eval-mode image cropping fixed so this probe doesn't add crop randomness.
    policy.eval()
    table = pq.read_table(args.data / "data/chunk-000/file-000.parquet").to_pydict()
    episode_meta = pq.read_table(args.data / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    splits = json.loads(Path("outputs/data/dataset_summary.json").read_text())
    training_episodes = set(splits["train_episodes"])
    eligible = [m for m in episode_meta if m["episode_index"] in training_episodes and m["length"] > 20]
    generator = np.random.default_rng(42)
    capture = cv2.VideoCapture(str(next(args.data.glob("videos/**/*.mp4"))))
    examples = []
    for meta in eligible[:12]:
        local = min(10, meta["length"] - 17)
        offset = meta["dataset_from_index"] + local
        frames = []
        for j in [0, 1]:
            seconds = meta["videos/observation.image/from_timestamp"] + (local+j)/10
            capture.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
            ok, bgr = capture.read()
            if not ok:
                raise RuntimeError("Video decode failed")
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        examples.append((np.stack(frames), np.array(table["observation.state"][offset:offset+2]), np.array(table["action"][offset:offset+16])))
    capture.release()
    if not examples:
        raise RuntimeError("No training examples")
    def batch(indices):
        chosen=[examples[i] for i in indices]
        image=torch.tensor(np.stack([x[0] for x in chosen]),dtype=torch.float32,device="cuda").permute(0,1,4,2,3)/255
        state=torch.tensor(np.stack([x[1] for x in chosen]),dtype=torch.float32,device="cuda")
        action=torch.tensor(np.stack([x[2] for x in chosen]),dtype=torch.float32,device="cuda")
        n=adapter.norm
        image=(image-n['normalize_inputs.buffer_observation_image.mean'])/(n['normalize_inputs.buffer_observation_image.std']+1e-8)
        low,high=n['normalize_inputs.buffer_observation_state.min'],n['normalize_inputs.buffer_observation_state.max']
        state=2*(state-low)/(high-low+1e-8)-1
        low,high=n['normalize_targets.buffer_action.min'],n['normalize_targets.buffer_action.max']
        action=2*(action-low)/(high-low+1e-8)-1
        return {'observation.image':image,'observation.state':state,'action':action,'action_is_pad':torch.zeros((len(indices),16),dtype=torch.bool,device='cuda')}
    optimizer=torch.optim.Adam(head.parameters(),lr=1e-5)
    torch.cuda.reset_peak_memory_stats()
    before={k:v.detach().clone() for k,v in head.state_dict().items()}
    history=[]
    started=time.perf_counter()
    for step in range(args.steps):
        data=batch(generator.integers(0,len(examples),size=2))
        loss,_=policy(data)
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite training loss')
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
        if step%10==0:
            print(f'step={step} loss={history[-1]:.6f}',flush=True)
    changed=any(not torch.equal(before[k],v) for k,v in head.state_dict().items())
    if not changed:
        raise RuntimeError('Head did not update')
    checkpoint=args.output/'action_head.pt'
    torch.save(head.state_dict(),checkpoint)
    # Verify checkpoint round-trip independently of the in-memory parameters.
    restored=torch.load(checkpoint,weights_only=True)
    for k,v in head.state_dict().items():
        assert torch.equal(restored[k],v)
    report={'purpose':'training-path probe, not converged fine-tuning or held-out performance',
            'steps':args.steps,'examples':len(examples),'batch_size':2,'trainable_parameters':sum(p.numel() for p in head.parameters()),
            'total_parameters':adapter.parameter_count,'parameter_updated':changed,'checkpoint_roundtrip':True,
            'peak_allocated_mb':torch.cuda.max_memory_allocated()/2**20,
            'wall_seconds':time.perf_counter()-started,'losses':history,'episode_ids':[m['episode_index'] for m in eligible[:12]]}
    (args.output/'training.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='losses'},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--model',type=Path,default=Path('models/diffusion_pusht'))
    parser.add_argument('--output',type=Path,default=Path('outputs/training_probe'))
    parser.add_argument('--steps',type=int,default=50)
    args=parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    train(args)
