"""Small-batch SO100 adaptation using official SmolVLA flow-matching loss.

Episode-held-out validation is local to this adaptation, not a claim that base
pretraining never saw these examples. No robot/closed-loop execution occurs.
"""
import argparse
import hashlib
import importlib.metadata
import json
from collections import Counter
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import save_file, load_file
from torch.utils.data import Dataset, DataLoader

from run_inference import ROOT, CAMERAS, load_policy
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

CACHE = ROOT / "cache/finetune_v1"
HORIZON = 50


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare() -> dict:
    manifest_path = CACHE / "manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    CACHE.mkdir(parents=True, exist_ok=True)
    data_root = ROOT / "data/so100"
    table = pq.read_table(data_root / "data/chunk-000/file-000.parquet").sort_by("index")
    ids = table["episode_index"].to_numpy()
    indices = table["index"].to_numpy()
    frames = table["frame_index"].to_numpy()
    timestamps = table["timestamp"].to_numpy()
    states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    meta = pq.read_table(data_root / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    if not np.array_equal(indices, np.arange(len(indices))):
        raise ValueError("Noncontiguous global indices")
    if not (np.isfinite(states).all() and np.isfinite(actions).all()):
        raise ValueError("Nonfinite state/action")
    ordered = np.random.default_rng(42).permutation(np.unique(ids))
    train_ids, val_ids = np.sort(ordered[:40]), np.sort(ordered[40:])
    if len(train_ids) != 40 or len(val_ids) != 10 or set(train_ids) & set(val_ids):
        raise ValueError("Expected 50 unique episodes split 40/10")
    train_rows = np.isin(ids, train_ids)
    stats = {}
    for key, values in [("observation.state", states), ("action", actions)]:
        v = values[train_rows].astype(np.float64)
        stats[key] = {"mean": v.mean(0).tolist(), "std": v.std(0).clip(1e-3).tolist(),
                      "min": v.min(0).tolist(), "max": v.max(0).tolist(), "count": [len(v)]}
    anchors, split, tasks, camera_locations = [], [], [], []
    for ep in sorted(meta, key=lambda x: x["episode_index"]):
        start, end, eid = ep["dataset_from_index"], ep["dataset_to_index"], ep["episode_index"]
        if end-start != ep["length"] or not np.all(ids[start:end] == eid):
            raise ValueError("Episode offset mismatch")
        if not np.array_equal(frames[start:end], np.arange(end-start)):
            raise ValueError("Frame index mismatch")
        if not np.allclose(timestamps[start:end], np.arange(end-start)/30, atol=1e-3):
            raise ValueError("Timestamp mismatch")
        if end-start < HORIZON:
            raise ValueError("Episode too short")
        is_train = eid in train_ids
        # Uniform sparse anchors cover each full trajectory; all targets stay in its episode.
        local = np.unique(np.linspace(0, end-start-HORIZON, 8 if is_train else 2).astype(int))
        for frame in local:
            anchor = start+int(frame)
            anchors.append(anchor); split.append(0 if is_train else 1); tasks.append(ep["tasks"][0])
            locations = {}
            for name in CAMERAS:
                key = f"observation.images.{name}"
                path = data_root / f"videos/{key}/chunk-{ep[f'videos/{key}/chunk_index']:03d}/file-{ep[f'videos/{key}/file_index']:03d}.mp4"
                global_frame = round((ep[f"videos/{key}/from_timestamp"]+float(timestamps[anchor]))*30)
                locations[name] = (str(path), global_frame)
            camera_locations.append(locations)
    anchors = np.asarray(anchors)
    if any(ids[a] != ids[a+HORIZON-1] for a in anchors):
        raise ValueError("Action chunk crossed episode")
    n = len(anchors)
    # Preserve original RGB pixels and resolution; official policy performs its own resizing.
    for name in CAMERAS:
        image_cache = np.lib.format.open_memmap(CACHE/f"{name}.npy",mode="w+",dtype=np.uint8,shape=(n,3,480,640))
        by_path: dict[str, dict[int, list[int]]] = {}
        for i, loc in enumerate(camera_locations):
            path, frame = loc[name]
            by_path.setdefault(path, {}).setdefault(frame, []).append(i)
        for path, lookup in by_path.items():
            capture = cv2.VideoCapture(path)
            if not capture.isOpened() or abs(capture.get(cv2.CAP_PROP_FPS)-30) > 1e-3:
                raise ValueError(f"Invalid video: {path}")
            try:
                for frame in range(max(lookup)+1):
                    if not capture.grab(): raise RuntimeError(f"Decode failed {name} frame {frame}")
                    if frame not in lookup: continue
                    ok, bgr = capture.retrieve()
                    if not ok or bgr.shape != (480,640,3): raise ValueError("Bad video frame")
                    actual = capture.get(cv2.CAP_PROP_POS_MSEC)/1000
                    if abs(actual-frame/30) > 1/30+.002: raise ValueError("Video timestamp mismatch")
                    rgb = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB).transpose(2,0,1)
                    for i in lookup[frame]: image_cache[i] = rgb
            finally:
                capture.release()
        image_cache.flush()
        print(f"Cached {name}: {n} real frames",flush=True)
    np.savez(CACHE/"arrays.npz",states=states[anchors],targets=np.stack([actions[a:a+HORIZON] for a in anchors]),
             anchors=anchors,episode_ids=ids[anchors],frame_ids=frames[anchors],split=np.asarray(split))
    manifest = {"seed":42,"train_episode_ids":train_ids.tolist(),"validation_episode_ids":val_ids.tolist(),
                "train_frames_for_statistics":int(train_rows.sum()),"validation_frames":int((~train_rows).sum()),
                "train_anchors":split.count(0),"validation_anchors":split.count(1),"horizon":HORIZON,
                "anchor_sampling":"8 uniform anchors per training episode, 2 per validation episode; all 50 actions valid",
                "tasks":tasks,"stats":stats,"source_parquet_sha256":sha256(data_root/"data/chunk-000/file-000.parquet"),
                "source_revision":json.loads((data_root/"source.json").read_text())["revision"],
                "cache_array_sha256":sha256(CACHE/"arrays.npz"),
                "scope":"single-task small-scale adaptation; upstream pretraining overlap unknown"}
    manifest_path.write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return manifest


class Examples(Dataset):
    def __init__(self, split: int, manifest: dict):
        arrays = np.load(CACHE/"arrays.npz")
        self.states, self.targets = arrays["states"], arrays["targets"]
        self.indices = np.flatnonzero(arrays["split"] == split)
        self.images = {name:np.load(CACHE/f"{name}.npy",mmap_mode="r") for name in CAMERAS}
        self.tasks = manifest["tasks"]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict:
        i = self.indices[item]
        row = {"observation.state":torch.from_numpy(self.states[i].copy()),
               "action":torch.from_numpy(self.targets[i].copy()),"task":self.tasks[i],
               "action_is_pad":torch.zeros(HORIZON,dtype=torch.bool)}
        for name, model_name in CAMERAS.items():
            row[f"observation.images.{model_name}"] = torch.from_numpy(self.images[name][i].copy()).float()/255
        return row


def validate(policy, processor, loader, generate: bool = False) -> dict:
    policy.eval()
    losses, squared, normalized_squared, coordinates = [], np.zeros(6), 0., 0
    # Fixed noise/time makes before/after flow-loss comparisons meaningful.
    with torch.no_grad(), torch.autocast("cuda",dtype=torch.bfloat16):
        for i, raw in enumerate(loader):
            batch = processor(dict(raw))
            generator = torch.Generator(device="cuda").manual_seed(9000+i)
            noise = torch.randn((1,HORIZON,policy.config.max_action_dim),generator=generator,device="cuda")
            t = torch.tensor([(.1,.3,.5,.7,.9)[i%5]],device="cuda")
            loss,_ = policy(dict(batch),noise=noise,time=t)
            if not torch.isfinite(loss): raise ValueError("Nonfinite validation loss")
            losses.append(loss.item())
            if generate:
                policy.reset()
                prediction = policy.predict_action_chunk(dict(batch),noise=noise)
                error = prediction.float()-batch["action"]
                if not torch.isfinite(error).all(): raise ValueError("Nonfinite generated action")
                squared += error.square().sum((0,1)).cpu().numpy()
                normalized_squared += error.square().sum().item()
                coordinates += error.numel()
    result = {"fixed_noise_flow_mse":float(np.mean(losses)),"validation_anchors":len(losses)}
    if generate:
        result.update({"generated_normalized_action_rmse":(normalized_squared/coordinates)**.5,
                       "generated_normalized_per_joint_rmse":np.sqrt(squared/(coordinates/6)).tolist()})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps",type=int,default=200)
    parser.add_argument("--eval-every",type=int,default=50)
    parser.add_argument("--lr",type=float,default=1e-4)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.steps < 1 or args.eval_every < 1 or args.lr <= 0: parser.error("positive settings required")
    args.output.mkdir(parents=True,exist_ok=False)
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    torch.set_num_threads(4)
    started = time.perf_counter()
    manifest = prepare()
    (args.output/"data_protocol.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    model = load_policy()
    pre, _ = make_smolvla_pre_post_processors(model.config,manifest["stats"])
    train_loader = DataLoader(Examples(0,manifest),batch_size=1,shuffle=True,num_workers=0,
                              generator=torch.Generator().manual_seed(42))
    val_loader = DataLoader(Examples(1,manifest),batch_size=1,shuffle=False,num_workers=0)
    trainable = {n:p for n,p in model.named_parameters() if p.requires_grad}
    if any("vlm_with_expert.vlm." in n for n in trainable): raise ValueError("VLM unexpectedly trainable")
    # Preserve a small frozen parameter to verify immutability without GPU copies.
    frozen_name, frozen_param = next((n,p) for n,p in model.named_parameters() if not p.requires_grad)
    frozen_before = frozen_param.detach().cpu().clone()
    tracked_name, tracked_param = next((n,p) for n,p in trainable.items() if "action_out_proj.weight" in n)
    tracked_before = tracked_param.detach().cpu().clone()
    optimizer = torch.optim.AdamW(trainable.values(),lr=args.lr,betas=(.9,.95),eps=1e-8,weight_decay=1e-10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:min((step+1)/10,1.0))
    before = validate(model,pre,val_loader,generate=True)
    print("BEFORE",json.dumps(before),flush=True)
    torch.cuda.reset_peak_memory_stats()
    best, best_step = float("inf"),0
    iterator = iter(train_loader)
    first_grad_norm = None
    first_step_seconds = None
    train_started = time.perf_counter()
    with (args.output/"steps.jsonl").open("x",encoding="utf-8") as log:
        for step in range(1,args.steps+1):
            tic=time.perf_counter()
            try:raw=next(iterator)
            except StopIteration:iterator=iter(train_loader);raw=next(iterator)
            model.train();batch=pre(raw)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):loss,_=model(batch)
            if not torch.isfinite(loss):raise ValueError("Nonfinite training loss")
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(trainable.values(),10.)
            if not torch.isfinite(norm) or norm.item()==0:raise ValueError("Invalid gradients")
            optimizer.step();scheduler.step()
            torch.cuda.synchronize()
            record={"step":step,"train_flow_mse":loss.item(),"grad_norm_before_clip":norm.item(),
                    "lr":optimizer.param_groups[0]["lr"],"seconds":time.perf_counter()-tic}
            if step==1:
                first_grad_norm=norm.item();first_step_seconds=record["seconds"]
                if torch.equal(tracked_before,tracked_param.detach().cpu()):raise ValueError("No parameter update")
                print(f"STEP 1 OK: loss={loss.item():.5f}, grad={norm.item():.3f}, peak={torch.cuda.max_memory_allocated()/2**20:.1f}MiB",flush=True)
            if step%args.eval_every==0 or step==args.steps:
                metric=validate(model,pre,val_loader)
                record["validation"]=metric
                if metric["fixed_noise_flow_mse"]<best:
                    best,best_step=metric["fixed_noise_flow_mse"],step
                    save_file({n:p.detach().cpu().contiguous() for n,p in trainable.items()},str(args.output/"best_trainable.safetensors"))
                print(f"STEP {step}: train={loss.item():.5f}, val={metric['fixed_noise_flow_mse']:.5f}, best={best_step}",flush=True)
            elif step%10==0:print(f"STEP {step}: train={loss.item():.5f}",flush=True)
            log.write(json.dumps(record)+"\n");log.flush()
    train_seconds=time.perf_counter()-train_started
    # Save final optimizer/training state separately; best checkpoint is for evaluation.
    torch.save({"step":args.steps,"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),
                "torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all()},args.output/"last_optimizer.pt")
    save_file({n:p.detach().cpu().contiguous() for n,p in trainable.items()},str(args.output/"last_trainable.safetensors"))
    saved=load_file(str(args.output/"best_trainable.safetensors"))
    if set(saved)!=set(trainable):raise ValueError("Trainable checkpoint key mismatch")
    with torch.no_grad():
        for n,p in trainable.items():p.copy_(saved[n].to(p.device))
    del saved
    after=validate(model,pre,val_loader,generate=True)
    if not np.isclose(after["fixed_noise_flow_mse"],best,rtol=2e-4,atol=1e-6):raise ValueError("Reload loss mismatch")
    frozen_equal=torch.equal(frozen_before,frozen_param.detach().cpu())
    if not frozen_equal:raise ValueError("Frozen VLM parameter changed")
    action_std=np.asarray(manifest["stats"]["action"]["std"])
    for metric in [before,after]:
        metric["generated_per_joint_rmse_dataset_units"]=(np.asarray(metric["generated_normalized_per_joint_rmse"])*action_std).tolist()
    report={"scope":"small-batch pretrained action-expert adaptation; offline episode-held-out validation only",
            "config":{"optimizer_steps":args.steps,"batch_size":1,"precision":"BF16 autocast; checkpoint native mixed BF16/FP32 parameters; Adam moments follow parameter dtype", "lr":args.lr,
                      "warmup_steps":10,"loss":"official flow matching","freeze_vlm":True,"chunk_size":50,"sampler_steps":10},
            "device":torch.cuda.get_device_name(0),"parameters":sum(p.numel() for p in model.parameters()),
            "trainable_parameters":sum(p.numel() for p in trainable.values()),"best_step":best_step,
            "trainable_tensor_dtypes":dict(Counter(str(p.dtype) for p in trainable.values())),
            "before":before,"after_best":after,"first_grad_norm":first_grad_norm,"first_step_seconds":first_step_seconds,
            "tracked_parameter":tracked_name,"tracked_parameter_changed":not torch.equal(tracked_before,tracked_param.detach().cpu()),
            "frozen_probe":frozen_name,"frozen_probe_unchanged":frozen_equal,
            "peak_allocated_mib":torch.cuda.max_memory_allocated()/2**20,"peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20,
            "training_and_periodic_validation_seconds":train_seconds,"total_seconds":time.perf_counter()-started,
            "best_checkpoint_sha256":sha256(args.output/"best_trainable.safetensors"),
            "base_model_sha256":sha256(ROOT/"models/smolvla_base/model.safetensors"),
            "checkpoint":"trainable parameters only; requires original pinned frozen base + data_protocol stats",
            "versions":{p:importlib.metadata.version(p) for p in ["torch","lerobot","transformers"]},
            "limitations":["20 validation anchors on 10 episodes; same single task", "base pretraining overlap unknown",
                            "no language generalization, robot execution or closed-loop success measured",
                            "optimizer state is final, not paired to best checkpoint; full sampler/RNG resume not implemented"]}
    (args.output/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    model.config.save_pretrained(args.output/"config")
    print("RESULT",json.dumps(report,indent=2),flush=True)


if __name__=="__main__":main()
