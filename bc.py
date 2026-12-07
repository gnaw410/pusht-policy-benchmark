"""Train a small single-frame visual behavior-cloning policy from random initialization.

Inputs: RGB observation and agent xy. Target: demonstrated target xy at the same step.
Only training episodes determine normalization; offline validation selects the checkpoint.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import time

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def split_indices(episode_ids: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray, dict]:
    episodes = np.unique(episode_ids)
    if len(episodes) < 2:
        raise ValueError("Need at least two episodes for an independent validation split")
    order = np.random.default_rng(seed).permutation(episodes)
    cutoff = max(1, min(len(order)-1, int(0.8 * len(order))))
    train_episodes, validation_episodes = np.sort(order[:cutoff]), np.sort(order[cutoff:])
    train = np.flatnonzero(np.isin(episode_ids, train_episodes))
    validation = np.flatnonzero(np.isin(episode_ids, validation_episodes))
    return train, validation, {"seed": seed, "train_episodes": train_episodes.tolist(), "validation_episodes": validation_episodes.tolist()}


def training_stats(state: np.ndarray, action: np.ndarray, indices: np.ndarray) -> dict:
    positions = state[indices]
    delta = action[indices] - positions
    return {"state_mean": positions.mean(0).tolist(), "state_std": positions.std(0).clip(1e-3).tolist(),
            "delta_mean": delta.mean(0).tolist(), "delta_std": delta.std(0).clip(1e-3).tolist()}


def prepare(root: Path, destination: Path) -> None:
    if (destination / "manifest.json").exists():
        raise FileExistsError(f"Cache already complete: {destination}; choose another directory to rebuild")
    destination.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    info = json.loads((root / "meta/info.json").read_text())
    data_paths = sorted(root.glob("data/**/*.parquet"))
    table = pa.concat_tables([pq.read_table(path) for path in data_paths]).sort_by("index")
    episode = table["episode_index"].to_numpy()
    state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    frame_index = table["frame_index"].to_numpy()
    timestamp = table["timestamp"].to_numpy()
    count = len(table)
    if count != info["total_frames"] or not np.array_equal(table["index"].to_numpy(), np.arange(count)):
        raise ValueError("Unexpected frame count or non-contiguous global index")
    if not (np.isfinite(state).all() and np.isfinite(action).all()):
        raise ValueError("Non-finite demonstration")
    train, validation, split = split_indices(episode)
    meta_paths = sorted(root.glob("meta/episodes/**/*.parquet"))
    metadata = pa.concat_tables([pq.read_table(path) for path in meta_paths]).sort_by("episode_index").to_pylist()
    images = np.lib.format.open_memmap(destination / "images.npy", mode="w+", dtype=np.uint8, shape=(count, 3, 96, 96))
    visited = np.zeros(count, dtype=bool)
    capture, active_video, next_frame = None, None, -1
    try:
        for number, meta in enumerate(metadata):
            start, end = meta["dataset_from_index"], meta["dataset_to_index"]
            length = meta["length"]
            if end-start != length or visited[start:end].any():
                raise ValueError("Overlapping or invalid episode offsets")
            if not np.all(episode[start:end] == meta["episode_index"]) or not np.array_equal(frame_index[start:end], np.arange(length)):
                raise ValueError("Episode/frame index mismatch")
            if not np.allclose(timestamp[start:end], np.arange(length)/info["fps"], atol=1e-3):
                raise ValueError("Unexpected per-episode timestamps")
            video_path = root / info["video_path"].format(video_key="observation.image", chunk_index=meta["videos/observation.image/chunk_index"], file_index=meta["videos/observation.image/file_index"])
            video_start = round(meta["videos/observation.image/from_timestamp"] * info["fps"])
            if active_video != video_path:
                if capture:
                    capture.release()
                capture = cv2.VideoCapture(str(video_path))
                active_video, next_frame = video_path, 0
                if not capture.isOpened() or abs(capture.get(cv2.CAP_PROP_FPS)-info["fps"]) > 1e-3:
                    raise ValueError(f"Cannot open video at expected FPS: {video_path}")
            if next_frame != video_start:
                capture.set(cv2.CAP_PROP_POS_FRAMES, video_start)
            for index in range(start, end):
                ok, bgr = capture.read()
                if not ok or bgr.shape != (96,96,3):
                    raise ValueError(f"Video decode failed at sample {index}")
                images[index] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).transpose(2,0,1)
            next_frame = video_start + length
            visited[start:end] = True
            if number % 40 == 0:
                print(f"decoded episodes {number+1}/{len(metadata)}", flush=True)
    finally:
        if capture:
            capture.release()
    if not visited.all():
        raise ValueError("Some dataset rows have no aligned video frame")
    images.flush()
    np.savez(destination / "arrays.npz", state=state, action=action, episode=episode, train=train, validation=validation)
    manifest = {"source": str(root.resolve()), "frames": count, "episodes": len(metadata), "fps": info["fps"],
                "train_frames": len(train), "validation_frames": len(validation), "split": split,
                "stats": training_stats(state, action, train), "decode_seconds": time.perf_counter()-started,
                "alignment": "episode metadata video timestamp + frame_index; RGB; state/action at identical dataset index",
                "info_sha256": sha256(root / "meta/info.json"),
                "parquet_sha256": {str(p.relative_to(root)): sha256(p) for p in data_paths},
                "images_sha256": sha256(destination / "images.npy")}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in manifest.items() if k not in ["split","stats","parquet_sha256"]}, indent=2), flush=True)


class SpatialFeatures(nn.Module):
    """Expected feature coordinates; preserves spatial position without a large flat MLP."""
    def __init__(self, height: int = 6, width: int = 6):
        super().__init__()
        yy, xx = torch.meshgrid(torch.linspace(-1,1,height), torch.linspace(-1,1,width), indexing="ij")
        self.register_buffer("xy", torch.stack([xx.flatten(),yy.flatten()],dim=-1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        probability = features.flatten(2).softmax(dim=-1)
        return (probability @ self.xy).flatten(1)


class VisualBC(nn.Module):
    def __init__(self, stats: dict):
        super().__init__()
        for name in ["state_mean","state_std","delta_mean","delta_std"]:
            self.register_buffer(name, torch.tensor(stats[name], dtype=torch.float32))
        self.encoder = nn.Sequential(
            nn.Conv2d(3,16,5,stride=2,padding=2), nn.ReLU(),
            nn.Conv2d(16,32,3,stride=2,padding=1), nn.ReLU(),
            nn.Conv2d(32,64,3,stride=2,padding=1), nn.ReLU(),
            nn.Conv2d(64,64,3,stride=2,padding=1), nn.ReLU(), SpatialFeatures(),
        )
        self.head = nn.Sequential(nn.Linear(130,256), nn.ReLU(), nn.Linear(256,128), nn.ReLU(), nn.Linear(128,2))

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        image = image.float()/255.0 * 2 - 1
        embedding = self.encoder(image)
        normalized_state = (state-self.state_mean)/self.state_std
        normalized_delta = self.head(torch.cat([embedding, normalized_state],dim=-1))
        return state + normalized_delta*self.delta_std + self.delta_mean


class FrameDataset(Dataset):
    def __init__(self, cache: Path, split: str):
        self.images = np.load(cache / "images.npy", mmap_mode="r")
        arrays = np.load(cache / "arrays.npz")
        self.state, self.action, self.indices = arrays["state"], arrays["action"], arrays[split]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        index = self.indices[item]
        return torch.from_numpy(self.images[index].copy()), torch.from_numpy(self.state[index]), torch.from_numpy(self.action[index])


@torch.inference_mode()
def validation_metrics(model: VisualBC, loader: DataLoader, device: str) -> tuple[float,float]:
    model.eval()
    squared, normalized, coordinates = 0.0, 0.0, 0
    for image, state, target in loader:
        image, state, target = image.to(device), state.to(device), target.to(device)
        error = model(image,state)-target
        squared += error.square().sum().item()
        normalized += (error/model.delta_std).square().sum().item()
        coordinates += target.numel()
    return normalized/coordinates, (squared/coordinates)**0.5


def train(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True,exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest = json.loads((args.cache / "manifest.json").read_text())
    device = args.device
    model = VisualBC(manifest["stats"]).to(device)
    parameter_count = sum(p.numel() for p in model.parameters())
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(FrameDataset(args.cache,"train"), batch_size=args.batch_size, shuffle=True, generator=generator, num_workers=0, pin_memory=device=="cuda")
    val_loader = DataLoader(FrameDataset(args.cache,"validation"), batch_size=args.batch_size, num_workers=0, pin_memory=device=="cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr/10)
    initial_val, initial_rmse = validation_metrics(model,val_loader,device)
    if device=="cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    best, best_epoch = float("inf"), 0
    print(f"parameters={parameter_count} train_frames={len(train_loader.dataset)} val_frames={len(val_loader.dataset)} initial_val_rmse_px={initial_rmse:.3f}",flush=True)
    with (args.output / "epochs.jsonl").open("x",encoding="utf-8") as log:
        for epoch in range(1,args.epochs+1):
            epoch_started = time.perf_counter()
            model.train()
            squared, normalized, coordinates = 0.0,0.0,0
            for image,state,target in train_loader:
                image,state,target=image.to(device,non_blocking=True),state.to(device,non_blocking=True),target.to(device,non_blocking=True)
                error=model(image,state)-target
                loss=(error/model.delta_std).square().mean()
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite training loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.0)
                optimizer.step()
                squared += error.detach().square().sum().item()
                normalized += loss.detach().item()*target.numel()
                coordinates += target.numel()
            val_loss,val_rmse=validation_metrics(model,val_loader,device)
            scheduler.step()
            record={"epoch":epoch,"train_loss":normalized/coordinates,"train_rmse_px":(squared/coordinates)**0.5,"validation_loss":val_loss,"validation_rmse_px":val_rmse,"seconds":time.perf_counter()-epoch_started}
            log.write(json.dumps(record)+"\n")
            log.flush()
            if val_loss < best:
                best,best_epoch = val_loss,epoch
                torch.save({"architecture":"single_frame_cnn_spatial_softmax_mlp_v1","state_dict":model.state_dict(),"stats":manifest["stats"],"epoch":epoch,"validation_loss":val_loss,"validation_rmse_px":val_rmse,"parameter_count":parameter_count,"source":"random initialization; no upstream pretrained weights"},args.output / "best.pt")
            print(f"epoch={epoch:03d} train_rmse={record['train_rmse_px']:.2f}px val_rmse={val_rmse:.2f}px seconds={record['seconds']:.2f} best_epoch={best_epoch}",flush=True)
    if device=="cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter()-started
    restored=torch.load(args.output / "best.pt",map_location=device,weights_only=True)
    model.load_state_dict(restored["state_dict"],strict=True)
    restored_loss,restored_rmse=validation_metrics(model,val_loader,device)
    if not np.isclose(restored_loss,best,rtol=1e-5):
        raise ValueError("Restored checkpoint differs from selected validation result")
    report={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"settings":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
            "architecture":"single-frame CNN + spatial softmax + state-conditioned MLP; predicts action delta then converts to target xy",
            "initialization":"random; all network parameters trainable", "parameter_count":parameter_count,
            "train_frames":len(train_loader.dataset),"validation_frames":len(val_loader.dataset),"split":manifest["split"],
            "normalization":"state and action-delta mean/std from training episodes only; image fixed /255, [-1,1]",
            "selection":"minimum offline validation normalized MSE; no simulation test seeds used",
            "initial_validation_rmse_px":initial_rmse,"best_epoch":best_epoch,"best_validation_loss":best,
            "best_validation_rmse_px":restored_rmse,"checkpoint_reload_verified":True,
            "training_seconds":elapsed,"peak_allocated_mb":torch.cuda.max_memory_allocated()/2**20 if device=="cuda" else 0,
            "torch":torch.__version__,"gpu":torch.cuda.get_device_name(0) if device=="cuda" else "CPU",
            "checkpoint_sha256":sha256(args.output / "best.pt"),"cache_manifest_sha256":sha256(args.cache / "manifest.json")}
    (args.output / "training.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k not in ["split","settings"]},indent=2),flush=True)


class BCPolicy:
    def __init__(self, checkpoint: Path, device: str = "cuda"):
        artifact=torch.load(checkpoint,map_location=device,weights_only=True)
        self.device=device
        self.policy=VisualBC(artifact["stats"]).to(device)
        self.policy.load_state_dict(artifact["state_dict"],strict=True)
        self.policy.eval()
        self.parameter_count=sum(p.numel() for p in self.policy.parameters())

    def reset(self) -> None:
        pass  # single-frame, stateless policy

    def needs_prediction(self) -> bool:
        return True

    @torch.inference_mode()
    def act(self, observation: dict) -> np.ndarray:
        image=torch.as_tensor(observation["pixels"],device=self.device).permute(2,0,1).unsqueeze(0)
        state=torch.as_tensor(observation["agent_pos"],dtype=torch.float32,device=self.device).unsqueeze(0)
        return self.policy(image,state)[0].clamp(0,512).cpu().numpy()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    p=commands.add_parser("prepare")
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--cache",type=Path,default=Path("cache/bc"))
    p=commands.add_parser("train")
    p.add_argument("--cache",type=Path,default=Path("cache/bc"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--epochs",type=int,default=40)
    p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--lr",type=float,default=0.001)
    p.add_argument("--seed",type=int,default=42)
    args=parser.parse_args()
    if args.command=="prepare":
        prepare(args.data,args.cache)
    else:
        if args.epochs<1 or args.batch_size<1 or args.lr<=0:
            parser.error("epochs/batch-size/lr must be positive")
        train(args)
