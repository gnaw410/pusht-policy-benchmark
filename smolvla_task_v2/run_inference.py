"""Real SO100 observation -> official pretrained SmolVLA -> action chunk.

This is an offline runtime verification, not a physical robot task evaluation.
"""
import argparse
from contextlib import nullcontext
import importlib.metadata
import json
import os
from pathlib import Path
import statistics
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from safetensors.torch import load_file
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

ROOT = Path(__file__).resolve().parent
CAMERAS = {"top": "camera1", "wrist": "camera2"}


def read_sample(episode_index: int, frame_index: int, output: Path) -> tuple[dict, np.ndarray, dict]:
    data_root = ROOT / "data/so100"
    episodes = pq.read_table(data_root / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    episode = next(row for row in episodes if row["episode_index"] == episode_index)
    rows = pq.read_table(data_root / "data/chunk-000/file-000.parquet").to_pylist()
    rows = [r for r in rows if r["episode_index"] == episode_index]
    position = next(i for i, row in enumerate(rows) if row["frame_index"] == frame_index)
    if position + 50 > len(rows):
        raise ValueError("Choose a frame with at least 50 remaining actions in the same episode")
    row = rows[position]
    task = episode["tasks"][0]
    batch = {"observation.state": torch.tensor(row["observation.state"], dtype=torch.float32), "task": task}
    provenance = {"episode_index": episode_index, "frame_index": frame_index, "timestamp": row["timestamp"], "task": task, "cameras": {}}
    for name, model_name in CAMERAS.items():
        key = f"observation.images.{name}"
        chunk, file = episode[f"videos/{key}/chunk_index"], episode[f"videos/{key}/file_index"]
        path = data_root / f"videos/{key}/chunk-{chunk:03d}/file-{file:03d}.mp4"
        timestamp = episode[f"videos/{key}/from_timestamp"] + float(row["timestamp"])
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")
        capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
        ok, bgr = capture.read()
        decoded_timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
        capture.release()
        if not ok:
            raise RuntimeError(f"Cannot decode {name} at {timestamp}s")
        if abs(decoded_timestamp - timestamp) > 1 / 30 + 0.002:
            raise ValueError(f"Video alignment failed: {decoded_timestamp} vs {timestamp}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        Image.fromarray(rgb).save(output / f"input_{name}.png")
        batch[f"observation.images.{model_name}"] = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255
        provenance["cameras"][name] = {"model_key": model_name, "requested_timestamp": timestamp, "decoded_timestamp": decoded_timestamp, "shape_hwc": list(rgb.shape)}
    actions = np.asarray([r["action"] for r in rows[position:position + 50]], dtype=np.float32)
    return batch, actions, provenance


def load_policy() -> SmolVLAPolicy:
    config = SmolVLAConfig.from_pretrained(ROOT / "models/smolvla_base", local_files_only=True)
    # Full policy checkpoint already contains the VLM; avoid downloading it twice.
    config.load_vlm_weights = False
    config.vlm_model_name = str(ROOT / "models/backbone")
    config.device = "cuda"
    return SmolVLAPolicy.from_pretrained(ROOT / "models/smolvla_base", config=config, strict=True, local_files_only=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frame", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--steps", type=int, default=10, help="Flow-matching Euler integration steps")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--output", type=Path, default=ROOT / "results/bf16")
    parser.add_argument("--finetuned", type=Path, help="Local fine-tuning run directory; loads best trainable weights and training-only statistics")
    args = parser.parse_args()
    if args.repeats < 1 or args.steps < 1:
        parser.error("--repeats and --steps must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch installation and GPU are required")
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    raw_batch, demonstration, provenance = read_sample(args.episode, args.frame, args.output)
    policy = load_policy()
    if args.finetuned:
        artifact = load_file(str(args.finetuned / "best_trainable.safetensors"))
        parameters = {name: p for name, p in policy.named_parameters() if p.requires_grad}
        if set(artifact) != set(parameters):
            raise ValueError("Fine-tuned parameter names differ from the official architecture")
        with torch.no_grad():
            for name, parameter in parameters.items():
                if artifact[name].shape != parameter.shape:
                    raise ValueError(f"Fine-tuned shape mismatch: {name}")
                parameter.copy_(artifact[name].to(parameter.device))
        del artifact
    # Keep the official architecture and weights; only vary inference integration steps.
    policy.config.num_steps = args.steps
    policy.model.config.num_steps = args.steps
    stats = json.loads((ROOT / "data/so100/meta/stats.json").read_text(encoding="utf-8"))
    if args.finetuned:
        stats = json.loads((args.finetuned / "data_protocol.json").read_text(encoding="utf-8"))["stats"]
    # Explicit target-data statistics: base checkpoint is NOT fine-tuned on this setup.
    preprocessor, postprocessor = make_smolvla_pre_post_processors(policy.config, stats)
    batch = preprocessor(raw_batch)
    print("Processed inputs:", {key: list(value.shape) for key, value in batch.items() if isinstance(value, torch.Tensor)}, flush=True)
    precision = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if args.precision == "bf16" else nullcontext
    with torch.inference_mode(), precision():
        warmup = policy.predict_action_chunk(dict(batch))
        torch.cuda.synchronize()
        if warmup.shape != (1, 50, 6) or not torch.isfinite(warmup).all():
            raise ValueError("Invalid action output")
        torch.cuda.reset_peak_memory_stats()
        times = []
        for index in range(args.repeats):
            torch.cuda.synchronize()
            start = time.perf_counter()
            # Direct chunk prediction avoids reporting cached action queue latency.
            prediction = policy.predict_action_chunk(dict(batch))
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
            if not torch.isfinite(prediction).all():
                raise ValueError("Nonfinite prediction")
            print(f"Run {index + 1}: {times[-1]:.1f} ms/chunk", flush=True)
    normalized = prediction.float().cpu().numpy()
    physical = postprocessor(prediction.float()).cpu().numpy()
    np.savez(args.output / "actions.npz", prediction_normalized=normalized, prediction_dataset_units=physical, demonstration_dataset_units=demonstration, observation_state=raw_batch["observation.state"].numpy())
    report = {
        "scope": "Offline action generation on one real SO100 observation; no robot execution or task success rate",
        "finetuned_run": str(args.finetuned.resolve()) if args.finetuned else None,
        "device": torch.cuda.get_device_name(0),
        "total_vram_mib": torch.cuda.get_device_properties(0).total_memory / 2**20,
        "versions": {p: importlib.metadata.version(p) for p in ["torch", "torchvision", "lerobot", "transformers", "accelerate", "safetensors"]},
        "parameters": sum(p.numel() for p in policy.parameters()),
        "configured_trainable_parameters": sum(p.numel() for p in policy.parameters() if p.requires_grad),
        "strict_checkpoint_loading": True,
        "precision": args.precision,
        "normalization": "training episodes only" if args.finetuned else "full official SO100 dataset; runtime-only baseline",
        "sampler_steps": args.steps,
        "output_shape": list(prediction.shape),
        "all_finite": bool(torch.isfinite(prediction).all()),
        "warmup_runs": 1,
        "timing_scope": "CUDA-synchronized predict_action_chunk; input decode/tokenization and postprocessing excluded",
        "latency_ms": times,
        "mean_latency_ms": statistics.mean(times),
        "median_latency_ms": statistics.median(times),
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "input": provenance,
    }
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
