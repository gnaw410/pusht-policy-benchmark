"""Seeded closed-loop PushT evaluation with per-episode evidence and videos."""
import argparse
import hashlib
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import time

import gymnasium as gym
import gym_pusht  # noqa: F401 - register environment
import imageio.v2 as imageio
import numpy as np
import torch



def evaluate(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    results_path = args.output / "episodes.jsonl"
    if results_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing experiment: {args.output}")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    environment = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else "CPU",
        "packages": {p: importlib.metadata.version(p) for p in ["lerobot", "diffusers", "gym-pusht", "gymnasium", "numpy"]},
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "model_source": json.loads((args.model / "source.json").read_text()) if args.policy == "diffusion" else None,
        "success_definition": "gym-pusht info.is_success; coverage > 0.95",
        "timing_definition": "synchronized GPU action selection, excluding env.step/render/video; chunk time only when new actions predicted",
    }
    (args.output / "run.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    if args.policy == "diffusion":
        from policy_adapter import PushTPolicy
        agent = PushTPolicy(args.model, args.device, args.denoise_steps)
    elif args.policy == "bc":
        from bc import BCPolicy
        agent = BCPolicy(args.checkpoint, args.device)
        with args.checkpoint.open("rb") as handle:
            environment["checkpoint_sha256"] = hashlib.file_digest(handle,"sha256").hexdigest()
        environment["policy_source"] = "locally trained single-frame visual BC, random initialization"
    elif args.policy == "chunk_bc":
        from chunk_bc import ChunkBCPolicy
        agent = ChunkBCPolicy(args.checkpoint, args.device)
        with args.checkpoint.open("rb") as handle:
            environment["checkpoint_sha256"] = hashlib.file_digest(handle,"sha256").hexdigest()
        environment["policy_source"] = "locally trained two-frame eight-action BC, execute two actions, random initialization"
        environment["observation_history"] = 2
        environment["action_horizon"] = 8
        environment["execute_steps"] = agent.execute_steps
    else:
        agent = None
    if args.head:
        if args.policy != "diffusion":
            raise ValueError("--head requires diffusion policy")
        agent.policy.diffusion.unet.final_conv[-1].load_state_dict(torch.load(args.head, map_location=args.device, weights_only=True), strict=True)
        with args.head.open("rb") as handle:
            environment["head_sha256"] = hashlib.file_digest(handle,"sha256").hexdigest()
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array", max_episode_steps=args.max_steps)
    if agent:
        obs, _ = env.reset(seed=999999)
        for _ in range(2):
            agent.reset()
            agent.act(obs)
        agent.reset()
        if args.device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
    environment["parameter_count"] = agent.parameter_count if agent else 0
    (args.output / "run.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    try:
        for episode in range(args.episodes):
            seed = args.start_seed + episode
            torch.manual_seed(seed)
            np.random.seed(seed)
            obs, initial_info = env.reset(seed=seed)
            env.action_space.seed(seed)
            if agent:
                agent.reset()
            writer = imageio.get_writer(str(args.output / f"seed_{seed}.mp4"), fps=10, macro_block_size=8) if episode < args.videos else None
            latencies, chunks, trajectory = [], [], []
            max_coverage = max_reward = 0.0
            success = False
            started = time.perf_counter()
            try:
                for step in range(args.max_steps):
                    predict_chunk = agent.needs_prediction() if agent else False
                    if args.device == "cuda" and agent:
                        torch.cuda.synchronize()
                    tic = time.perf_counter()
                    action = agent.act(obs) if agent else env.action_space.sample()
                    if args.device == "cuda" and agent:
                        torch.cuda.synchronize()
                    latency = (time.perf_counter() - tic) * 1000
                    latencies.append(latency)
                    if predict_chunk:
                        chunks.append(latency)
                    if not np.isfinite(action).all():
                        raise ValueError("Non-finite action")
                    obs, reward, terminated, truncated, info = env.step(action)
                    coverage = float(info["coverage"])
                    max_coverage = max(max_coverage, coverage)
                    max_reward = max(max_reward, float(reward))
                    success = success or bool(info["is_success"])
                    trajectory.append({"step": step, "action": action.tolist(), "coverage": coverage, "select_ms": latency, "new_chunk": predict_chunk})
                    if writer:
                        writer.append_data(env.render())
                    if terminated or truncated:
                        break
            finally:
                if writer:
                    writer.close()
            record = {
                "seed": seed, "success": success, "steps": step + 1,
                "max_coverage": max_coverage, "max_reward": max_reward,
                "wall_seconds": time.perf_counter() - started,
                "select_ms": latencies, "chunk_ms": chunks,
                "peak_allocated_mb": torch.cuda.max_memory_allocated() / 2**20 if agent and args.device == "cuda" else 0,
                "initial_agent_pos": np.asarray(initial_info["pos_agent"]).tolist(),
                "initial_block_pose": np.asarray(initial_info["block_pose"]).tolist(),
            }
            (args.output / f"seed_{seed}_trajectory.json").write_text(json.dumps(trajectory), encoding="utf-8")
            with results_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            print(f"seed={seed} success={success} steps={step+1} coverage={max_coverage:.3f} wall={record['wall_seconds']:.1f}s", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/diffusion_pusht"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", choices=["diffusion", "random", "bc", "chunk_bc"], default="diffusion")
    parser.add_argument("--checkpoint", type=Path, help="Trained BC checkpoint (required for --policy bc)")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--denoise-steps", type=int, default=100)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--start-seed", type=int, default=1000)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--videos", type=int, default=2)
    parser.add_argument("--head", type=Path, help="Optional adapted action head; report separately from official checkpoint")
    arguments = parser.parse_args()
    if arguments.episodes < 1 or arguments.max_steps < 1 or not 1 <= arguments.denoise_steps <= 100:
        parser.error("episodes/max-steps must be positive; denoise-steps must be in [1, 100]")
    if arguments.policy in ("bc", "chunk_bc") and arguments.checkpoint is None:
        parser.error("BC policies require --checkpoint")
    evaluate(arguments)
