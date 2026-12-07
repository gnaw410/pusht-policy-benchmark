"""Inspect local LeRobot v3 Parquet/video data without modifying the dataset."""
import argparse
import json
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq


def inspect(root: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    info = json.loads((root / "meta/info.json").read_text())
    tables = [pq.read_table(p) for p in sorted(root.glob("data/**/*.parquet"))]
    import pyarrow as pa
    table = pa.concat_tables(tables)
    episode = table["episode_index"].to_numpy()
    state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    assert len(table) == info["total_frames"]
    assert len(np.unique(episode)) == info["total_episodes"]
    assert np.isfinite(state).all() and np.isfinite(action).all()
    episodes = sorted(np.unique(episode).tolist())
    # Explicit episode-based split for future local training; not a claim about upstream pretraining.
    rng = np.random.default_rng(42)
    shuffled = rng.permutation(episodes)
    cutoff = int(len(episodes) * 0.8)
    splits = {"train_episodes": sorted(shuffled[:cutoff].tolist()), "validation_episodes": sorted(shuffled[cutoff:].tolist())}
    summary = {
        "root": str(root), "format": info["codebase_version"], "total_frames": len(table),
        "total_episodes": len(episodes), "fps": info["fps"],
        "state_shape": list(state.shape), "action_shape": list(action.shape),
        "action_min": action.min(0).tolist(), "action_max": action.max(0).tolist(),
        "split_note": "Only a proposed split for new experiments; official checkpoint may have seen all these episodes.",
        **splits,
    }
    (output / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    mask = episode == 0
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(state[mask, 0], state[mask, 1], label="agent position")
    ax[0].plot(action[mask, 0], action[mask, 1], alpha=0.6, label="action target")
    ax[0].set(xlabel="x", ylabel="y", title="Demonstration episode 0")
    ax[0].legend()
    ax[1].plot(action[mask] - state[mask])
    ax[1].set(xlabel="frame", ylabel="target minus current position", title="Action is a target position")
    fig.tight_layout()
    fig.savefig(output / "demonstration_trajectory.png", dpi=160)
    plt.close(fig)
    video = next(root.glob("videos/**/*.mp4"))
    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Cannot decode dataset video: {video}")
    cv2.imwrite(str(output / "demonstration_frame.png"), frame)
    print(json.dumps({k: v for k, v in summary.items() if 'episodes' not in k}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/data"))
    args = parser.parse_args()
    inspect(args.data, args.output)
