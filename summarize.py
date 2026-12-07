"""Aggregate episode evidence; report uncertainty and preserve experimental scope."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def wilson_interval(successes: int, count: int) -> list[float]:
    if count < 1 or not 0 <= successes <= count:
        raise ValueError("Invalid success/count values")
    z = 1.959963984540054
    p = successes / count
    denominator = 1 + z*z/count
    center = (p + z*z/(2*count)) / denominator
    half = z * math.sqrt(p*(1-p)/count + z*z/(4*count*count)) / denominator
    return [max(0.0, center-half), min(1.0, center+half)]


def summarize_run(directory: Path) -> dict:
    config = json.loads((directory / "run.json").read_text())
    rows = [json.loads(line) for line in (directory / "episodes.jsonl").read_text().splitlines() if line.strip()]
    seeds = [row["seed"] for row in rows]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate evaluation seeds")
    if len(rows) != config["settings"]["episodes"]:
        raise ValueError(f"Incomplete experiment: {directory}")
    latencies = np.array([value for row in rows for value in row["select_ms"]])
    chunks = np.array([value for row in rows for value in row["chunk_ms"]])
    successes = sum(row["success"] for row in rows)
    return {
        "run": directory.name, "episodes": len(rows), "successes": successes,
        "success_rate": successes / len(rows), "success_95ci": wilson_interval(successes,len(rows)),
        "mean_max_coverage": float(np.mean([r["max_coverage"] for r in rows])),
        "mean_steps": float(np.mean([r["steps"] for r in rows])),
        "mean_select_ms": float(latencies.mean()), "p95_select_ms": float(np.percentile(latencies,95)),
        "mean_chunk_ms": float(chunks.mean()) if len(chunks) else None,
        "p95_chunk_ms": float(np.percentile(chunks,95)) if len(chunks) else None,
        "peak_allocated_mb": max(r["peak_allocated_mb"] for r in rows),
        "evaluation_wall_seconds": sum(r["wall_seconds"] for r in rows),
        "denoise_steps": config["settings"]["denoise_steps"] if config["settings"]["policy"] == "diffusion" else None,
        "gpu": config["gpu"], "seeds": seeds,
    }


def build_report(runs: list[Path], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    summaries = [summarize_run(path) for path in runs]
    if any(s["seeds"] != summaries[0]["seeds"] for s in summaries):
        raise ValueError("Paired comparison requires identical ordered seeds")
    # Verify environment initial conditions actually match, not just the seed labels.
    initial = []
    for directory in runs:
        rows = [json.loads(line) for line in (directory / "episodes.jsonl").read_text().splitlines() if line.strip()]
        initial.append([(r["initial_agent_pos"], r["initial_block_pose"]) for r in rows])
    if any(states != initial[0] for states in initial[1:]):
        raise ValueError("Initial environment states differ between runs")
    (output / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    with (output / "summary.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        fields = [k for k in summaries[0] if k not in ["seeds", "success_95ci"]]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)
    lines = ["# PushT 本机评估结果", "", "使用官方预训练策略；没有将上游模型训练计作本项目成果。", "",
             "成功条件：环境返回 is_success=True，即覆盖率严格大于 0.95。每组相同初始种子与状态，单次 episode 最多 300 步。", "",
             "| 实验 | 成功数/次数 | 成功率（95% Wilson 区间） | 平均最大覆盖率 | 动作块生成 ms | 平均动作选择 ms | 峰值模型分配显存 MiB |",
             "|---|---|---|---|---|---|---|"]
    for s in summaries:
        low, high = s["success_95ci"]
        chunk = f"{s['mean_chunk_ms']:.1f}" if s["mean_chunk_ms"] is not None else "—"
        lines.append(f"| {s['run']} | {s['successes']}/{s['episodes']} | {s['success_rate']:.1%} ({low:.1%}–{high:.1%}) | {s['mean_max_coverage']:.3f} | {chunk} | {s['mean_select_ms']:.2f} | {s['peak_allocated_mb']:.0f} |")
    lines += ["", "计时：CUDA synchronize 前后测量，排除环境步进、视频编码和模型加载；预热后测量。动作选择包含队列取出开销；动作块生成只统计真正运行去噪的调用。", "",
              "显存为 torch.cuda.max_memory_allocated，不是 nvidia-smi 的总占用。样本较小，置信区间宽；不能把成功率波动称为可靠提升。", "",
              "官方训练数据已被预训练策略使用；本项目数据划分不证明该 checkpoint 对验证示范未见过。仿真结果不代表真机泛化。"]
    (output / "RESULTS.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    fig, axes = plt.subplots(1,2,figsize=(10,4))
    names = [s["run"] for s in summaries]
    axes[0].bar(names,[s["success_rate"] for s in summaries])
    axes[0].set(ylabel="Task success rate",ylim=(0,1),title="Same initial conditions")
    axes[1].bar(names,[s["mean_chunk_ms"] or 0 for s in summaries])
    axes[1].set(ylabel="Synchronized ms / action chunk",title="Policy inference cost")
    fig.tight_layout()
    fig.savefig(output / "comparison.png",dpi=160)
    plt.close(fig)
    print("\n".join(lines),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",nargs="+",type=Path)
    parser.add_argument("--output",type=Path,default=Path("outputs/report"))
    args=parser.parse_args()
    build_report(args.runs,args.output)
