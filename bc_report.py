"""Report the completed from-scratch BC experiment independently of pretrained runs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from bc import BCPolicy, FrameDataset, sha256
from summarize import summarize_run


@torch.inference_mode()
def diagnostics(checkpoint: Path, cache: Path, device: str) -> dict:
    torch.set_num_threads(4)
    adapter = BCPolicy(checkpoint,device)
    loader=DataLoader(FrameDataset(cache,"validation"),batch_size=128,num_workers=0)
    rng=torch.Generator().manual_seed(123)
    original,shuffled,constant,count = 0.,0.,0.,0
    for image,state,action in loader:
        perm=torch.randperm(len(image),generator=rng)
        image,state,action=image.to(device),state.to(device),action.to(device)
        original += (adapter.policy(image,state)-action).square().sum().item()
        shuffled += (adapter.policy(image[perm.to(device)],state)-action).square().sum().item()
        constant += (state+adapter.policy.delta_mean-action).square().sum().item()
        count += action.numel()
    return {"validation_rmse_px":(original/count)**0.5,"shuffled_images_validation_rmse_px":(shuffled/count)**0.5,
            "training_mean_delta_baseline_rmse_px":(constant/count)**0.5,
            "note":"Shuffling validation images within batches keeps states/labels fixed; diagnostic only, not used for checkpoint selection."}


def report(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True,exist_ok=True)
    training=json.loads((args.training / "training.json").read_text())
    checkpoint=args.training / "best.pt"
    if sha256(checkpoint)!=training["checkpoint_sha256"]:
        raise ValueError("Training checkpoint hash mismatch")
    manifest=json.loads((args.cache / "manifest.json").read_text())
    (args.output / "cache_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    evaluation=summarize_run(args.evaluation)
    run=json.loads((args.evaluation / "run.json").read_text())
    if run["checkpoint_sha256"]!=training["checkpoint_sha256"]:
        raise ValueError("Evaluation used a different checkpoint")
    diag=diagnostics(checkpoint,args.cache,args.device)
    if not np.isclose(diag["validation_rmse_px"],training["best_validation_rmse_px"],rtol=1e-5):
        raise ValueError("Independent validation does not reproduce selected checkpoint")
    history=[json.loads(x) for x in (args.training / "epochs.jsonl").read_text().splitlines()]
    if len(history)!=training["settings"]["epochs"]:
        raise ValueError("Incomplete training log")
    comparison=[]
    original=json.loads(Path("outputs/report/summary.json").read_text())
    for other in original:
        path=Path("outputs") / other["run"]
        rows=[json.loads(x) for x in (path / "episodes.jsonl").read_text().splitlines()]
        bc_rows=[json.loads(x) for x in (args.evaluation / "episodes.jsonl").read_text().splitlines()]
        if [(r['seed'],r['initial_agent_pos'],r['initial_block_pose']) for r in rows] != [(r['seed'],r['initial_agent_pos'],r['initial_block_pose']) for r in bc_rows]:
            raise ValueError("Baseline initial conditions differ")
        comparison.append(other)
    summary={"training":training,"data_preparation_seconds":manifest["decode_seconds"],"evaluation":evaluation,"diagnostics":diag,
             "limitations":["One training initialization; 30 simulation seeds; no guarantee of real robot transfer",
                            "Single-frame/single-action BC vs two-frame/action-chunk pretrained Diffusion Policy; different architectures/data/budgets",
                            "Validation MSE selected checkpoint; simulation test not used for model selection"]}
    (args.output / "summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    e=evaluation
    low,high=e["success_95ci"]
    lines=["# 轻量视觉行为克隆：从零训练结果", "",
           "本次训练 CNN＋MLP 的全部参数；随机初始化，无预训练视觉或策略权重。代码由 Codex 辅助实现。", "",
           "## 数据与训练", "",
           f"- 数据：{manifest['episodes']} episodes、{manifest['frames']:,} 帧，RGB 96×96。按完整 episode 分为 {len(training['split']['train_episodes'])} 段训练 / {len(training['split']['validation_episodes'])} 段验证。",
           f"- 训练 {training['train_frames']:,} 帧，验证 {training['validation_frames']:,} 帧；state/action-delta 统计仅用训练数据。",
           f"- 模型：{training['parameter_count']:,} 参数，单帧 CNN＋空间特征坐标＋位置条件 MLP，预测动作增量后还原为 xy 目标位置。",
           f"- 训练 {training['settings']['epochs']} 轮，最佳 checkpoint 为第 {training['best_epoch']} 轮（按离线归一化 MSE 选择）。",
           f"- 数据解码缓存 {manifest['decode_seconds']:.2f}s；训练与每轮验证共 {training['training_seconds']:.2f}s，不含环境/代码安装和初始验证。",
           f"- GPU：{training['gpu']}；训练峰值模型分配显存 {training['peak_allocated_mb']:.1f}MiB。",
           f"- 初始验证坐标 RMSE {training['initial_validation_rmse_px']:.2f}px → 最佳模型 {training['best_validation_rmse_px']:.2f}px。每坐标 RMSE，不是二维距离的平均值。",
           "", "## 闭环执行", "",
           f"- 与既有基线相同的 {e['episodes']} 个种子与初始状态，每次最多 300 步，覆盖率 >0.95 才算成功。",
           f"- 成功 {e['successes']}/{e['episodes']}（{e['success_rate']:.1%}，Wilson 95% 区间 {low:.1%}–{high:.1%}）。",
           f"- 平均最高覆盖率 {e['mean_max_coverage']:.3f}；平均动作选择 {e['mean_select_ms']:.3f}ms，P95 {e['p95_select_ms']:.3f}ms。BC 每一步都重新预测，无动作缓存。",
           f"- 仿真执行记录耗时合计 {e['evaluation_wall_seconds']:.2f}s；峰值模型分配显存 {e['peak_allocated_mb']:.1f}MiB。计时预热并同步 CUDA，不含环境步进/视频编码。",
           "", "| 方法 | 模型来源 | 成功次数 | 平均最高覆盖率 | 平均动作选择 ms |", "|---|---|---|---|---|"]
    for s in comparison+[e]:
        source="随机动作" if s["run"]=="random_30" else "本地从零训练" if s["run"]==e["run"] else "官方预训练"
        lines.append(f"| {s['run']} | {source} | {s['successes']}/{s['episodes']} | {s['mean_max_coverage']:.3f} | {s['mean_select_ms']:.3f} |")
    lines += ["", "这些结果来自同一初始条件，但输入历史、模型规模、训练量及动作执行机制不同，不能据此把结果差异全部归因于扩散与行为克隆算法。", "",
              "## 离线诊断", "",
              f"- 仅用训练集平均动作增量：验证 RMSE {diag['training_mean_delta_baseline_rmse_px']:.2f}px。",
              f"- 将验证 batch 内图像打乱、状态和标签保持不动：RMSE {diag['shuffled_images_validation_rmse_px']:.2f}px（正常 {diag['validation_rmse_px']:.2f}px）。",
              "- 图像打乱仅用于检查视觉输入敏感性，不用于训练或 checkpoint 选择；单帧 MSE 回归可能平均多种有效动作，闭环执行偏离示范后还会产生误差累积。", "",
              "## 结果解释", "",
              "训练集误差持续下降而验证误差不再改善，显示过拟合。离线动作预测误差不能替代闭环任务成功率。当前结果是可复现的最小基线，不是高成功率策略。", "",
              "![图8：从零训练的训练/验证误差](training_curves.png)", "",
              "![图9：同初始条件的闭环结果](closed_loop_comparison.png)", "",
              "复现：先运行 bc.py prepare，再按 training.json 中的参数运行 bc.py train，最后 benchmark.py --policy bc --checkpoint <best.pt>。数据缓存位于 cache/，不放入交付压缩包。"]
    (args.output / "RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    fig,ax=plt.subplots(figsize=(8,4))
    epochs=[x['epoch'] for x in history]
    ax.plot(epochs,[x['train_rmse_px'] for x in history],label='Training')
    ax.plot(epochs,[x['validation_rmse_px'] for x in history],label='Episode-held-out validation')
    ax.axvline(training['best_epoch'],ls='--',color='black',label='Selected checkpoint')
    ax.set(xlabel='Epoch',ylabel='Per-coordinate target RMSE (px)',title='From-scratch visual behavior cloning')
    ax.legend();fig.tight_layout();fig.savefig(args.output/'training_curves.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    all_s=comparison+[e]
    names=['Random','DP100','DP20','Visual BC']
    axes[0].bar(names,[x['success_rate'] for x in all_s])
    axes[0].set(ylim=(0,1),ylabel='Success rate',title='30 paired initial conditions')
    axes[1].bar(names,[x['mean_max_coverage'] for x in all_s])
    axes[1].set(ylim=(0,1),ylabel='Mean max coverage',title='Different models and training budgets')
    fig.tight_layout();fig.savefig(args.output/'closed_loop_comparison.png',dpi=160);plt.close(fig)
    print('\n'.join(lines),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training',type=Path,default=Path('outputs/bc_from_scratch_60epochs'))
    p.add_argument('--evaluation',type=Path,default=Path('outputs/bc_singleframe_30'))
    p.add_argument('--cache',type=Path,default=Path('cache/bc'))
    p.add_argument('--output',type=Path,default=Path('outputs/bc_report'))
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    report(p.parse_args())
