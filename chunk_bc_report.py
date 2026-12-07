"""Report the preregistered two-frame/action-chunk BC experiment."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from bc import sha256
from chunk_bc import ChunkVisualBC, SequenceDataset, metrics
from summarize import summarize_run


def paired(first: Path, second: Path, seeds: list[int]) -> tuple[list,list]:
    old=[json.loads(x) for x in (first/'episodes.jsonl').read_text().splitlines()]
    new=[json.loads(x) for x in (second/'episodes.jsonl').read_text().splitlines()]
    if [r['seed'] for r in old]!=seeds or [r['seed'] for r in new]!=seeds:
        raise ValueError('Evaluation seeds differ from preregistered protocol')
    initial=lambda rows:[(r['initial_agent_pos'],r['initial_block_pose']) for r in rows]
    if initial(old)!=initial(new):raise ValueError('Unpaired initial states')
    return old,new


def main() -> None:
    output=Path('outputs/chunk_bc_report')
    output.mkdir(parents=True,exist_ok=True)
    training=Path('outputs/chunk_bc_60epochs')
    t=json.loads((training/'training.json').read_text())
    baseline_training=json.loads(Path('outputs/bc_from_scratch_60epochs/training.json').read_text())
    protocol=json.loads(Path('outputs/chunk_bc_protocol.json').read_text())
    lock=json.loads(Path('outputs/chunk_bc_evaluation_lock.json').read_text())
    if sha256(Path('outputs/chunk_bc_protocol.json'))!=lock['protocol_sha256']:
        raise ValueError('Protocol changed after checkpoint lock')
    checkpoints={'single':Path('outputs/bc_from_scratch_60epochs/best.pt'),'chunk':training/'best.pt'}
    for name,path in checkpoints.items():
        if sha256(path)!=lock['checkpoint_sha256'][name]:raise ValueError('Checkpoint changed after evaluation lock')
    development=[Path('outputs/bc_dev_10'),Path('outputs/chunk_bc_dev_10')]
    final=[Path('outputs/bc_final_30'),Path('outputs/chunk_bc_final_30')]
    if set(protocol['development']['seeds'])&set(protocol['final']['seeds']):raise ValueError('Development/final overlap')
    dev_rows=paired(*development,protocol['development']['seeds'])
    final_rows=paired(*final,protocol['final']['seeds'])
    summaries=[summarize_run(p) for p in development+final]
    for p in development+final:
        run=json.loads((p/'run.json').read_text())
        name='chunk' if run['settings']['policy']=='chunk_bc' else 'single'
        if run['checkpoint_sha256']!=lock['checkpoint_sha256'][name]:raise ValueError('Wrong evaluated checkpoint')
        rows=[json.loads(x) for x in (p/'episodes.jsonl').read_text().splitlines()]
        stride=2 if name=='chunk' else 1
        for row in rows:
            trajectory=json.loads((p/f"seed_{row['seed']}_trajectory.json").read_text())
            flags=[r['new_chunk'] for r in trajectory]
            expected=[i%stride==0 for i in range(row['steps'])]
            if flags!=expected or sum(flags)!=len(row['chunk_ms']):
                raise ValueError('Action queue execution does not match protocol')
    torch.set_num_threads(4)
    artifact=torch.load(checkpoints['chunk'],map_location='cuda',weights_only=True)
    model=ChunkVisualBC(artifact['stats']).cuda()
    model.load_state_dict(artifact['state_dict'],strict=True)
    loader=DataLoader(SequenceDataset(Path(t['settings']['cache']),'validation'),batch_size=128,num_workers=0)
    reloaded=metrics(model,loader,'cuda')
    for key,value in reloaded.items():
        if not np.isclose(value,t['best_validation'][key],rtol=1e-5):raise ValueError('Offline checkpoint reproduction failed')
    old,new=summaries[-2:]
    improved=[a['seed'] for a,b in zip(*final_rows) if not a['success'] and b['success']]
    regressed=[a['seed'] for a,b in zip(*final_rows) if a['success'] and not b['success']]
    summary={'training':t,'protocol':protocol,'evaluation_lock':lock,'runs':summaries,'independent_validation':reloaded,
             'changed_success_seeds':{'failure_to_success':improved,'success_to_failure':regressed},
             'limitations':['combined observation-history and output-horizon changes, no individual ablation',
                            'one training initialization and only 30 final simulation seeds',
                            'checkpoint fixed by offline sequence validation; no successful performance guaranteed']}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    history=[json.loads(x) for x in (training/'epochs.jsonl').read_text().splitlines()]
    if len(history)!=60:raise ValueError('Incomplete training')
    lines=['# 两帧观测与8步动作预测 BC：固定配置实验','',
           '新旧模型都从随机初始化训练；不加载官方策略。新增两帧共享 CNN 特征与8步目标位置预测，每次执行2步后重新观察。', '',
           '## 协议与边界','',
           '- 延续164个训练episode / 42个验证episode；学习率0.001、权重衰减0.0001、训练60轮，与单帧基线相同；本轮未增加图像增强或调参搜索。',
           '- 历史不足时重复首帧；未来动作索引不跨episode，不足8步的补齐项从loss中排除。归一化仅用训练样本中的有效动作。',
           '- checkpoint只按离线验证的8步动作序列归一化MSE选择；开发种子2000–2009，最终种子3000–3029。两个权重在仿真前写入hash锁定文件。',
           '- 开发结果仅诊断，未据此更改模型或参数；原1000–1029种子不用于本轮选择。', '',
           '## 训练','',
           f"- 参数 {t['parameter_count']:,}；60轮含每轮验证耗时 {t['training_seconds']:.2f}s；峰值模型分配显存 {t['peak_allocated_mb']:.1f}MiB。",
           f"- 最佳epoch {t['best_epoch']}；验证8步有效动作每坐标RMSE {t['best_validation']['sequence_rmse_px']:.2f}px，第一步动作RMSE {t['best_validation']['first_action_rmse_px']:.2f}px。",
           f"- 原单帧模型第一步动作验证RMSE {baseline_training['best_validation_rmse_px']:.2f}px；8步序列RMSE不能直接与这个单步误差比较。", '',
           '## 开发与最终闭环','',
           '| 阶段 | 模型 | 成功次数 | 成功率（95% Wilson区间） | 平均最高覆盖率 | 平均动作选择ms | 平均动作块生成ms |',
           '|---|---|---|---|---|---|---|']
    for i,s in enumerate(summaries):
        low,high=s['success_95ci']
        lines.append(f"| {'开发' if i<2 else '最终'} | {'单帧单步' if i%2==0 else '两帧8步、执行2步'} | {s['successes']}/{s['episodes']} | {s['success_rate']:.1%}（{low:.1%}–{high:.1%}） | {s['mean_max_coverage']:.3f} | {s['mean_select_ms']:.3f} | {s['mean_chunk_ms']:.3f} |")
    lines += ['', '成功条件为coverage>0.95，每次最多300步；每阶段新旧模型的种子和初始状态逐条核对一致。推理计时CUDA同步、预热，不含环境步进/视频；平均动作选择包含新模型的缓存调用，生成动作块的延迟单独报告。', '',
              f"最终失败转成功种子：{improved}；成功转失败种子：{regressed}。",
              '两帧输入、输出序列长度、网络参数量及有效动作归一化都发生变化，因此这个组合实验不能证明某一改动单独有效。30次测试的区间较宽，不宣称稳定泛化提升或真机能力。', '',
              '本轮结论：没有改善任务完成率，最终平均最高覆盖率反而降低；不能将离线第一步误差下降写成控制效果提升。过拟合、MSE动作平均和闭环分布偏移是待检验因素，尚未定位唯一原因。', '',
              '## 图表','', '![图10：序列BC的训练与离线验证](training_curves.png)','',
              '![图11：新的开发与最终种子结果](closed_loop_comparison.png)','',
              '![图12：最终种子覆盖率轨迹](coverage_examples.png)','',
              '## 复现','',
              '训练：`python chunk_bc.py --output <新目录>`。评估：`python benchmark.py --policy chunk_bc --checkpoint <best.pt> --start-seed 3000 --episodes 30 --output <新目录>`。',
              '原始配置、权重、逐步轨迹、视频和核验记录保留。当前脚本chunk_bc_report.py对应本次固定路径；如更换实验目录，应相应修改报告输入。']
    (output/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    epochs=[r['epoch'] for r in history]
    axes[0].plot(epochs,[r['train_normalized_mse'] for r in history],label='Training')
    axes[0].plot(epochs,[r['normalized_mse'] for r in history],label='Episode validation')
    axes[0].axvline(t['best_epoch'],ls='--',color='black',label='Selected checkpoint')
    axes[0].set(xlabel='Epoch',ylabel='Masked normalized sequence MSE');axes[0].legend()
    axes[1].plot(epochs,[r['first_action_rmse_px'] for r in history],label='Validation first action')
    axes[1].axhline(baseline_training['best_validation_rmse_px'],ls='--',label='Fixed single-frame baseline')
    axes[1].set(xlabel='Epoch',ylabel='Per-coordinate first-action RMSE (px)');axes[1].legend()
    fig.tight_layout();fig.savefig(output/'training_curves.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,stage,values in zip(axes,['Development (10 paired seeds)','Final (30 paired seeds)'],[summaries[:2],summaries[2:]]):
        rates=[s['success_rate'] for s in values]
        lower=[max(0,s['success_rate']-s['success_95ci'][0]) for s in values]
        upper=[max(0,s['success_95ci'][1]-s['success_rate']) for s in values]
        ax.bar(['Single-frame','Two-frame chunk'],rates,yerr=[lower,upper],capsize=5)
        ax.set(title=stage,ylabel='Success rate (Wilson 95% CI)',ylim=(0,1))
    fig.tight_layout();fig.savefig(output/'closed_loop_comparison.png',dpi=160);plt.close(fig)
    examples=(improved+regressed+protocol['final']['seeds'])[:2]
    fig,axes=plt.subplots(2,1,figsize=(8,6))
    for ax,seed in zip(axes,examples):
        for directory,label in zip(final,['Single-frame','Two-frame chunk']):
            trajectory=json.loads((directory/f'seed_{seed}_trajectory.json').read_text())
            ax.plot([r['coverage'] for r in trajectory],label=label)
        ax.axhline(.95,color='black',ls='--');ax.set(title=f'Final seed {seed}',xlabel='Environment step',ylabel='Coverage',ylim=(0,1));ax.legend()
    fig.tight_layout();fig.savefig(output/'coverage_examples.png',dpi=160);plt.close(fig)
    print('\n'.join(lines),flush=True)


if __name__=='__main__':main()
