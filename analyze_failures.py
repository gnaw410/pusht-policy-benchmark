"""Inspect actual rollout failures and compare paired policy runs."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def analyze(runs: list[Path], output: Path) -> None:
    output.mkdir(parents=True,exist_ok=True)
    rows_by_run=[]
    for run in runs:
        rows=[json.loads(x) for x in (run/'episodes.jsonl').read_text().splitlines()]
        rows_by_run.append(rows)
    if any([x['seed'] for x in rows]!=[x['seed'] for x in rows_by_run[0]] for rows in rows_by_run):
        raise ValueError('Cannot compare unpaired runs')
    text=['# 失败与对照分析','',
          '下面仅依据本机 rollout 记录描述现象，不把观察到的相关性写成已证明的模型错误原因。','']
    for run,rows in zip(runs,rows_by_run):
        failures=[r for r in rows if not r['success']]
        text += [f'## {run.name}', '',f'失败 {len(failures)}/{len(rows)} 次。']
        for record in sorted(failures,key=lambda r:r['max_coverage'],reverse=True)[:3]:
            trajectory=json.loads((run/f"seed_{record['seed']}_trajectory.json").read_text())
            coverage=np.array([x['coverage'] for x in trajectory])
            text.append(f"- seed {record['seed']}：最高覆盖率 {coverage.max():.3f}，结束覆盖率 {coverage[-1]:.3f}，步数 {record['steps']}。")
        text.append('')
    for i in range(1,len(runs)):
        first,second=rows_by_run[0],rows_by_run[i]
        improved=[a['seed'] for a,b in zip(first,second) if not a['success'] and b['success']]
        regressed=[a['seed'] for a,b in zip(first,second) if a['success'] and not b['success']]
        text += [f'## {runs[i].name} 对比 {runs[0].name}', '',
                 f'失败转成功的种子：{improved}；成功转失败的种子：{regressed}。',
                 '相同初始条件不代表两种随机去噪过程完全相同；小样本成功率差异不作显著提升结论。','']
    chosen=[r['seed'] for r in rows_by_run[0] if not r['success']][:2]
    if not chosen:
        chosen=[rows_by_run[0][0]['seed']]
    fig,axes=plt.subplots(len(chosen),1,figsize=(8,3*len(chosen)),squeeze=False)
    for seed,ax in zip(chosen,axes[:,0]):
        for run in runs:
            trajectory=json.loads((run/f'seed_{seed}_trajectory.json').read_text())
            ax.plot([r['coverage'] for r in trajectory],label=run.name)
        ax.axhline(0.95,ls='--',color='black',label='success threshold')
        ax.set(title=f'Seed {seed}',xlabel='environment step',ylabel='target coverage',ylim=(0,1))
        ax.legend()
    fig.tight_layout()
    fig.savefig(output/'failure_coverage.png',dpi=160)
    plt.close(fig)
    (output/'FAILURE_ANALYSIS.md').write_text('\n'.join(text),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',nargs='+',type=Path)
    p.add_argument('--output',type=Path,default=Path('outputs/report'))
    args=p.parse_args()
    analyze(args.runs,args.output)
