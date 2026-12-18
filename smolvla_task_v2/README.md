# SmolVLA SO100 Task v2

这是 SmolVLA 在 MuJoCo SO100 仿真中的一个独立简化任务版本。任务要求机器人把红色方块抬起并放入蓝色托盘，**不要求最后张开夹爪释放物体**。

## 实验结果

在20个未参与训练的初始条件上，所有方法使用相同初始状态和评测协议：

| 方法 | 成功率 | 95% Wilson 区间 |
|---|---:|---:|
| 官方基座模型 | 0/20（0%） | 0%–16.1% |
| Adapted v2 | **11/20（55%）** | 34.2%–74.2% |
| Adapted v3 | 6/20（30%） | 14.5%–51.9% |
| 特权状态专家 | 20/20（100%） | 83.9%–100% |

成功条件为：物体曾抬高到 0.065m 以上，中心进入托盘 XY 范围，物体高度在指定区间内，速度低于 0.035m/s 并连续稳定15帧。释放条件被明确移除。

这是一项**新任务协议**。它与原 v1 的完整释放任务不能直接比较，结果也不代表真实 SO100 机械臂成功率。

## 内容

- `simulation/so100_env.py`：SO100 MuJoCo 场景、物理状态和 v2 成功判定。
- `simulation/evaluate_closed_loop.py`：固定初始条件的闭环评测脚本。
- `simulation/train_sim.py`、`simulation/expert_probe.py`：匹配仿真数据训练和特权专家参考代码。
- `run_inference.py`、`finetune.py`：仿真脚本依赖的模型加载、权重校验与训练辅助函数。
- `download_assets.py`、`requirements.txt`：固定版本公开资产下载脚本和直接依赖。
- `protocol_task_v2.json`：冻结的任务、数据划分、评测种子和模型选择规则。
- `results/closed_loop_task_v2_final/metrics.json`：最终汇总指标。
- `results/closed_loop_task_v2_final/protocol.json`：运行时协议、权重哈希和评测边界。
- `results/closed_loop_task_v2_final/*_trajectory.json`：逐步闭环轨迹。
- `results/closed_loop_task_v2_final/*/seed_3000.mp4`：每个方法的代表性回放。

## 边界

仓库不包含 SmolVLA 模型权重、原始训练数据、缓存和完整训练 checkpoint。它们体积较大且需要从公开来源单独下载。当前结果能够复核协议、代码和评测证据，但在没有对应模型与数据文件时不能从零重跑训练。

结果表中的 `Adapted v2` 是评估方法名，实际对应 `adaptation_v7/snapshot_010000.safetensors`；其 SHA-256 为 `78cf5cf7a96833824cf351d45cfd2b893fba1863170a88f99f30bf45b153a1b2`。这里的 Task v2 表示简化任务协议，不是第二轮训练模型。

## 安装与复核

在本子目录新建 Python 3.12 虚拟环境，先安装适配设备的 CUDA PyTorch/torchvision，再安装依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`download_assets.py` 可下载固定 revision 的公开基础模型、骨干配置和原始 SO100 数据，涉及较大下载量；它不会提供本实验训练后的权重和匹配仿真数据。`run_inference.py` 从本子目录下的 `models/` 加载模型，训练与仿真需要 CUDA 环境。

`simulation/collect_demos.py` 可采集新的专家演示，但重采集与重新训练不保证复现已经归档的数字。完整训练使用多轮数据聚合，仓库未分发这些中间数据及训练权重。

归档结果位于 `results/closed_loop_task_v2_final/`，运行脚本默认输出通常位于 `simulation/results/`。评估脚本支持 `--output`、`--protocol`、`--v2-run` 和 `--v2-ckpt` 等参数；重跑时应显式指定新输出目录、匹配的运行配置与 checkpoint。不要把默认的 v1 任务配置当成这里的 Task v2 评估。

新增代码采用根目录 [MIT 许可证](../LICENSE)。SO100 模型资产保留 [Apache-2.0 许可证](simulation/vendor/so100/LICENSE)，其他依赖、公开模型和数据遵循各自许可，详见 [来源说明](../THIRD_PARTY.md)。
