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
- `protocol_task_v2.json`：冻结的任务、数据划分、评测种子和模型选择规则。
- `results/closed_loop_task_v2_final/metrics.json`：最终汇总指标。
- `results/closed_loop_task_v2_final/protocol.json`：运行时协议、权重哈希和评测边界。
- `results/closed_loop_task_v2_final/*_trajectory.json`：逐步闭环轨迹。
- `results/closed_loop_task_v2_final/*/seed_3000.mp4`：每个方法的代表性回放。

## 边界

仓库不包含 SmolVLA 模型权重、原始训练数据、缓存和完整训练 checkpoint。它们体积较大且需要从公开来源单独下载。当前结果能够复核协议、代码和评测证据，但在没有对应模型与数据文件时不能从零重跑训练。

完整本地项目位于 `D:\llm\smolvla-local`，其中保留了模型来源、下载哈希、训练记录和运行环境说明。
