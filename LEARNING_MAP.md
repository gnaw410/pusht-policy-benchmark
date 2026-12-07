# 从当前进度读懂项目

## 已有基础如何对应项目

- `torch_basics.py` 的 shape/device → `policy_adapter.py` 的 HWC/CHW、batch 与 CUDA 输入。
- `train_regression.py` 的 loss/backward/step → `train_probe.py` 的加噪动作损失与参数更新。
- 文本统计的 JSON → `benchmark.py` 的逐 episode JSONL、配置和轨迹输出。
- argparse/日志 → 数据检查、实验配置和错误处理。

## 建议阅读顺序

1. `outputs/data/dataset_summary.json`：看真实帧数与维度，不先读整个神经网络。
2. `inspect_data.py`：从 Parquet 读 state/action，按 episode 处理视频。
3. `policy_adapter.py`：看归一化、历史队列输入、模型输出如何回到目标位置。
4. `benchmark.py`：顺着 reset→act→step→is_success→JSONL 阅读。
5. `summarize.py`：成功率、覆盖率、平均延迟的计算口径。
6. `train_probe.py`：区分冻结主体和完整训练，理解训练样本对齐。
7. 最后阅读上游 LeRobot DiffusionPolicy.select_action 与 DiffusionModel.compute_loss。

## 新增的从零训练入口

先读 `bc.py` 的 `VisualBC.forward`，再读 `FrameDataset`、`train` 和 `BCPolicy.act`。这次是全部小模型参数从随机初始化训练，与 `train_probe.py` 仅更新官方模型最后一层不同。训练/验证过程和你写过的线性回归相同，但输入增加图像、标签是二维动作目标。

`outputs/bc_report/training_curves.png` 显示训练误差持续下降、验证误差在早期后回升。结合闭环 0/30，学习为什么训练损失下降不等于机器人完成任务。不要把这次试验的负结果省略成“训练成功”。

## 两帧与动作分块

阅读 `chunk_bc.py` 中 `sequence_indices`（episode边界）、`masked_mse`（补齐目标排除）、`ChunkVisualBC.forward`（共享编码两帧）、`ChunkBCPolicy.act`（执行2步、每步更新历史）。对照 `tests/test_chunk_bc.py` 中动作队列与边界测试。

此次第一步离线误差降低而闭环没有改善，需区分“预测误差”“时序一致性”“任务成功率”。开发/最终种子与权重hash在仿真前锁定，不能依据最终失败再换checkpoint后继续称为同一独立测试。

## 学会的检验

- 自己改一个测试 seed，在新输出目录跑通一次，并解释一条 JSONL 记录。
- 自己把一张示范帧转换成模型需要的 Tensor，说明每个维度。
- 自己计算一个 episode 的最高覆盖率并核对报告。
- 用同一模型解释一次失误，说明哪些判断有证据、哪些仍是假设。
- 能区分推理性能测试、训练链路验证、完整微调与从零训练。

## 图与指标引用

简历可引用事实性实现和实际实验规模；效果数字必须来自完整报告。当前项目结果只代表 PushT 仿真中的特定模型、设备、种子与设置。
