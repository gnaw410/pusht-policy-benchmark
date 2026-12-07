# 上游来源与贡献边界

## 使用的上游资产

| 资产 | 来源 | 用途 |
|---|---|---|
| Diffusion Policy 实现 | https://github.com/huggingface/lerobot ，安装版本 0.7.0 | 网络结构、条件扩散训练损失、动作序列采样 |
| 官方预训练权重 | https://huggingface.co/lerobot/diffusion_pusht ，revision 84a7c23178445c6bbf7e1a884ff497017910f653 | 闭环任务策略，包含训练时归一化统计 |
| PushT 环境 | https://github.com/huggingface/gym-pusht ，安装版本 0.1.8 | 物理仿真、图像观测、PD 执行器与成功标记 |
| PushT 演示数据 | https://huggingface.co/datasets/lerobot/pusht | 离线数据检查与训练链路验证 |

LeRobot 与模型卡标注 Apache-2.0；使用/分发时应遵守各上游仓库和数据集自身许可。模型来源文件保存在 models/diffusion_pusht/README.md，模型不随代码打包。

上游模型卡说明此 checkpoint 来自官方训练的 175k step 模型。本项目没有自行执行该 175k step 训练，也没有将官方 500 次评估结果写成本机实测。

## 本项目新增内容

- 本地数据和视频完整性检查、episode 划分清单、示范可视化。
- 旧版内置归一化权重到新版 LeRobot 网络的兼容适配，严格加载网络。
- 单机同初始状态闭环执行、随机对照、去噪步数对照与计时。
- 原始 episode/动作日志、置信区间、数据一致性检查、报告和测试。
- 最后动作层的短训练验证与 checkpoint round-trip。

项目代码由 Codex 辅助编写和执行。学习者投递时应明确其实际理解、复核、修改和完成的部分，不应声称独立从零实现上游算法。

## 轻量 BC 补充

`bc.py` 的小型 CNN＋MLP 在本地随机初始化、全部网络参数训练，不使用官方 Diffusion Policy 或其他预训练模型权重。空间特征期望坐标是常见的 spatial softmax 技术，不主张算法创新。训练数据和仿真仍来自以上公开上游；当前闭环结果 0/30，应与官方预训练策略成绩区分。
