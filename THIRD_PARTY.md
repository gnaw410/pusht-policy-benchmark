# 上游来源与贡献边界

本仓库新增代码按根目录 `LICENSE` 中的 MIT 许可证提供。该许可不替代第三方资产自身许可，也不授予上游商标权。公开预训练模型和数据集需要单独下载并遵守各自许可。

## SmolVLA 子项目

- `smolvla_task_v2/` 的仿真、训练、评估与辅助脚本为本项目新增内容，使用 LeRobot SmolVLA 实现及公开模型；没有把预训练基础模型归为本项目独立训练的成果。
- SmolVLA 基础模型：`lerobot/smolvla_base`，revision `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6`；骨干配置：`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`，revision `4cde9d208e19519c36917aa170fffc7e381aa0ad`。权重未包含在仓库内，下载时以各自模型卡许可为准。
- 下载脚本还支持公开的 `lerobot/svla_so100_pickplace` 数据集；它与本项目匹配仿真任务的自行采集演示数据不同，不能替代后者复现实验。
- `smolvla_task_v2/simulation/vendor/so100/` 来自 Google DeepMind MuJoCo Menagerie，保留目录内的 Apache-2.0 `LICENSE`、上游说明与 `source.json` 文件哈希及来源；根目录 MIT 许可证不覆盖这些文件。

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
