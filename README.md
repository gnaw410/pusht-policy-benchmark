# PushT 视觉动作策略复现与评估

本仓库包含两个项目：[PushT 策略评估](#pusht-视觉动作策略复现与评估)和 [SmolVLA SO100 仿真任务](smolvla_task_v2/README.md)。本项目新增代码采用 [MIT 许可证](LICENSE)；第三方代码、模型、数据及机器人资产保留各自许可，详见 [上游来源](THIRD_PARTY.md)。

使用官方 LeRobot Diffusion Policy 预训练权重，构建 PushT 数据检查、闭环仿真、种子固定的对照实验与结果汇总工具。项目由 AI 辅助实现，学习者需要逐项复核代码与实验后再将实际承担的工作写入简历。

## 功能

- 读取本地 LeRobot v3 Parquet 与视频数据，检查 episode/帧数量、图像及状态/动作，生成示范图和轨迹图。
- 兼容官方旧版模型内置归一化参数；网络严格加载，不修改策略结构。
- 在 gym-pusht 中闭环执行，保存动作轨迹、覆盖率、成功标记、推理耗时与 MP4。
- 比较不同去噪步数及随机动作基线，相同种子核对初始状态。
- 汇总成功率、Wilson 95% 区间、覆盖率、动作块延迟及模型分配显存。
- 使用真实数据进行短训练链路验证，仅更新最后动作预测层；不代表完整微调或泛化提升。

## 来源与适用范围

- [LeRobot](https://github.com/huggingface/lerobot)，本机版本 0.7.0，Apache-2.0。
- [官方模型](https://huggingface.co/lerobot/diffusion_pusht)，固定 revision `84a7c23178445c6bbf7e1a884ff497017910f653`，Apache-2.0。
- [PushT 数据集](https://huggingface.co/datasets/lerobot/pusht)。本机已有 206 episodes、25,650 frames，10 Hz。
- [gym-pusht](https://github.com/huggingface/gym-pusht)，动作是二维目标位置，由环境中的 PD 控制器执行；成功条件为 T 块与目标覆盖率 >95%。

这是视觉动作模仿学习与评估项目，不是 VLA 或世界模型，不包含真机部署。官方预训练来自上游，不能将其训练量、官方成功率或模型创新归属于本项目。

## 环境与运行

Windows PowerShell、Python 3.12、RTX 4060 Ti 8 GB。当前本地 `.venv` 引用了 `D:/llm/embodied-pusht/.venv/Lib/site-packages` 的 GPU PyTorch；只读使用，不修改学习环境。所有命令在本目录执行。

```powershell
.\.venv\Scripts\python.exe -X utf8 download_chunks.py
.\.venv\Scripts\python.exe -X utf8 inspect_data.py --data D:\llm\datasets\lerobot\pusht
.\.venv\Scripts\python.exe -X utf8 benchmark.py --policy random --episodes 30 --videos 1 --output outputs/random_30
.\.venv\Scripts\python.exe -X utf8 benchmark.py --denoise-steps 100 --episodes 30 --output outputs/ddpm100_30
.\.venv\Scripts\python.exe -X utf8 benchmark.py --denoise-steps 20 --episodes 30 --output outputs/ddpm20_30
.\.venv\Scripts\python.exe -X utf8 summarize.py outputs/random_30 outputs/ddpm100_30 outputs/ddpm20_30
.\.venv\Scripts\python.exe -X utf8 train_probe.py --data D:\llm\datasets\lerobot\pusht
.\.venv\Scripts\python.exe -m pytest -q
```

相同实验目录已有结果时，程序拒绝覆盖；重跑请换新目录。默认固定种子 1000–1029、最多 300 步；100 与 20 步均为 DDPM 去噪调度，不是把 DDPM 与 DDIM 混淆比较。

干净机器：新建虚拟环境，按 PyTorch 官方安装方式安装 CUDA 版 torch/torchvision，再安装本项目锁定依赖。完整版本列表在实验结束后写入 `requirements-lock.txt`；不要把只读引用路径当作可移植安装方式。

```powershell
python -m venv .venv
# 先按 https://pytorch.org/get-started/locally/ 为本机安装兼容的 GPU torch/torchvision。
# 当前已验证版本见 requirements-lock.txt；不同设备要重新测量延迟。
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

`requirements-lock.txt` 是本次本机环境快照，包含被引用的学习环境包；其中 torchaudio 等包不参与本项目，不要求为了运行本项目安装它。跨机器优先使用上述最小直接依赖与兼容的 GPU torch/torchvision。

## 结果文件

- `outputs/data/`：元信息、示范图像和轨迹。
- `outputs/<实验>/run.json`：环境、参数、模型来源与文件哈希。
- `outputs/<实验>/episodes.jsonl`：逐 episode 证据。
- `outputs/<实验>/seed_*_trajectory.json`：逐步动作、覆盖率和延迟。
- `outputs/<实验>/seed_*.mp4`：保存的示范视频。
- `outputs/report/`：汇总报告、JSON、CSV 与对照图，只有实验全部完成后生成。
- `outputs/training_probe/`：有限训练更新与 checkpoint 恢复验证。

## SmolVLA SO100 简化任务闭环

新增 [SmolVLA Task v2](smolvla_task_v2/README.md)：基于 LeRobot SmolVLA 和 MuJoCo SO100 仿真，移除最终释放要求后，Adapted v2 在20个新初始条件上取得11/20（55%）成功率，官方基座为0/20。该协议是独立简化任务，不能与原完整释放任务的结果混报，也不代表真机成功率。

## 已完成的本机实验

正式实验使用同样的 30 个初始种子，各组最多 300 步：随机基线 0/30 成功；DDPM100 为 20/30（66.7%）；DDPM20 为 22/30（73.3%）。动作块生成均值从 1450.9ms 降至 297.5ms，约 4.88 倍加速。两组峰值模型分配显存约 1101MiB。

动作头另做 50 步有限更新（1026 个参数），checkpoint 恢复通过；追加闭环 1/3 成功，仅属链路验证，不作训练改善结论。

- [项目概览](PROJECT_BRIEF.md)
- [完整实验结果](outputs/report/RESULTS.md)
- [失败分析](outputs/report/FAILURE_ANALYSIS.md)
- [简历描述与数字来源](RESUME.md)
- [面试准备](INTERVIEW_GUIDE.md)
- [代码学习顺序](LEARNING_MAP.md)
- [从零训练的轻量视觉 BC 结果](outputs/bc_report/RESULTS.md)：12.8 万参数，60 轮约 81 秒，验证 RMSE 15.57px，闭环 0/30；保留失败基线。
- [56 秒演示视频](outputs/demo.mp4)：2 倍速回放，标注原始实验与 seed，包含失败案例。

结果复核与交付打包：

```powershell
.\.venv\Scripts\python.exe verify_artifacts.py outputs/random_30 outputs/ddpm100_30 outputs/ddpm20_30 outputs/adapted_head_probe_3
.\.venv\Scripts\python.exe analyze_failures.py outputs/ddpm100_30 outputs/ddpm20_30
.\.venv\Scripts\python.exe make_demo.py
.\.venv\Scripts\python.exe make_delivery.py
```

本版本没有接入 VLM，尚未进行完整 Diffusion Policy 训练或真机部署。另已从随机初始化训练小型视觉行为克隆模型，详见下节。

## 从零训练轻量视觉行为克隆

新增 `bc.py`：CNN 提取单帧图像空间特征，与归一化 agent 位置拼接，MLP 回归动作增量，还原为下一步 xy 目标位置。全部 127,970 个网络参数从随机初始化训练，不加载官方策略或预训练图像编码器。

```powershell
.\.venv\Scripts\python.exe -X utf8 bc.py prepare --data D:\llm\datasets\lerobot\pusht
.\.venv\Scripts\python.exe -X utf8 bc.py train --epochs 60 --output outputs/bc_from_scratch_60epochs
.\.venv\Scripts\python.exe -X utf8 benchmark.py --policy bc --checkpoint outputs/bc_from_scratch_60epochs/best.pt --episodes 30 --videos 2 --output outputs/bc_singleframe_30
.\.venv\Scripts\python.exe -X utf8 bc_report.py
.\.venv\Scripts\python.exe verify_artifacts.py outputs/bc_singleframe_30 --output outputs/bc_verification.json
```

这些输出目录已含真实结果，重跑必须指定新目录，并在 `bc_report.py` 中对应传入 `--training` 与 `--evaluation`。`prepare` 默认缓存目录为 `cache/bc`，已有完整缓存时不必重复生成。

本次 164 个训练 episode / 42 个验证 episode，20,719 / 4,931 帧；仅训练部分计算 state 和动作增量统计。只根据离线验证选取 epoch6 checkpoint，没有用仿真测试选择模型。60 轮训练含每轮验证共 81.17 秒，模型分配峰值显存 110.2MiB。验证坐标 RMSE 从 19.31px 降至 15.57px；闭环 0/30，平均最高覆盖率 0.225。

这是一个展示过拟合和离线到闭环落差的最小基线，不能写成成功训练了高完成率机器人控制器。CNN/单帧单步 BC 与官方两帧动作分块扩散模型的结构、训练数据与计算预算不同，比较不能证明算法本身优劣。数据缓存不放入交付包，checkpoint、配置、数据指纹、曲线和原始结果保留。

## 两帧观测与动作分块试验

新增 `chunk_bc.py`：共享同一个小型 CNN 编码最近两帧，拼接两帧位置后预测未来8个 xy 目标；每次只执行前2步，随后用最新观测重新预测。缓存动作执行期间也持续更新历史，episode 开始复制第一帧、结束处补齐的未来动作不计入损失。

固定训练60轮、学习率0.001、权重衰减0.0001，按离线验证序列MSE选 checkpoint。`outputs/chunk_bc_protocol.json` 预先定义开发种子2000–2009和最终种子3000–3029；`outputs/chunk_bc_evaluation_lock.json` 在仿真前锁定新旧模型hash。此版本没有加入图像增强或参数搜索。

```powershell
.\.venv\Scripts\python.exe -X utf8 chunk_bc.py --output outputs/chunk_bc_60epochs
.\.venv\Scripts\python.exe -X utf8 run_chunk_bc_eval.py
.\.venv\Scripts\python.exe -X utf8 chunk_bc_report.py
```

输出已存在时请指定新目录，报告与评估组织脚本对应本次固定实验路径，重现实验应同步调整这些路径。报告见 [两帧动作分块评估](outputs/chunk_bc_report/RESULTS.md)。当前同时改变历史长度、输出序列和相应网络规模，不能隔离“历史”和“分块”的单独作用，也不应拿新种子的结果直接与旧种子1000–1029比较。

本次实测：新模型163,056参数，60轮164.14秒，峰值模型分配显存199.6MiB；按序列验证误差选择epoch14，第一步动作验证RMSE10.26px（原单帧15.57px）。开发与最终均未成功：两者开发0/10，最终0/30；最终平均最高覆盖率单帧0.250、新模型0.134。组合改动未改善闭环任务，不能作为效果提升写入简历。原始80条评估记录与6段视频已核验；新增6项测试后整个项目共21项测试通过。

## 测量限制

CUDA 同步计时不含模型加载、环境步进、视频编码；动作选择平均值包含 8 步动作缓存，不应等同于一次完整去噪推理延迟。峰值显存为 PyTorch 模型实际分配量，不含桌面程序/驱动占用。30 次评估只能作为本机小样本结果，不能代替官方 500 次评估，更不能证明真机泛化。

原始示范按 episode 提供后续训练划分；预训练 checkpoint 已使用上游示范训练，该划分不能证明官方模型未见过验证集。
