# 复核公开结果

[首页](../README.md) · [在线演示](https://lixiaoxuan2001.github.io/stereo-egosmplx-study/) · [推理与训练前提](../implementation/README.md)

## 1. 统计和图表

完整数据集评测可运行 `python3 -B scripts/full_results.py`，复核 [591 条序列的结果](../results/full/README.md) 和逐帧误差页。下列流程对应早期抽样实验。

在仓库根目录运行，建议使用 Python 3.11 以上版本。

```bash
python3 -m pip install numpy
python3 -B scripts/explain_metrics.py
python3 -B scripts/recompute.py
python3 -B -m unittest discover -s tests -v
python3 -B scripts/figures.py
```

- [三帧算例](../scripts/explain_metrics.py) 从查看器的关节轨迹重算两段演示的深度 MAE 和加速度误差，并从三个种子的得分还原主表。[公式与解释](metrics.md)
- [重算脚本](../scripts/recompute.py) 从单目逐人物结果重建 S9、S11 同帧对照，再从 [552 行片段统计](../results/clips.csv) 复核 24 行系统均值以及 450 项差值与区间。片段表先对三个种子平均，源序列名称改为固定代号并保持相同的排序。重采样随机种子为 20261215。
- [测试](../tests/test_results.py) 核对人物、种子、模型选择和两段动作参数。若已安装 Node.js，还可运行 `node tests/viewer.cjs`，离线检查网格解码、渲染、换段、拖动、跳帧和报表切换。
- [图表脚本](../scripts/figures.py) 默认生成 SVG。另装 CairoSVG 与可用中文字体后，加 --export 可导出 PNG 和 PDF。图表配色和矢量辅助函数沿用 [关节拟合研究](https://github.com/lixiaoxuan2001/smplx-joint-fitting-study/blob/main/scripts/study_figures.py)。
- 在未修改的检出副本中，可用 `shasum -a 256 -c provenance/SHA256SUMS` 验证发布文件。重画图表可能因字体与渲染环境产生不同的文件摘要。

## 2. 公开文件对应的实验

| 文件 | 能核对的内容 |
|---|---|
| [同帧单目对照](../results/baseline/matched.csv) | 原始权重和单目微调结果。只取与 F 系列相同的受试者和源序列 |
| [系统汇总](../results/summary.csv) | F0–F3 的 13 点、四肢、速度、体型与骨长波动 |
| [配对差值](../results/changes.csv) | delta 为前者减后者，low 和 high 是 95% 配对区间上下界 |
| [逐人物](../results/persons.csv) · [逐种子](../results/seeds.csv) | 区分跨人差异与不同训练初始化。模型种子为 17、42、73 |
| [训练日志](../results/train.csv) · [最佳轮次](../results/best_epochs.json) | 验证选型、目标函数、训练轮次与时间 |
| [速度](../results/benchmark.csv) | 预热后测试同一段 100 帧。视频 FPS 包含双路无损视频解码，网格耗时另测 |
| [在线重放](../results/online.csv) · [网格及轴角](../results/verified.json) | 断帧、切段、截断历史和 SMPL-X 解码一致性 |
| [原工程部署包检查](../results/standalone.json) | 与原始工程同输入的最大数组差异。此表来自具备权重的实验环境 |

## 3. 公开范围

本仓库提供研究报告、代码、汇总统计、已渲染的视频、两个样例的预测动作参数以及网页所需的压缩显示数据。网页只使用仓库内的静态资源。原始数据集、训练标注包、相机原片、人体模板、模型权重与整套训练缓存不在仓库。仅凭这些公开文件可以重算统计结果和检查展示，不能从头训练或对任意视频复现实验权重。

本项目使用 [EgoSMPLX](https://github.com/naso06/EgoSMPLX) 的身体路径。UnrealEgo-RW 数据、SMPL-X 模型和上游代码各自遵循原提供方的使用条款。仓库未授予这些资产的再分发权。
