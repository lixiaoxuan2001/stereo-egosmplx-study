# Stereo EgoSMPLX · 下视双目人体重建

[**打开交互式三维人体查看器**](https://lixiaoxuan2001.github.io/stereo-egosmplx-study/)　·　[**播放双目重建视频**](https://lixiaoxuan2001.github.io/stereo-egosmplx-study/assets/motion.mp4)　·　[单目基线的来历](study/baseline.md)　·　[模型实现](implementation/)　·　[复核结果](study/reproduce.md)

两张同步的下视鱼眼图像输入同一个视觉编码器，结合当前帧与最多 7 帧历史，逐帧预测佩戴者的 SMPL-X 身体姿态、体型和位置。只使用视觉信号，首帧就能输出。

## 1. 单目基线与双目结果

在 UnrealEgo-RW 的 **960 帧**主测中，完整方案 F3 相比单目基线 F0，13 个关节的绝对 MPJPE 从 **59.02 降至 57.43 mm**，双髋中心误差降低 **2.72 mm**，加速度误差降低 **21.14%**。另取 3,000 帧复验，绝对 MPJPE 从 61.22 降至 59.25 mm。

| 方法 | 绝对 MPJPE ↓ | 双髋相对 MPJPE ↓ | PA-MPJPE ↓ | 深度 MAE ↓ | 双髋中心 ↓ | 加速度误差 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| F0 · 适配后的单目 E4 | 59.02 | 52.76 | 38.86 | 28.74 | 48.71 | 23.20 |
| F1 · 单帧双目 | 58.17 | 52.76 | 38.86 | 27.58 | 46.02 | 23.12 |
| F2 · 双目与 8 帧记忆 | 57.79 | 52.09 | 38.07 | 27.28 | **45.99** | **18.25** |
| **F3 · 几何与时序联合训练** | **57.43** | **51.63** | **37.97** | **26.95** | **45.99** | 18.30 |

距离单位为 mm，加速度误差单位为 mm/帧²。按人物与三个种子等权汇总。各步差值先计算再四舍五入。[原始统计](results/summary.csv) · [分人物](results/persons.csv) · [分种子](results/seeds.csv)

![主测绝对误差降低 2.68%，相对误差降低 2.13%，加速度误差降低 21.14%](figures/comparison.png)

**怎样理解这 1.58 mm 的改善？** 单帧增加右目后，F1 只修正整体平移，绝对误差下降 0.84 mm，相对姿态不变。加入时序后，最明显的变化是加速度误差降低。几何与时序联合训练又将绝对误差降低 0.36 mm，同时加速度误差略增 0.04 mm/帧²。F0 到 F3 的总差值包含这三步。

## 2. 双目视频与交互式人体

[![点击查看 S9 和 S11 的三维动作。画面从左到右为两眼图像、身体关节、预测网格和中性体型对照](docs/assets/S11.jpg)](https://lixiaoxuan2001.github.io/stereo-egosmplx-study/)

**[旋转、播放与逐帧检查](https://lixiaoxuan2001.github.io/stereo-egosmplx-study/)**　·　[视频 MP4，8 秒](https://lixiaoxuan2001.github.io/stereo-egosmplx-study/assets/motion.mp4)　·　[S9 动作参数](https://lixiaoxuan2001.github.io/stereo-egosmplx-study/motion/S9.npz)　·　[S11 动作参数](https://lixiaoxuan2001.github.io/stereo-egosmplx-study/motion/S11.npz)

视频取复验集前两段连续动作，各 100 帧，按 25 fps 播放。青色是标注，橙色是预测。右侧两个网格使用相同的身体姿态、双髋中心和显示比例。查看器可拖动旋转、切换片段、显示关节，并在 S9 片段切换中性体型。演示用单一权重（种子 17），该权重在 960 帧主测上的绝对误差为 58.10 mm。

| 片段 | 起始帧 | 绝对 MPJPE | 相对 MPJPE | 至少一维体型系数绝对值超过 3 |
|---|---:|---:|---:|---:|
| S9 | 159 | 56.03 | 62.19 | 58% |
| S11 | 331 | 72.06 | 49.38 | 0% |

**体型仍有偏差。** S9 的预测人体明显偏宽。固定姿态、换成中性体型后，关节误差从 56.03 增至 71.44 mm。主结果保留原始预测，手指和面部保持中性。[S9 并排对照](docs/assets/S9.jpg) · [体型检查](results/shape.json) · [演示数据说明](study/viewer.md)

## 3. 单目基线是怎样得到的

从 EgoSMPLX 的 `snapshot_11.pth.tar` 出发，使用左目图像和 RW 相机标定重建采样网格，冻结 ViT-H/16，用 9 名人物的 12,000 帧微调身体回归头。另用 4 名人物的 3,000 帧选择采样方式与体型约束。**F0 就是选出的 E4**，所有双目方案都从它出发。

| 同一批 960 帧 | 绝对 MPJPE | 相对 MPJPE | 验证集体型越界率 |
|---|---:|---:|---:|
| 上游权重 + RW 标定，未微调 | 76.18 | 123.53 | 100.00% |
| E1 · 弱体型正则 | 58.51 | **51.10** | 93.17% |
| **E4 · 同人共享体型监督** | **59.02** | 52.76 | 4.39% |
| E5 · 较强体型正则 | 60.61 | 54.85 | **1.30%** |

E4 的选择同时考虑误差和体型。先要求验证集体型越界率不超过 5%，再选绝对误差最低的候选。E1 的相对误差仍低于 F3 的 51.63 mm，单看这一项不能声称 F3 超过全部单目模型。上游论文的评测协议和本实验不同。

[查看采样网格修正、微调损失与选型依据](study/baseline.md) · [同帧重算](results/baseline/matched.csv) · [为什么早期记录里出现过 264.71 mm](study/baseline.md#1-先核对采样坐标)

## 4. 双目适配与时序融合

![F0 到 F3 的处理流程，依次引入双目平移、时序记忆和投影几何](figures/pipeline.png)

| 阶段 | 具体改动 | 主要作用 |
|---|---|---|
| F0 → F1 | 用左图块查询右图块，H2 预测双髋三维残差，应用一半位移 | 主测双髋中心误差从 48.71 降至 46.02 mm |
| F1 → F2 | B23 根据双目特征质量读写历史，D1 用历史双髋位置做局部线性校正 | 加速度误差从 23.12 降至 18.25 mm/帧² |
| F2 → F3 | 将预测关节投影到右目，利用投影位置引导注意力。几何特征调节历史读出，历史姿态增量参与关节旋转预测 | 四肢八关节相对误差从 61.19 降至 60.44 mm |

F3 新训练与微调共 57,923 个参数。三维关节统一由 SMPL-X 正向运动学得到。模型不等待未来帧，遇到切段、漏帧或更换标定时重置历史。[网络与训练协议](study/protocol.md) · [主模型](implementation/models/stereo_egosmplx.py) · [双目几何](implementation/models/stereo_attention.py) · [时序记忆](implementation/models/temporal_memory.py)

## 5. 分关节、复验与不确定性

| 主测双髋相对误差，mm | 膝 | 踝 | 肘 | 腕 | 八关节平均 |
|---|---:|---:|---:|---:|---:|
| F0 | 50.75 | 87.06 | 53.19 | 57.64 | 62.16 |
| F2 | 49.73 | 85.30 | 52.55 | 57.17 | 61.19 |
| **F3** | **49.51** | **84.40** | **52.15** | **55.69** | **60.44** |

![四个配对对照在主测和复验上的绝对 MPJPE 变化及 95% 区间](figures/intervals.png)

| 绝对 MPJPE，mm | 人物 | 帧数 | F0 | F1 | F2 | F3 |
|---|---|---:|---:|---:|---:|---:|
| 主测 | S9、S11 | 960 | 59.02 | 58.17 | 57.79 | **57.43** |
| 复验 | S9、S11 | 3,000 | 61.22 | 60.52 | 59.72 | **59.25** |
| 小样本补充 | S9、S11 | 120 | 74.34 | 74.51 | 74.29 | **73.87** |
| 平均外参补充 | S1 | 480 | 54.04 | 53.66 | 53.61 | **52.51** |
| 平均外参补充 | S1 | 672 | 57.56 | **56.16** | 58.18 | 57.24 |

**解释范围。** 主测和复验来自不同源序列，但共享两名人物，先前研究也使用过这些数据。S1 缺少同日外参，单列为补充。部分测试结果参与了 F2 与 F3 的工程选择。区间仅反映现有人物内的序列变化，无法表示全新人群的差异。[完整 450 项配对比较](results/changes.csv) · [所有片段](results/clips.csv) · [划分](results/sets.csv)

## 6. 实际速度与复核

A100 80 GB 单卡实测。F3 从内存 RGB 到关节平均 **19.35 ms**，包含双路视频解码及参数回传时为 **29.32 对/秒**。另测含完整网格和顶点回传的耗时为 25.84 ms，不计磁盘写入和渲染。[四种配置的速度](results/benchmark.csv) · [连续推理与网格核验](results/verified.json)

```bash
python3 -m pip install numpy
python3 -B scripts/recompute.py
python3 -B -m unittest discover -s tests -v
```

公开的逐片段统计可重算主表和配对区间，不需要 GPU。完整训练与新视频推理需要另备模型资产和实验权重。本仓库不分发原始图像对、原始数据集标注包、训练缓存、模型权重或 SMPL-X 模板。

[统计复核和运行边界](study/reproduce.md) · [代码与输入格式](implementation/README.md) · [为什么没有把二维校正接入 F3](study/protocol.md#4-二维坐标与三维姿态) · [文件校验](provenance/SHA256SUMS)

| 图表 | 矢量图 | 高清图 | 打印版 |
|---|---|---|---|
| 单目与双目 | [SVG](figures/comparison.svg) | [PNG](figures/comparison.png) | [PDF](figures/comparison.pdf) |
| 模型流程 | [SVG](figures/pipeline.svg) | [PNG](figures/pipeline.png) | [PDF](figures/pipeline.pdf) |
| 误差变化与区间 | [SVG](figures/intervals.svg) | [PNG](figures/intervals.png) | [PDF](figures/intervals.pdf) |

项目基于 [EgoSMPLX](https://github.com/naso06/EgoSMPLX) 的身体路径，面向 UnrealEgo-RW。配套研究 [SMPL-X 三维关节拟合优化](https://github.com/lixiaoxuan2001/smplx-joint-fitting-study) 评估从标注拟合人体的误差，两项研究的输入和任务不同。
