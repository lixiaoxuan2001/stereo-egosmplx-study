# F0–F3 模型代码

[返回首页](../README.md) · [网络及评测协议](../study/protocol.md) · [直接查看三维结果](https://lixiaoxuan2001.github.io/stereo-egosmplx-study/)

**使用最终双目方案时指定 `--model F3`，对比单目基线时指定 `--model F0`。** F0 是左目 E4。F1 和 F2 分别用来隔离单帧双目和历史记忆的影响。四个名称是互斥的运行模式，只需选择其中一个。

此目录用于检查实验实现。**仓库未提供原始数据、模型资产和研究权重**。直接查看演示和复核公开统计无需这些文件。完整图像推理还需要对应的适配权重，只拿上游编码器无法重建这里的 F3。

## 代码入口

- [共享编码器与 E4 / H2](models/backbone.py)、[几何投影](models/stereo_attention.py)、[时序记忆](models/temporal_memory.py)、[关节与网格](models/smplx_decoder.py) 和 [在线跟踪](models/stereo_egosmplx.py)。
- [训练](train.py) 和 [评测](evaluate.py) 使用 [缓存读取器](datasets/clips.py) 与 [实验配置](configs/rw.json)。
- [视频与图像清单输入](datasets/stereo.py)、[双目预测](inference.py)、[可视化](visualize.py)。可视化的 --demo 需要另备示例原片及相应预测，公开演示已在 [网页中](https://lixiaoxuan2001.github.io/stereo-egosmplx-study/) 提供。

## 已具备资产时的运行步骤

在本目录执行。原实验使用 A100、Python 3.11 和 CUDA 版 PyTorch 2.9.1。需要支持 BF16 的 NVIDIA GPU。

1. 安装 CUDA 版 PyTorch 和 `python -m pip install -r requirements.txt` 中的依赖。
2. 设置环境变量 `STEREO_SNAPSHOT` 指向 `snapshot_11.pth.tar`。生成网格或重新渲染参数时，`STEREO_SMPLX` 指向 `SMPLX_NEUTRAL.npz`。也可以将这些文件放入 assets/。
3. 在 checkpoints/ 准备同一实验导出的 rw.pt、base_17.pt 和 fusion_17.pt。rw.pt 保存标定、图块网格和训练集 PCA，base 保存 E4、H2、B23、D1 与 P3 初始状态，fusion 保存联合训练后的几何分支和时序记忆。另两个种子同理。
4. 使用同一 RW 装置的同步左右视频，分辨率均为 872 × 872，恒定帧率且起止对齐。不要额外裁剪、翻转或去畸变。--rig 选择真实采集标定日期。同一装置缺同日标定时可以显式选 mean。更换装置需要重新适配内外参及采样网格。

```bash
python inference.py --left left.mp4 --right right.mp4 --rig 2023_08_23 --model F3 --seed 17 --output motion.npz --mesh
python visualize.py --left left.mp4 --right right.mp4 --motion motion.npz --output preview.mp4
```

只保存参数时去掉 --mesh。逐帧图片可使用 --manifest pairs.csv，列名为 segment、frame、rig、left、right，两张图片的路径相对于清单目录。--shape neutral 或 --shape person.npy 用于中性体型或已标定的 10 维体型向量。使用这些选项会重新解码关节，评价结果可能不同。

## 训练缓存接口

完整训练需要另行准备 cache/ 下的 train、val、new、old、fresh 五组数据。公共包 `{split}.pt` 存放左相机三维标注 y、标定索引 dt、双目 PCA 图块 patch、段长 n、帧清单 rows 与人物编号 people。种子包 `{split}_{seed}.pt` 保存单帧预测 j、r、b、t，视觉特征 z、quality、raw，交叉拟合折号 fold 和解码器 bank。非训练集另含 F0 预测 mono 和历史 B23+D1 结果 reference 用于复核。数据按完整片段连续排列，禁止跨片段差分。

运行 `python train.py` 生成本地 fusion 检查点，再运行 `python evaluate.py`。这些操作会写入本目录自己的 results/ 和 checkpoints/。上游原始预训练、个人体型伪标签生成及历史子模型的训练缓存不在本仓库。论文研究与实现参考 [EgoSMPLX](https://github.com/naso06/EgoSMPLX)，保留其 [上游许可说明](UPSTREAM-LICENSE.txt)。
