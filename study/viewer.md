# 查看重建视频和三维动作

[在线查看器](https://lixiaoxuan2001.github.io/stereo-egosmplx-study/) · [单独播放 MP4](https://lixiaoxuan2001.github.io/stereo-egosmplx-study/assets/motion.mp4) · [S9 参数](https://lixiaoxuan2001.github.io/stereo-egosmplx-study/motion/S9.npz) · [S11 参数](https://lixiaoxuan2001.github.io/stereo-egosmplx-study/motion/S11.npz)

两段视频均来自 UnrealEgo-RW 复验集，各取最先选定的 100 帧，先 S9 后 S11。每段独立重置历史，演示按 25 fps 播放。预测来自最终双目方案 Stereo EgoSMPLX（F3），种子 17，单段误差不代表全部测试集。

## 三维视图

网页默认只比较单目基线和最终双目方案。勾选“显示两组消融对照”可展开单帧双目和双目时序。点击“查看左腕算例”可定位到 S9 第 160 帧。[逐项计算方法](metrics.md)

- 拖动人体旋转，使用滑块定位帧，或让视频与三维人体同步播放。选中三维视图后可用方向键旋转、空格播放或暂停。
- 画面内青色为标注，橙色为预测。模型显示以当前预测的双髋中点为原点，参考关节平移同样的量。误差用原始相机坐标计算。
- 在 S9 选择中性体型，可查看同一姿态、相同双髋中心下全零 β 的对照。关节标记和误差仍对应默认预测。S11 未导出这个额外网格。
- 体型无实测真值。主测 S9 约 60.90% 的帧至少一维 |β| 大于 3，S11 为 0%。在 S9 的 100 帧演示中，这一比例为 58%。[片段记录](../results/demo.json) · [中性体型实验](../results/shape.json)

## 下载内容

下载的 NPZ 只包含演示的预测参数与关节。坐标系为左相机，长度为米，旋转轴角用弧度表示。每个文件包含 100 帧。未包含相机原图、整个标注包、原始模型或训练权重。

| 字段 | 形状或内容 |
|---|---|
| body13 | 100 × 13 × 3，关节顺序见 joints |
| rotations | 100 × 22 × 3 × 3，含根朝向和 21 处身体旋转 |
| global_orient、body_pose | 100 × 3 及 100 × 63，轴角 |
| betas、transl | 100 × 10 及 100 × 3 |
| frame、fps、model、seed | 原始帧号、演示帧率、方案、训练种子 |

```python
import numpy as np
with np.load("docs/motion/S9.npz", allow_pickle=False) as motion:
    print(motion["body13"].shape)
    print(motion["joints"])
```

## 离线打开

下载整个仓库并解压，在仓库根目录运行 `python3 -m http.server 8000 --bind 127.0.0.1 --directory docs`，打开 `http://127.0.0.1:8000/`。所有脚本和演示资源均位于 docs 内，无需 GPU 或额外图形库。若浏览器不支持 MP4/H.264，可下载视频，三维回放支持独立播放。

[数据导出脚本](../scripts/build_viewer_data.py) 把每个样例的预测顶点减去双髋中点，按 0.1 mm 量化后对时间轴差分。浏览器反向累加，在本地使用深度缓冲渲染，保留原始 10,475 个顶点与 20,908 个三角面。量化只影响显示，不进入评测。脚本需要有权使用的本地原始导出结果。
