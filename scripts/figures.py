"""Read published metrics, generate scalable study figures. Use --export for PNG and PDF."""

import argparse
import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
WIDTH = 1200
NAVY = "#122942"
INK = "#1a3248"
MUTED = "#4d6378"
LINE = "#d3dfe7"
BLUE = "#2759b2"
GREEN = "#00755b"
ORANGE = "#a94712"
PALE = "#e6f6ef"
ICE = "#edf4ff"
GRAY = "#f1f5f8"
PAPER = "#ffffff"
FONT = "Heiti SC, Noto Sans CJK SC, Microsoft YaHei, sans-serif"
LATIN = "Arial, Liberation Sans, sans-serif"


class Figure:
    def __init__(self, height, title):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" viewBox="0 0 {WIDTH} {height}" role="img"><title>{escape(title)}</title>'
        ]
        self.box(0, 0, WIDTH, height, PAPER)

    def box(self, x, y, w, h, c, r=0):
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>'
        )

    def text(self, x, y, s, size=21, c=INK, anchor="start", bold=False, latin=False):
        font = LATIN if latin else FONT
        self.parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}" font-family="{font}" fill="{c}">{escape(str(s))}</text>'
        )

    def line(self, x, y, x1, y1, c=LINE, w=2):
        self.parts.append(
            f'<line x1="{x}" y1="{y}" x2="{x1}" y2="{y1}" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>'
        )

    def dot(self, x, y, r, c):
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')

    def arrow(self, x, y, y1):
        self.line(x, y, x, y1, MUTED, 2)
        self.line(x - 6, y1 - 6, x, y1, MUTED, 2)
        self.line(x + 6, y1 - 6, x, y1, MUTED, 2)

    def save(self, name, export):
        svg = "\n".join([*self.parts, "</svg>"]) + "\n"
        base = FIG / name
        base.with_suffix(".svg").write_text(svg, encoding="utf-8")
        if export:
            import cairosvg

            cairosvg.svg2png(
                bytestring=svg.encode(), scale=2, write_to=str(base.with_suffix(".png"))
            )
            cairosvg.svg2pdf(
                bytestring=svg.encode(), write_to=str(base.with_suffix(".pdf"))
            )


def rows(name):
    with (ROOT / "results" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


DATA = {(r["split"], r["model"]): r for r in rows("summary")}


def get(model, key, split="new"):
    return float(DATA[split, model][key])


def results(export):
    f = Figure(420, "主测单目基线与完整双目系统，960 帧")
    f.text(38, 49, "单目基线与最终双目方案", 29, NAVY, bold=True)
    f.text(1160, 47, "UnrealEgo-RW   /   960 帧   /   3 个种子", 20, MUTED, "end")
    f.line(38, 70, 1160, 70)
    for i, (metric, label, unit, top) in enumerate(
        [
            ("absolute", "绝对 MPJPE", "mm", 65),
            ("relative", "相对 MPJPE", "mm", 60),
            ("accel", "加速度误差", "mm/帧²", 26),
        ]
    ):
        x = 40 + 385 * i
        if i:
            f.line(x - 20, 96, x - 20, 378)
        a, b = get("F0", metric), get("F3", metric)
        f.text(x, 114, label, 23, NAVY, bold=True)
        f.text(x + 342, 114, unit, 18, MUTED, "end")
        f.text(x, 167, f"降低 {(1 - b / a) * 100:.2f}%", 31, GREEN, bold=True)
        for j, (v, tag, c) in enumerate(((a, "单目", BLUE), (b, "双目", GREEN))):
            y = 211 + j * 69
            f.text(x, y + 18, tag, 19, c, bold=True)
            f.box(x + 47, y, 214, 23, GRAY, 4)
            f.box(x + 47, y, 214 * v / top, 23, c, 4)
            f.text(x + 342, y + 20, f"{v:.2f}", 22, INK, "end", True, True)
        f.text(
            x,
            361,
            "复验   "
            + f"{get('F0', metric, 'old'):.2f}  →  {get('F3', metric, 'old'):.2f}",
            20,
            MUTED,
        )
    f.save("comparison", export)


def pipeline(export):
    f = Figure(1572, "最终双目方案 F3 如何从当前左右图和最多 7 帧历史生成一个人体")
    f.text(34, 51, "Stereo EgoSMPLX   /   最终双目方案 F3", 32, NAVY, bold=True)
    for x, color, desc in [
        (742, BLUE, "固定权重"),
        (881, GREEN, "联合训练"),
        (1020, MUTED, "数据与运算"),
    ]:
        f.dot(x, 41, 7, color)
        f.text(x + 16, 48, desc, 19, color, bold=True)

    def node(x, y, w, h, title, body, kind="op"):
        bg, col = {"op": (GRAY, NAVY), "frozen": (ICE, BLUE), "learn": (PALE, GREEN)}[
            kind
        ]
        f.box(x, y, w, h, bg, 12)
        f.box(x + 1, y + 13, 5, h - 26, col, 2)
        f.text(x + 22, y + 36, title, 23, col, bold=True)
        for i, line in enumerate(body):
            f.text(x + 22, y + 70 + 29 * i, line, 19, INK)

    def down(x, y, end, color=MUTED):
        f.line(x, y, x, end, color, 2.6)
        f.line(x - 7, end - 8, x, end, color, 2.6)
        f.line(x + 7, end - 8, x, end, color, 2.6)

    def across(x, y, x1, color):
        f.line(x, y, x1, y, color, 2.6)
        f.line(x1 - 8, y - 7, x1, y, color, 2.6)
        f.line(x1 - 8, y + 7, x1, y, color, 2.6)

    f.line(34, 76, 1166, 76)
    for x, eye in ((34, "左"), (624, "右")):
        f.box(x, 101, 542, 90, GRAY, 12)
        f.dot(x + 46, 146, 27, NAVY)
        f.dot(x + 46, 146, 20, "#426683")
        f.dot(x + 46, 146, 12, "#1d344d")
        f.dot(x + 40, 140, 5, "#b9dbe4")
        f.text(x + 92, 137, f"当前帧 · {eye}目 RGB", 24, NAVY, bold=True)
        f.text(x + 92, 169, "872 × 872 鱼眼图像，缩放至 256 × 256", 19, INK)
        down(x + 271, 192, 225)
    node(
        34,
        229,
        1132,
        114,
        "①  共用同一套 ViT-H/16 权重，左右眼分别编码",
        [
            "按各自的鱼眼内参构建采样网格。每眼取 16 × 12 个图块，每个图块含 16 × 16 个采样点。",
            "每眼输出 192 个图块特征和 31 个任务特征，每个特征 1,280 维。两眼在此处仍分开。",
        ],
        "frozen",
    )
    for x in (200, 600, 1000):
        down(x, 344, 381)
    node(
        34,
        385,
        332,
        148,
        "②  左目身体回归 · E4",
        [
            "只读左眼，得到初始旋转、",
            "10 维体型和三维平移。",
            "单目基线 F0 在这里输出。",
        ],
        "frozen",
    )
    node(
        434,
        385,
        334,
        148,
        "③  双目位置校正 · H2",
        [
            "左图查询右图，结合初始双髋。",
            "把预测位移的一半加到全身，",
            "保留姿态和体型。",
        ],
        "frozen",
    )
    node(
        834,
        385,
        332,
        148,
        "双目视觉特征",
        ["每眼提取 25 组身体特征，", "记录质量。图块降至 128 维，", "供几何分支查询。"],
        "frozen",
    )
    across(368, 459, 430, BLUE)
    f.text(400, 445, "双髋", 17, BLUE, "middle", True)
    for x in (200, 600, 1000):
        down(x, 534, 571)

    f.box(34, 575, 1132, 181, GRAY, 12)
    f.text(57, 613, "④  整理当前观测，读取最近 8 帧", 24, NAVY, bold=True)
    f.text(1144, 612, "首帧直接输出，切段或漏帧清空历史", 19, MUTED, "end")
    for i in range(8):
        x = 59 + 137 * i
        f.box(x, 633, 118, 43, NAVY if i < 7 else GREEN, 6)
        f.text(
            x + 59,
            662,
            "t − " + str(7 - i) if i < 7 else "当前 t",
            20,
            PAPER,
            "middle",
            True,
        )
    f.text(
        58,
        710,
        "缓存单帧双髋、初始姿态、双目身体特征和质量分数。历史不足 7 帧时只读取已有观测。",
        19,
        INK,
    )
    f.text(
        58,
        738,
        "当前图块单独送往几何分支。只缓存原始单帧观测，最终预测不写回历史。",
        19,
        MUTED,
    )
    for x, label in [
        (200, "当前关节、图块和外参"),
        (618, "当前与历史的视觉差异"),
        (1010, "双髋轨迹与视觉质量"),
    ]:
        down(x, 757, 816)
        f.box(x - 127, 774, 254, 26, PAPER, 0)
        f.text(x, 794, label, 18, MUTED, "middle")
    node(
        34,
        820,
        332,
        213,
        "⑤  双目几何注意力",
        [
            "双膝、双踝、双肘、双腕",
            "分别构造查询，共 8 个。",
            "将三维关节变换到右相机，",
            "用方向偏置引导四头注意力。",
            "输出 8 组 64 维几何特征。",
        ],
        "learn",
    )
    node(
        461,
        820,
        326,
        213,
        "⑥  时序姿态记忆 · B23",
        [
            "按时间与视觉质量读写。",
            "几何特征为两眼各 25 组",
            "身体特征调节历史权重。",
            "将加权特征差映射为",
            "22 组六维姿态增量。",
        ],
        "learn",
    )
    node(
        846,
        820,
        320,
        213,
        "双髋位置记忆 · D1",
        [
            "按可靠性加权历史双髋。",
            "局部线性拟合估计运动趋势，",
            "沿三个坐标轴调整位移。",
            "与姿态分支并行计算，",
            "仅改变整体位置。",
        ],
        "frozen",
    )
    across(369, 927, 457, GREEN)
    f.text(413, 910, "调权", 18, GREEN, "middle", True)
    down(200, 1034, 1092, GREEN)
    down(618, 1034, 1092, GREEN)
    down(1006, 1034, 1092, BLUE)
    for x, label, color in [
        (200, "当前几何特征", GREEN),
        (618, "时序姿态增量", GREEN),
        (1006, "中心位移", BLUE),
    ]:
        f.box(x - 87, 1050, 174, 26, PAPER)
        f.text(x, 1069, label, 18, color, "middle")
    node(
        34,
        1096,
        753,
        151,
        "⑦  用时序增量修正几何分支的旋转预测",
        [
            "初始六维姿态加上时序增量，转换成 22 个旋转矩阵。",
            "同时用时序增量和几何特征估计 8 个局部旋转残差，",
            "在父骨坐标系下合成，分别驱动膝、踝、肘和腕。",
        ],
        "learn",
    )
    node(
        846,
        1096,
        320,
        151,
        "目标双髋中心",
        [
            "当前单帧的双髋中点",
            "加上位置记忆给出的位移。",
            "体型沿用左目身体回归结果。",
        ],
    )
    down(410, 1249, 1286)
    down(1006, 1249, 1286)
    node(
        34,
        1290,
        1132,
        114,
        "⑧  统一解码 SMPL-X 并对齐双髋",
        [
            "用合成旋转与当前体型执行正向运动学，再让全身平移到目标双髋中心。",
            "每个时刻只输出一套结果，所有三维位置都在左相机坐标系下。",
        ],
    )
    for x in (200, 600, 1000):
        down(x, 1405, 1438)
    for x, label, desc in [
        (34, "三维关节", "13 个身体关节，单位为米"),
        (419, "身体参数", "根朝向、姿态、体型和平移"),
        (804, "可选人体网格", "10,475 个顶点，手脸中性"),
    ]:
        f.box(x, 1442, 362, 97, NAVY, 10)
        f.text(x + 181, 1480, label, 22, PAPER, "middle", True)
        f.text(x + 181, 1513, desc, 19, "#cce6ee", "middle")
    f.save("pipeline", export)
    target = ROOT / "docs" / "assets"
    if export:
        (target / "pipeline.png").write_bytes((FIG / "pipeline.png").read_bytes())


def intervals(export):
    f = Figure(443, "配对绝对关节误差变化与 95% 区间")
    f.text(38, 45, "逐项加入模块后的绝对 MPJPE 变化", 27, NAVY, bold=True)
    f.text(1162, 44, "前三行与上一步相比，负值为改善  /  mm", 19, MUTED, "end")
    f.line(38, 67, 1160, 67)
    for j, (sp, title, col) in enumerate(
        (("new", "主测 · 960 帧", BLUE), ("old", "复验 · 3,000 帧", GREEN))
    ):
        x = 173 + j * 511
        f.text(x, 108, title, 21, col, bold=True)

        def px(v, origin=x):
            return origin + (v + 2.7) * 78

        for tick in (-2, -1, 0):
            f.line(px(tick), 129, px(tick), 364, MUTED if not tick else LINE, 1.7)
            f.text(px(tick), 394, str(tick), 18, MUTED, "middle", latin=True)
        for i, (a, b) in enumerate(
            (("F1", "F0"), ("F2", "F1"), ("F3", "F2"), ("F3", "F0"))
        ):
            y = 158 + 59 * i
            if not j:
                f.text(
                    32,
                    y + 6,
                    ["双目平移", "引入时序", "几何融合", "最终 − 单目"][i],
                    20,
                    NAVY,
                    bold=True,
                )
            r = next(
                r
                for r in rows("changes")
                if r["split"] == sp
                and r["model"] == a
                and r["control"] == b
                and r["metric"] == "absolute"
            )
            v, l, h = [float(r[k]) for k in ("delta", "low", "high")]
            f.line(px(l), y, px(h), y, col, 4)
            f.dot(px(v), y, 7, col)
            f.text(
                x + 265, y + 6, f"{v:+.2f}   [{l:+.2f}, {h:+.2f}]", 19, INK, latin=True
            )
    f.text(38, 427, "点为均值，横线为按人物内源序列重采样的 95% 区间。", 16, MUTED)
    f.save("intervals", export)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    FIG.mkdir(exist_ok=True)
    for fn in (results, pipeline, intervals):
        fn(args.export)
