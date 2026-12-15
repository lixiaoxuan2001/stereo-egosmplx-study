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
    f.text(38, 49, "单目基线与双目重建", 29, NAVY, bold=True)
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
        for j, (v, tag, c) in enumerate(((a, "F0", BLUE), (b, "F3", GREEN))):
            y = 211 + j * 69
            f.text(x, y + 18, tag, 20, c, bold=True, latin=True)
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
    f = Figure(572, "F0 至 F3 的输入、因果记忆与几何读出")
    f.text(36, 46, "从左目单帧到双目因果重建", 28, NAVY, bold=True)
    f.text(1160, 45, "同一主干   /   四个系统配置", 19, MUTED, "end")
    for i, (tag, title, c, bg, lines) in enumerate(
        [
            (
                "F0",
                "单目基线",
                BLUE,
                ICE,
                [
                    ("左目鱼眼图像", "872 × 872 → 256 × 256"),
                    ("E4 身体回归", "冻结 ViT-H，适配回归头"),
                    ("单帧 SMPL-X", "预测姿态、体型和平移"),
                ],
            ),
            (
                "F1",
                "双目定位",
                BLUE,
                ICE,
                [
                    ("同步左右图", "共用同一视觉编码器"),
                    ("双目注意力 H2", "估计双髋中点的三维残差"),
                    ("整体平移", "应用 0.5 倍残差"),
                ],
            ),
            (
                "F2",
                "时序姿态",
                NAVY,
                GRAY,
                [
                    ("双目单帧观测", "当前帧与最多 7 帧历史"),
                    ("B23 姿态记忆", "按可靠性读写历史特征"),
                    ("D1 位置校正", "平滑并外推双髋中心"),
                ],
            ),
            (
                "F3",
                "几何与时序",
                GREEN,
                PALE,
                [
                    ("右目投影引导", "按标定关联空间图块"),
                    ("联合训练", "几何特征与时序双向交互"),
                    ("统一解码", "合成旋转并对齐双髋"),
                ],
            ),
        ]
    ):
        x = 32 + i * 289
        f.box(x, 83, 269, 385, bg, 13)
        f.box(x + 16, 100, 53, 33, c, 7)
        f.text(x + 42, 123, tag, 18, PAPER, "middle", True, True)
        f.text(x + 81, 124, title, 22, c, bold=True)
        for j, (line, sub) in enumerate(lines):
            y = 155 + j * 103
            f.box(x + 12, y, 245, 78, PAPER, 8)
            f.text(x + 134, y + 31, line, 20, INK, "middle", True)
            f.text(x + 134, y + 59, sub, 16, MUTED, "middle")
            if j < 2:
                f.arrow(x + 134, y + 82, y + 98)
    f.box(32, 490, 1136, 55, NAVY, 8)
    f.text(
        600,
        525,
        "输出    /    左相机坐标下的 13 个三维关节、身体旋转、体型、平移和可选网格",
        21,
        PAPER,
        "middle",
    )
    f.save("pipeline", export)


def intervals(export):
    f = Figure(443, "配对绝对关节误差变化与 95% 区间")
    f.text(38, 45, "各步对绝对 MPJPE 的影响", 27, NAVY, bold=True)
    f.text(1162, 44, "前者减后者，负值表示误差下降  /  mm", 19, MUTED, "end")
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
                f.text(40, y + 6, a + " − " + b, 21, NAVY, bold=True, latin=True)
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
