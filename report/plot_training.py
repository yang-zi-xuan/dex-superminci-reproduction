"""从原始日志绘制损失曲线。在另一台电脑上重建时可指定 CJK 字体。"""
import math
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def font(size):
    paths = [os.environ.get("REPORT_FONT"), "C:/Windows/Fonts/msyh.ttc",
             "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
             "/System/Library/Fonts/PingFang.ttc"]
    for candidate in paths:
        if candidate and Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    raise RuntimeError("请设置 REPORT_FONT 指向可显示中文的 TrueType 或 OpenType 字体。")


def series(draw, bounds, values, color, label):
    """各任务使用独立纵轴，保留实际采样值。迭代列由训练器从 0 开始计数。"""
    left, top, right, bottom = bounds
    xmin, xmax = values[0][0], values[-1][0]
    ys = [value for _, value in values]
    ymin, ymax = min(ys), max(ys)
    pad = max((ymax - ymin) * .06, 1e-6)
    ymin, ymax = ymin - pad, ymax + pad
    draw.text((left, top - 58), label, font=font(34), fill="#182630")
    for fraction in [0, .5, 1]:
        y = int(bottom - fraction * (bottom - top))
        draw.line([(left, y), (right, y)], fill="#D6DFE2", width=2)
        draw.text((left - 12, y), f"{ymin + fraction * (ymax - ymin):.3g}",
                  fill="#425564", font=font(25), anchor="rm")
    for x, anchor in [(xmin, "lt"), (xmax, "rt")]:
        dx = left if x == xmin else right
        draw.text((dx, bottom + 14), f"{x:,}", font=font(25), fill="#425564", anchor=anchor)
    pts = [(left + (x - xmin) / max(1, xmax - xmin) * (right - left),
            bottom - (y - ymin) / (ymax - ymin) * (bottom - top)) for x, y in values]
    if len(pts) > 1:
        draw.line(pts, fill=color, width=3)
    else:
        x, y = pts[0]
        draw.ellipse((x-4, y-4, x+4, y+4), fill=color)


def training_curves(runs, out):
    canvas = Image.new("RGB", (1580, 750), "white")
    draw = ImageDraw.Draw(canvas)
    for row, (task, label, color) in enumerate([
            ("hand2-reorient", "方块", "#1F607F"), ("hand2-pen-spin", "转笔", "#A2532A")]):
        for col, (metric, name) in enumerate([
                ("wm/wm_loss", "世界模型损失"), ("policy/actor_loss", "策略损失")]):
            values = [(int(record["training/iteration"]) + 1, float(record[metric]))
                      for record in runs[task]["metrics"] if metric in record]
            if not values or not all(math.isfinite(v) for _, v in values):
                raise ValueError(f"缺少有效训练记录：{task} {metric}")
            x, y = 115 + 765 * col, 84 + 360 * row
            series(draw, (x, y, x+635, y+202), values, color, f"{label}　{name}")
    canvas.save(out)
