# -*- coding: utf-8 -*-
"""实验二：伽马校正
运行方式：python code/exp2_gamma.py
依赖：opencv-python、numpy、matplotlib
"""
from pathlib import Path
import csv

import cv2
import matplotlib
matplotlib.use("Agg")                      # 仅保存图片，不弹出窗口
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Experimental_Image_Dataset"
OUT = ROOT / "output" / "exp2"

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "PingFang SC",
                                   "Noto Sans CJK SC", "Noto Sans CJK JP"]
plt.rcParams["axes.unicode_minus"] = False
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]


def read_color(path):
    """读取彩色图像（BGR），兼容中文路径。"""
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取图像：{path}")
    return img


# [核心代码开始]
GAMMAS = [0.4, 0.6, 1.0, 1.5, 2.2]


def gamma_lut(gamma, c=1.0):
    """构造伽马变换查找表：s = c * r^gamma，r、s 归一化到 [0, 1]。"""
    r = np.arange(256) / 255.0
    s = c * np.power(r, gamma)
    return np.clip(np.rint(s * 255), 0, 255).astype(np.uint8)


def gamma_correct(img, gamma):
    """对 B、G、R 三个通道使用同一条伽马曲线。"""
    return cv2.LUT(img, gamma_lut(gamma))


src = read_color(DATA / "4.1.01.tiff")
results = {g: gamma_correct(src, g) for g in GAMMAS}
# [核心代码结束]


def save(path, img):
    """保存图像，兼容中文路径。"""
    cv2.imencode(path.suffix, img)[1].tofile(str(path))


def save_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(rows)
    for row in rows:
        print("  ".join(str(v) for v in row))


def show_grid(items, rows, cols, path, width=7.2):
    """按网格显示图像，每项为（标题, 图像）；灰度图固定按 0~255 显示。"""
    fig, axes = plt.subplots(rows, cols, squeeze=False,
                             figsize=(width, width / cols * rows * 1.12))
    for ax in axes.flat:                   # 去掉刻度，保留细边框
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set(color="#bbbbbb", lw=0.6)
    for k, (ax, (title, img)) in enumerate(zip(axes.flat, items)):
        if img.ndim == 3:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"({chr(97 + k)}) {title}", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def style(ax, xlabel, ylabel):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, fontsize=10, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=10, color=MUTED)


def figure_curves(path):
    """绘制五条伽马变换曲线，并在曲线旁直接标注参数。"""
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    for g, color in zip(GAMMAS, COLORS):
        ax.plot(np.arange(256), gamma_lut(g), color=color, lw=2,
                label=f"γ = {g}")
    style(ax, "输入灰度 r", "输出灰度 s")
    ax.set(xlim=(0, 255), ylim=(0, 255), aspect="equal")
    ax.set_xticks([0, 64, 128, 192, 255])
    ax.set_yticks([0, 64, 128, 192, 255])
    ax.legend(frameon=False, fontsize=10, loc="center left",
              bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    show_grid([("原图", src)] + [(f"γ = {g}", results[g]) for g in GAMMAS],
              2, 3, OUT / "fig1_gamma_results.png")
    figure_curves(OUT / "fig2_gamma_curves.png")
    rows = [["图像", "亮度均值", "标准差", "中值", "亮度低于64的像素比例"]]
    for name, img in [("原图", src)] + [(f"γ={g}", results[g]) for g in GAMMAS]:
        y = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        rows.append([name, f"{y.mean():.2f}", f"{y.std():.2f}",
                     f"{np.median(y):.0f}", f"{(y < 64).mean():.2%}"])
        if name != "原图":
            save(OUT / f"gamma_{name[2:]}.png", img)
    save_csv(OUT / "statistics.csv", rows)
    print("γ=1.0 与原图的最大灰度差：", cv2.absdiff(src, results[1.0]).max())
    print("r=46 的映射值：", {g: int(gamma_lut(g)[46]) for g in GAMMAS})


if __name__ == "__main__":
    main()
