# -*- coding: utf-8 -*-
"""实验一：直方图均衡化与直方图规定化
运行方式：python code/exp1_histogram.py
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
OUT = ROOT / "output" / "exp1"
LEVELS = 256                               # 8 位图像的灰度级数

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "PingFang SC",
                                   "Noto Sans CJK SC", "Noto Sans CJK JP"]
plt.rcParams["axes.unicode_minus"] = False


# [核心代码开始]
def read_color(path):
    """读取彩色图像（BGR），兼容中文路径。"""
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取图像：{path}")
    return img


def gray_cdf(channel):
    """统计灰度直方图，并计算归一化累积分布函数。"""
    hist = np.bincount(channel.ravel(), minlength=LEVELS)
    return hist, np.cumsum(hist) / channel.size


def equalize_lut(channel):
    """直方图均衡化：由累积直方图构造灰度映射表。"""
    cum = np.cumsum(np.bincount(channel.ravel(), minlength=LEVELS))
    cmin = cum[cum > 0][0]                 # 最小灰度级的累积像素数
    lut = (cum - cmin) / (channel.size - cmin) * (LEVELS - 1)
    return np.clip(np.rint(lut), 0, LEVELS - 1).astype(np.uint8)


def specify_lut(source, reference):
    """直方图规定化：为每个 r 寻找使 |G(z)-F(r)| 最小的 z。"""
    _, f = gray_cdf(source)
    _, g = gray_cdf(reference)
    return np.abs(g[None, :] - f[:, None]).argmin(axis=1).astype(np.uint8)


def apply_on_luma(img, lut_func):
    """只变换 YCrCb 的亮度通道 Y，保持 Cr、Cb 色度通道不变。"""
    y, cr, cb = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb))
    y_new = cv2.LUT(y, lut_func(y))        # 查表完成逐像素灰度映射
    out = cv2.cvtColor(cv2.merge([y_new, cr, cb]), cv2.COLOR_YCrCb2BGR)
    return out, y_new


src = read_color(DATA / "4.1.01.tiff")     # 待处理图像
ref = read_color(DATA / "4.1.04.tiff")     # 规定化参考图像
y_src = cv2.cvtColor(src, cv2.COLOR_BGR2YCrCb)[:, :, 0]
y_ref = cv2.cvtColor(ref, cv2.COLOR_BGR2YCrCb)[:, :, 0]

img_eq, y_eq = apply_on_luma(src, equalize_lut)
img_sp, y_sp = apply_on_luma(src, lambda y: specify_lut(y, y_ref))
# [核心代码结束]


def stats(y):
    """亮度均值、标准差、中值、实际占用灰度级数，以及与参考 CDF 的最大差值。"""
    hist, cdf = gray_cdf(y)
    return [y.mean(), y.std(), np.median(y), np.count_nonzero(hist),
            np.abs(cdf - gray_cdf(y_ref)[1]).max()]


def save(path, img):
    cv2.imencode(path.suffix, img)[1].tofile(str(path))


INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def figure_pair(items, path):
    """上行显示图像，下行显示对应的亮度直方图（两图纵轴一致）。"""
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), sharey="row",
                             gridspec_kw={"height_ratios": [1.75, 1]})
    for k, (title, img, y) in enumerate(items):
        axes[0, k].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[0, k].set_title(f"({'ab'[k]}) {title}", fontsize=11, color=INK)
        axes[0, k].axis("off")
        ax = axes[1, k]
        ax.bar(np.arange(LEVELS), gray_cdf(y)[0], width=1.0, color="#257de0")
        ax.set_title(f"({'cd'[k]}) {title}的亮度直方图", fontsize=11, color=INK)
        ax.set_xlim(0, 255)
        ax.set_xticks([0, 64, 128, 192, 255])
        ax.set_xlabel("亮度级", fontsize=10, color=MUTED)
        style(ax)
    axes[1, 0].set_ylabel("像素数", fontsize=10, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def figure_cdf(path):
    """比较处理前后亮度的累积分布函数。"""
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for name, y, color, ls, lw in [
            ("原图", y_src, "#257de0", "-", 2),
            ("均衡化结果", y_eq, "#f47230", "-", 2),
            ("规定化结果", y_sp, "#00b894", "-", 3),
            ("参考图像", y_ref, INK, "--", 1.2)]:
        ax.step(np.arange(LEVELS), gray_cdf(y)[1], where="post",
                color=color, ls=ls, lw=lw, label=name)
    ax.set(xlim=(0, 255), ylim=(0, 1.02))
    ax.set_xticks([0, 64, 128, 192, 255])
    ax.set_xlabel("亮度级", fontsize=10, color=MUTED)
    ax.set_ylabel("累积概率", fontsize=10, color=MUTED)
    style(ax)
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / "equalized.png", img_eq)
    save(OUT / "specified.png", img_sp)
    figure_pair([("原图", src, y_src), ("均衡化结果", img_eq, y_eq)],
                OUT / "fig1_equalization.png")
    figure_pair([("参考图像", ref, y_ref), ("规定化结果", img_sp, y_sp)],
                OUT / "fig2_specification.png")
    figure_cdf(OUT / "fig3_cdf.png")

    rows = [(n, *stats(y)) for n, y in [("原图", y_src), ("均衡化结果", y_eq),
                                        ("规定化结果", y_sp), ("参考图像", y_ref)]]
    with open(OUT / "statistics.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["图像", "均值", "标准差", "中值", "占用灰度级数", "与参考CDF最大差"])
        for n, m, s, med, lv, d in rows:
            w.writerow([n, f"{m:.2f}", f"{s:.2f}", f"{med:.0f}", lv, f"{d:.4f}"])
            print(f"{n}: 均值={m:.2f} 标准差={s:.2f} 中值={med:.0f} "
                  f"灰度级数={lv} 与参考CDF最大差值={d:.4f}")
    # 与 OpenCV 内置函数对照，检验自编均衡化程序
    diff = cv2.absdiff(y_eq, cv2.equalizeHist(y_src)).max()
    print(f"自编均衡化与 cv2.equalizeHist 的最大灰度差：{diff}")


if __name__ == "__main__":
    main()
