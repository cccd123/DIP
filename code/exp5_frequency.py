# -*- coding: utf-8 -*-
"""实验五：频率域低通与高通滤波
运行方式：python code/exp5_frequency.py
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
OUT = ROOT / "output" / "exp5"

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "PingFang SC",
                                   "Noto Sans CJK SC", "Noto Sans CJK JP"]
plt.rcParams["axes.unicode_minus"] = False
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]


def read_gray(path):
    """读取图像并转换为 8 位灰度图，兼容中文路径。"""
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取图像：{path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# [核心代码开始]
D0 = 30                                    # 截止频率（频谱平面上的像素距离）


def distance_map(shape):
    """计算频谱各点到中心（零频率）的距离 D(u, v)。"""
    rows, cols = shape
    v = np.arange(rows) - rows // 2
    u = np.arange(cols) - cols // 2
    return np.hypot(v[:, None], u[None, :])


def log_spectrum(F, peak):
    """对数压缩幅度谱，以原图频谱的最大值统一归一化便于比较。"""
    return np.rint(np.log1p(np.abs(F)) / peak * 255).astype(np.uint8)


def inverse(F):
    """移回零频率并作逆变换，取实部得到空间域结果。"""
    return np.fft.ifft2(np.fft.ifftshift(F)).real


src = read_gray(DATA / "4.1.01.tiff")
F = np.fft.fftshift(np.fft.fft2(src.astype(np.float64)))   # FFT 并中心化
D = distance_map(src.shape)
H_low = np.exp(-D ** 2 / (2 * D0 ** 2))    # 高斯低通滤波器
H_high = 1 - H_low                         # 高斯高通滤波器

low, high = inverse(F * H_low), inverse(F * H_high)
low_img = np.clip(np.rint(low), 0, 255).astype(np.uint8)
high_img = np.clip(np.rint(high + 128), 0, 255).astype(np.uint8)  # 偏移显示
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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    peak = np.log1p(np.abs(F)).max()
    show_grid([("灰度原图", src), ("中心化对数幅度谱", log_spectrum(F, peak))],
              1, 2, OUT / "fig1_spectrum.png", width=6.0)
    show_grid([("高斯低通滤波器", np.rint(H_low * 255)),
               ("低通滤波后频谱", log_spectrum(F * H_low, peak)),
               ("低通滤波结果", low_img),
               ("高斯高通滤波器", np.rint(H_high * 255)),
               ("高通滤波后频谱", log_spectrum(F * H_high, peak)),
               ("高通滤波结果（+128 显示）", high_img)],
              2, 3, OUT / "fig2_filtering.png")
    save(OUT / "lowpass.png", low_img)
    save(OUT / "highpass_offset128.png", high_img)
    energy = np.sum(np.abs(F) ** 2)
    rows = [["图像", "均值", "标准差", "频谱能量占原图比例"]]
    for n, g, H in [("原图", src, 1), ("低通滤波结果", low, H_low),
                    ("高通滤波结果", high, H_high)]:
        rows.append([n, f"{abs(g.mean()):.2f}", f"{g.std():.2f}",
                     f"{np.sum(np.abs(F * H) ** 2) / energy:.2%}"])
    save_csv(OUT / "statistics.csv", rows)
    print(f"FFT 逆变换最大误差：{np.abs(inverse(F) - src).max():.2e}")
    print(f"低通与高通结果之和同原图的最大误差：{np.abs(low + high - src).max():.2e}")


if __name__ == "__main__":
    main()
