# -*- coding: utf-8 -*-
"""实验三：图像噪声去除
运行方式：python code/exp3_denoise.py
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
OUT = ROOT / "output" / "exp3"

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
def add_gaussian(img, sigma, rng):
    """叠加均值为 0、标准差为 sigma 的高斯噪声。"""
    noisy = img.astype(np.float64) + rng.normal(0, sigma, img.shape)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def add_salt_pepper(img, density, rng):
    """加入椒盐噪声，黑点与白点各占 density 的一半。"""
    noisy, p = img.copy(), rng.random(img.shape)
    noisy[p < density / 2] = 0
    noisy[p > 1 - density / 2] = 255
    return noisy


def order_filters(img, size=3, trim=2):
    """将邻域像素排序，由排序结果得到各统计排序滤波输出。"""
    pad = size // 2
    ext = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    win = np.lib.stride_tricks.sliding_window_view(ext, (size, size))
    z = np.sort(win.reshape(*img.shape, -1), axis=2).astype(np.float64)
    out = {
        "修正阿尔法均值": z[:, :, trim:-trim].mean(axis=2),  # 去掉两端各 trim 个值
        "中点滤波": (z[:, :, 0] + z[:, :, -1]) / 2,
        "最大值滤波": z[:, :, -1],
        "最小值滤波": z[:, :, 0],
    }
    return {k: np.rint(v).astype(np.uint8) for k, v in out.items()}


src = read_gray(DATA / "4.1.01.tiff")
rng = np.random.default_rng(2024)          # 固定随机种子，保证结果可重复
noisy = {"高斯噪声": add_gaussian(src, 20, rng),
         "椒盐噪声": add_salt_pepper(src, 0.10, rng)}
restored = {name: {"中值滤波": cv2.medianBlur(img, 3), **order_filters(img)}
            for name, img in noisy.items()}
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


def psnr(reference, image):
    """峰值信噪比（dB），数值越大表示越接近参考图像。"""
    mse = np.mean((reference.astype(np.float64) - image) ** 2)
    return 10 * np.log10(255 ** 2 / mse)



def main():
    OUT.mkdir(parents=True, exist_ok=True)
    show_grid([("灰度原图", src)] + list(noisy.items()), 1, 3,
              OUT / "fig1_noisy.png")
    for k, (name, tag) in enumerate([("高斯噪声", "gaussian"),
                                     ("椒盐噪声", "salt_pepper")], 2):
        show_grid([(f"含{name}图像", noisy[name])] + list(restored[name].items()),
                  2, 3, OUT / f"fig{k}_{tag}_filtered.png")
        save(OUT / f"{tag}_noisy.png", noisy[name])
        save(OUT / f"{tag}_median.png", restored[name]["中值滤波"])
        save(OUT / f"{tag}_alpha_trimmed.png", restored[name]["修正阿尔法均值"])
    rows = [["处理方法", "高斯噪声 PSNR/dB", "椒盐噪声 PSNR/dB"],
            ["未滤波"] + [f"{psnr(src, n):.2f}" for n in noisy.values()]]
    for m in restored["高斯噪声"]:
        rows.append([m] + [f"{psnr(src, restored[n][m]):.2f}" for n in noisy])
    save_csv(OUT / "psnr.csv", rows)
    sp = noisy["椒盐噪声"]
    print(f"实际椒盐噪声：黑点 {((sp == 0) & (src != 0)).mean():.2%}，"
          f"白点 {((sp == 255) & (src != 255)).mean():.2%}")


if __name__ == "__main__":
    main()
