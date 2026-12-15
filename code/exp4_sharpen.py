# -*- coding: utf-8 -*-
"""实验四：拉普拉斯锐化与 Canny 边缘检测
运行方式：python code/exp4_sharpen.py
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
OUT = ROOT / "output" / "exp4"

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
K4 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float64)   # 4 邻域
K8 = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], np.float64)   # 8 邻域


def laplacian_sharpen(img, kernel, c=1.0):
    """拉普拉斯锐化：g = f - c * lap（模板中心系数为负，故取减号）。"""
    f = img.astype(np.float64)
    lap = cv2.filter2D(f, cv2.CV_64F, kernel, borderType=cv2.BORDER_REPLICATE)
    return lap, np.clip(np.rint(f - c * lap), 0, 255).astype(np.uint8)


def canny_edges(img, low, high, sigma=1.0):
    """先高斯平滑抑制噪声，再进行 Canny 检测（梯度幅值取 L2 范数）。"""
    smooth = cv2.GaussianBlur(img, (5, 5), sigma)
    return cv2.Canny(smooth, low, high, apertureSize=3, L2gradient=True)


src = read_gray(DATA / "4.1.01.tiff")
lap4, sharp4 = laplacian_sharpen(src, K4)
lap8, sharp8 = laplacian_sharpen(src, K8)
THRESHOLDS = [(20, 60), (50, 120), (100, 200)]
edges = {t: canny_edges(src, *t) for t in THRESHOLDS}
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


def sharpness(img):
    """平均梯度幅值，用于衡量灰度变化的剧烈程度。"""
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1)
    return np.hypot(gx, gy).mean()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lap_show = np.clip(np.abs(lap4) * 3, 0, 255).astype(np.uint8)
    show_grid([("灰度原图", src), ("拉普拉斯响应绝对值（×3）", lap_show),
               ("4 邻域模板锐化", sharp4), ("8 邻域模板锐化", sharp8)],
              2, 2, OUT / "fig1_laplacian.png")
    show_grid([("灰度原图", src)] + [(f"Canny，阈值 {a}/{b}", e)
                                   for (a, b), e in edges.items()],
              2, 2, OUT / "fig2_canny.png")
    save(OUT / "laplacian_sharp4.png", sharp4)
    save(OUT / "laplacian_sharp8.png", sharp8)
    for (a, b), e in edges.items():
        save(OUT / f"canny_{a}_{b}.png", e)
    rows = [["图像", "平均梯度幅值", "标准差", "灰度为0或255的像素比例"]]
    for n, i in [("原图", src), ("4邻域锐化", sharp4), ("8邻域锐化", sharp8)]:
        rows.append([n, f"{sharpness(i):.2f}", f"{i.std():.2f}",
                     f"{((i == 0) | (i == 255)).mean():.2%}"])
    save_csv(OUT / "sharpen_statistics.csv", rows)
    save_csv(OUT / "canny_statistics.csv",
             [["低阈值/高阈值", "边缘像素数", "占全图比例"]] +
             [[f"{a}/{b}", int((e > 0).sum()), f"{(e > 0).mean():.2%}"]
              for (a, b), e in edges.items()])
    ref = cv2.Laplacian(src, cv2.CV_64F, ksize=1, borderType=cv2.BORDER_REPLICATE)
    print("自定义 4 邻域模板与 cv2.Laplacian 的最大差：", np.abs(ref - lap4).max())


if __name__ == "__main__":
    main()
