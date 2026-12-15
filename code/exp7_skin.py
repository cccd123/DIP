# -*- coding: utf-8 -*-
"""实验七：基于彩色分层的人脸肤色分割
运行方式：python code/exp7_skin.py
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
OUT = ROOT / "output" / "exp7"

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
CENTER = (153, 102)                        # 肤色原型的 (Cr, Cb) 中心
WIDTH = (40, 50)                           # 彩色分层盒在 Cr、Cb 方向的宽度


def color_slice(img):
    """彩色分层：CrCb 落在以肤色原型为中心的矩形盒内的像素置 255。"""
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb).astype(np.int32)
    inside = [np.abs(ycc[:, :, k + 1] - CENTER[k]) <= WIDTH[k] // 2
              for k in range(2)]           # 不限制亮度 Y
    return np.where(inside[0] & inside[1], 255, 0).astype(np.uint8)


def refine(mask):
    """开运算去除细小误检，保留最大连通域，并填充其内部孔洞。"""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    _, lab, info, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    largest = 1 + int(np.argmax(info[1:, cv2.CC_STAT_AREA]))   # 0 号为背景
    region = np.where(lab == largest, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(np.zeros_like(mask), contours, -1, 255, cv2.FILLED)


def extract(img, mask, background=128):
    """掩膜内保留原色，掩膜外置为中性灰。"""
    return np.where(mask[:, :, None] > 0, img, background).astype(np.uint8)


src = read_color(DATA / "4.1.04.tiff")
raw_mask = color_slice(src)
face_mask = refine(raw_mask)
face = extract(src, face_mask)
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
    _, cr, cb = cv2.split(cv2.cvtColor(src, cv2.COLOR_BGR2YCrCb))
    show_grid([("原图", src), ("Cr 分量", cr), ("Cb 分量", cb),
               ("彩色分层初始掩膜", raw_mask), ("后处理掩膜", face_mask),
               ("提取结果", face)], 2, 3, OUT / "fig1_skin_segmentation.png")
    save(OUT / "raw_mask.png", raw_mask)
    save(OUT / "face_mask.png", face_mask)
    save(OUT / "face_extracted.png", face)

    # 选取 7×7 小块，记录各类区域的平均色度，用于检查阈值是否合理
    patches = {"左脸颊": (120, 145), "下巴": (150, 163), "颈部": (175, 170),
               "头发": (90, 120), "衬衫": (225, 190), "背景": (60, 110)}
    rows = [["区域（7×7）", "Cr 均值", "Cb 均值", "落入分层盒的像素比例"]]
    for n, (r, c) in patches.items():
        s = np.s_[r - 3:r + 4, c - 3:c + 4]
        rows.append([n, f"{cr[s].mean():.1f}", f"{cb[s].mean():.1f}",
                     f"{(raw_mask[s] > 0).mean():.0%}"])
    save_csv(OUT / "patch_chroma.csv", rows)
    n_raw = cv2.connectedComponents(raw_mask, connectivity=8)[0] - 1
    print(f"初始掩膜：{np.count_nonzero(raw_mask)} 像素，"
          f"{np.mean(raw_mask > 0):.2%}，连通域 {n_raw} 个")
    print(f"后处理掩膜：{np.count_nonzero(face_mask)} 像素，"
          f"{np.mean(face_mask > 0):.2%}")
    x, y, w, h = cv2.boundingRect(face_mask)
    print(f"外接矩形：x={x}, y={y}, 宽={w}, 高={h}")


if __name__ == "__main__":
    main()
