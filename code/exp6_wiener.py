# -*- coding: utf-8 -*-
"""实验六：维纳滤波图像复原
运行方式：python code/exp6_wiener.py
依赖：opencv-python、numpy、matplotlib
"""
from pathlib import Path
import csv

import cv2
import matplotlib
matplotlib.use("Agg")                      # 仅保存图片，不弹出窗口
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Experimental_Image_Dataset"
OUT = ROOT / "output" / "exp6"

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
def gaussian_psf(sigma):
    """高斯模糊点扩散函数（PSF），系数之和为 1。"""
    k = cv2.getGaussianKernel(2 * int(np.ceil(3 * sigma)) + 1, sigma)
    return k @ k.T


def motion_psf(length, angle):
    """匀速直线运动模糊 PSF：沿 angle（度）方向、长度为 length 的线段。"""
    psf = np.zeros((length, length))
    t = np.linspace(-(length - 1) / 2, (length - 1) / 2, length * 20)
    x = np.rint(t * np.cos(np.deg2rad(angle)) + (length - 1) / 2).astype(int)
    y = np.rint(-t * np.sin(np.deg2rad(angle)) + (length - 1) / 2).astype(int)
    np.add.at(psf, (y, x), 1)
    return psf / psf.sum()


def psf_to_otf(psf, shape):
    """补零并把 PSF 中心移到原点，再作 FFT 得到退化函数 H。"""
    h = np.zeros(shape)
    h[:psf.shape[0], :psf.shape[1]] = psf
    h = np.roll(h, (-(psf.shape[0] // 2), -(psf.shape[1] // 2)), axis=(0, 1))
    return np.fft.fft2(h)


def to_uint8(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def degrade(img, H, sigma_n, rng):
    """按 g = h * f + n 生成退化图像。"""
    blur = np.fft.ifft2(np.fft.fft2(img.astype(np.float64)) * H).real
    return to_uint8(blur + rng.normal(0, sigma_n, img.shape))


def wiener(g, H, K):
    """维纳滤波复原，K 近似噪声与图像的功率谱之比。"""
    W = np.conj(H) / (np.abs(H) ** 2 + K)
    return to_uint8(np.fft.ifft2(np.fft.fft2(g.astype(np.float64)) * W).real)


src = read_gray(DATA / "4.1.01.tiff")
rng = np.random.default_rng(2024)          # 固定随机种子，保证结果可重复
otf = {"高斯模糊": psf_to_otf(gaussian_psf(2.0), src.shape),
       "运动模糊": psf_to_otf(motion_psf(15, 30), src.shape)}
blurred = {n: degrade(src, H, 2.0, rng) for n, H in otf.items()}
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


def psnr(reference, image):
    """峰值信噪比（dB），数值越大表示越接近参考图像。"""
    mse = np.mean((reference.astype(np.float64) - image) ** 2)
    return 10 * np.log10(255 ** 2 / mse)



def figure_k(ks, curves, best, path):
    """绘制复原质量随 K 变化的曲线，并标出最大值。"""
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    for (n, ys), color in zip(curves.items(), COLORS):
        ax.semilogx(ks, ys, color=color, lw=2, label=n)
        ax.plot(best[n], max(ys), "o", ms=8, color=color, mec="white", mew=1.5)
    style(ax, "参数 K", "PSNR / dB")
    ax.xaxis.set_major_formatter(LogFormatter())
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ks = np.logspace(-5, 0, 51)            # 在对数网格上搜索 K
    curves = {n: [psnr(src, wiener(blurred[n], otf[n], k)) for k in ks]
              for n in otf}
    best = {n: ks[int(np.argmax(c))] for n, c in curves.items()}
    items, compare = [], []
    rows = [["退化类型", "退化图像", "K=0.00001", "最佳K复原", "K=1", "最佳K"]]
    for n, tag in [("高斯模糊", "gaussian"), ("运动模糊", "motion")]:
        res = wiener(blurred[n], otf[n], best[n])
        items += [("灰度原图", src), (n + "加噪声", blurred[n]), ("维纳滤波复原", res)]
        compare += [(f"{n}，K={k}", wiener(blurred[n], otf[n], v)) for k, v in
                    [("0.00001", 1e-5), (f"{best[n]:.4f}", best[n]), ("1", 1.0)]]
        rows.append([n, f"{psnr(src, blurred[n]):.2f}", f"{curves[n][0]:.2f}",
                     f"{max(curves[n]):.2f}", f"{curves[n][-1]:.2f}",
                     f"{best[n]:.4f}"])
        save(OUT / f"{tag}_blurred.png", blurred[n])
        save(OUT / f"{tag}_wiener.png", res)
    show_grid(items, 2, 3, OUT / "fig1_restoration.png")
    show_grid(compare, 2, 3, OUT / "fig2_k_comparison.png")
    figure_k(ks, curves, best, OUT / "fig3_k_curve.png")
    save_csv(OUT / "psnr.csv", rows)
    for n, H in otf.items():
        print(n, f"|H| 最小值 {np.abs(H).min():.2e}")


if __name__ == "__main__":
    main()
