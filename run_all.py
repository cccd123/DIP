import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
EXPERIMENTS = (
    "exp1_histogram.py",
    "exp2_gamma.py",
    "exp3_denoise.py",
    "exp4_sharpen.py",
    "exp5_frequency.py",
    "exp6_wiener.py",
    "exp7_skin.py",
)


def main():
    parser = argparse.ArgumentParser(description="运行数字图像处理实验")
    parser.add_argument("--experiment", type=int, choices=range(1, 8),
                        help="只运行指定实验（1–7）；默认运行全部实验")
    args = parser.parse_args()
    scripts = (EXPERIMENTS[args.experiment - 1],) if args.experiment else EXPERIMENTS
    env = {**os.environ, "PYTHONUTF8": "1"}

    for script in scripts:
        print(f"\n>>> {script}", flush=True)
        result = subprocess.run([sys.executable, "-u", str(ROOT / "code" / script)],
                                cwd=ROOT, env=env)
        if result.returncode:
            print(f"实验失败：{script}（退出码 {result.returncode}）", file=sys.stderr)
            return result.returncode

    print(f"\n成功完成 {len(scripts)} 个实验，结果保存在：{ROOT / 'output'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
