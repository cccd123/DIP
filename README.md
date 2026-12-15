# 数字图像处理实验（DIP）

7 个独立的 Python 实验：输入图像 → 图像处理 → PNG 图表与 CSV 指标。保留原有算法，新增统一入口、固定依赖、VS Code 配置和自动测试；实验六仅调整对数坐标刻度格式，避免字体缺失导致负指数显示异常。

## 1. 目录与工程约定

```text
DIP/
├── code/                         # 7 个实验脚本，各自独立运行
├── Experimental_Image_Dataset/  # 输入图像：4.1.01.tiff、4.1.04.tiff
├── output/                       # 运行结果，按 exp1～exp7 分目录
├── tests/                        # 入口、算法不变量和结果校验
├── .vscode/                      # 解释器、F5 调试、任务配置
├── run_all.py                    # 一次运行全部或指定实验
├── requirements.txt             # 固定第三方依赖版本
├── .gitignore                    # 排除虚拟环境和本地原始材料
├── .gitattributes                # 统一文本换行，明确二进制文件
└── README.md                     # 操作说明
```

本机额外有 `local_only/`：完整原始解压内容、ZIP 和 Word 报告均保留在此，不上传 GitHub；克隆仓库时没有这个目录。

- **职责清晰**：代码、输入、输出、测试、编辑器配置分开，不把临时文件混入源码。
- **可复现**：依赖固定；噪声实验使用原有固定随机种子 2024；路径按脚本位置计算。
- **隔离运行**：统一入口使用当前解释器启动独立子进程，实验失败立即停止并返回非零退出码。
- **可验证**：先运行实验，再校验结果和关键数学性质；不引入额外测试框架。
- **提交边界**：上传源码、输入、结果和说明；不上传虚拟环境、凭据、报告和压缩包。

## 2. 在 Windows VS Code 上运行

### 本机首次打开

1. VS Code → **文件 → 打开文件夹** → 选择 `D:\DIP`，不要只打开单个脚本。
2. 安装 Microsoft **Python** 扩展；本机已有 Python、Pylance 和调试扩展。
3. 选择 **终端 → 新建终端**，下面命令适用于默认 PowerShell：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_all.py
```

如果本机环境已经准备好，只需执行第三条命令。无需激活虚拟环境，也无需更改 PowerShell 执行策略。

4. `Ctrl+Shift+P` → **Python: Select Interpreter（选择解释器）** → 选择 `.venv\Scripts\python.exe`。如列表未出现，选择“输入解释器路径”，填入 `D:\DIP\.venv\Scripts\python.exe`。
5. 按 **F5**，选择 **DIP：运行全部实验**；或按 **Ctrl+Shift+B** 执行默认运行任务。
6. 在 `output/exp1/`～`output/exp7/` 查看 PNG 和 CSV。代码仅保存图片，不会弹出图像窗口。

如需单独运行实验二：

```powershell
.\.venv\Scripts\python.exe run_all.py --experiment 2
```

调试单个实验：先打开 `code/exp2_gamma.py`，再选择 **DIP：调试当前实验**，设置断点后按 F5。

### 从 GitHub 在另一台电脑开始

```powershell
git clone https://github.com/cccd123/DIP.git
cd DIP
code .
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_all.py
```

已安装并验证：Windows、Python 3.12.10、NumPy 1.26.4、OpenCV 4.11.0.86、Matplotlib 3.9.4。首次使用另一台电脑时，先安装 Python 3.12（含 Python Launcher）；当前固定依赖组合不适用于 Python 3.13 及以上。

## 3. 实验索引

| 编号 | 脚本 | 内容 | 输入 | 输出目录 |
|---|---|---|---|---|
| 1 | `code/exp1_histogram.py` | 直方图均衡化与规定化 | 4.1.01、4.1.04 | `output/exp1/` |
| 2 | `code/exp2_gamma.py` | 伽马校正 | 4.1.01 | `output/exp2/` |
| 3 | `code/exp3_denoise.py` | 高斯、椒盐噪声与滤波 | 4.1.01 | `output/exp3/` |
| 4 | `code/exp4_sharpen.py` | 拉普拉斯锐化与 Canny 边缘 | 4.1.01 | `output/exp4/` |
| 5 | `code/exp5_frequency.py` | 频率域低通与高通滤波 | 4.1.01 | `output/exp5/` |
| 6 | `code/exp6_wiener.py` | 维纳滤波复原与 K 参数比较 | 4.1.01 | `output/exp6/` |
| 7 | `code/exp7_skin.py` | 彩色分层与肤色分割 | 4.1.04 | `output/exp7/` |

每次运行会覆盖对应 `output/exp编号/` 中的同名结果；本机原始结果仍在 `local_only/original_extracted/DIP_Labs_code/output/`。

## 4. 测试与验收

在项目根目录执行：

```powershell
.\.venv\Scripts\python.exe run_all.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

测试覆盖：全部实验执行顺序、单实验选择、失败停止、非法参数拒绝；51 个结果文件的数量与可读性、CSV 结构；均衡化与 OpenCV 一致、γ=1 恒等变换和 LUT 单调性、FFT 逆变换及高低通互补、维纳复原 PSNR 改善。

也可通过 **终端 → 运行任务 → DIP：测试（先运行全部实验）** 一次运行和测试。

## 5. 以后如何更新 GitHub

在 VS Code 终端执行，先检查再提交，只添加准备公开的文件：

```powershell
git status
git diff
git add code tests run_all.py requirements.txt README.md .vscode .gitignore .gitattributes
# 如果确实要同步新生成的实验结果，再执行：git add output
git commit -m "Update image processing experiments"
git push
```

不要将访问令牌写进代码、说明或 Git 远程地址。仓库公开意味着所有人都能下载代码与输入图片；输入图片来自原始实验材料，本工程不额外授予其版权或再分发许可。

## 6. 常见问题

- **`No module named cv2/numpy/matplotlib`**：用 `.venv\Scripts\python.exe -m pip install -r requirements.txt` 安装依赖，并确认 VS Code 选择同一个解释器。
- **找不到图片**：保留输入目录及两个 `.tiff` 文件名；不要把脚本单独移到别处。
- **中文图表变成方框**：Windows 通常自带 Microsoft YaHei；缺少中文字体的其他系统需安装代码字体列表中的中文字体。
- **看不到图片窗口**：这是正常行为，双击 `output/` 中的 PNG 查看。
- **结果测试失败且提示文件不足**：先完整运行 `run_all.py`，不要中途关闭终端。
- **运行按钮用了其他 Python**：重新执行“Python: Select Interpreter”，必要时重开终端。
- **`git push` 出现 TLS 握手超时**：本机代理的 TUN 模式可能接管代理自身出站连接；先在现有代理客户端修正路由或临时关闭 TUN，再执行 `git push`。首次上传使用绑定本机网卡的 GitHub HTTPS API，未修改系统代理或 Git 全局设置。
