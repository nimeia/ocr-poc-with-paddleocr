# OCR POC (CPU) — Tesseract + PaddleOCR

一个**纯 CPU** 的图片 OCR POC，支持在 **Windows / macOS** 运行，当前支持两种 OCR 引擎：

- **Tesseract**（系统安装，轻量；支持 `tessdata_fast/best` 目录切换）
- **PaddleOCR**（Python 推理；中文效果通常更好；首次运行会下载/加载模型，需要预热）

本项目提供：
- `run`：单次识别 / 批量目录识别（输出 JSON）
- `bench`：基准测试（默认 **预热 2 次不计入**，再跑 **10 次**输出平均耗时）
- `doctor`：环境自检

---

## 1. 环境准备

### 1.1 Python
建议 **Python 3.10+**。

创建虚拟环境并安装依赖（项目根目录）：

**Windows PowerShell**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r .\requirements.txt
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
pip install -r ./requirements.txt
```

> `requirements.txt` 只包含 Tesseract 路线的基础依赖。PaddleOCR 依赖较大，按下面“PaddleOCR 安装”单独安装。

---

## 2. 安装 Tesseract（Windows / macOS）

### 2.1 Windows 安装
推荐用 **winget**：

```powershell
winget install -e --id UB-Mannheim.TesseractOCR
```

验证：
```powershell
tesseract --version
tesseract --list-langs
```

如果提示找不到 `tesseract`，通常是 PATH 未生效：重开终端，或把安装目录（常见为 `C:\Program Files\Tesseract-OCR`）加入系统 Path。

---

### 2.2 macOS 安装
使用 Homebrew：

```bash
brew install tesseract
```

验证：
```bash
tesseract --version
tesseract --list-langs
```

---

## 3. 安装/添加中文语言包（chi_sim / chi_tra）

你在 Windows 上看到 `--list-langs` 只有 `eng` / `osd` 是正常情况：需要手动放置语言包（`.traineddata`）。

你有两种方式：

### 方式 A：放到系统 Tesseract 的 `tessdata`（需要管理员权限）
先找系统 `tessdata` 目录：你执行 `tesseract --list-langs` 时输出里会显示目录路径，例如：
`C:\Program Files\Tesseract-OCR\tessdata\`

然后下载并放进去（示例：使用 `tessdata_fast`，更快）：

```powershell
$td = "C:\Program Files\Tesseract-OCR\tessdata"

Invoke-WebRequest -Uri "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/chi_sim.traineddata" -OutFile "$td\chi_sim.traineddata"
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/chi_tra.traineddata" -OutFile "$td\chi_tra.traineddata"

tesseract --list-langs
```

---

### 方式 B：放到项目目录（推荐：免管理员权限，且便于切换 fast/best）
在项目根目录建立一个目录（例如 `./tessdata_fast/`），放入你需要的 `.traineddata`：

建议至少放：
- `eng.traineddata`
- `osd.traineddata`
- `chi_sim.traineddata`（简体）
- `chi_tra.traineddata`（繁体）

PowerShell 示例（下载 fast 版本）：
```powershell
mkdir .\tessdata_fast -Force | Out-Null

Invoke-WebRequest -Uri "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/eng.traineddata"     -OutFile ".\tessdata_fast\eng.traineddata"
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/osd.traineddata"     -OutFile ".\tessdata_fast\osd.traineddata"
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/chi_sim.traineddata" -OutFile ".\tessdata_fast\chi_sim.traineddata"
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/chi_tra.traineddata" -OutFile ".\tessdata_fast\chi_tra.traineddata"
```

然后运行时用 `--tessdata-dir` 指向这个目录（见后续示例）。

---

## 4. 运行示例

### 4.1 环境自检
```bash
python ./ocr_poc.py doctor
```

---

### 4.2 Tesseract：识别单张图片（默认引擎）
```bash
python ./ocr_poc.py run --in ./samples/test.png --out ./results/test_tess.json --lang "eng+chi_sim"
```

#### 使用 `tessdata_fast`（更快）
如果你采用“方式 B（项目目录）”：
```bash
python ./ocr_poc.py run --in ./samples/test.png --out ./results/test_fast.json \
  --lang "eng+chi_sim" --tessdata-mode fast --tessdata-dir ./tessdata_fast
```

> `--tessdata-mode` 仅用于记录/校验；真正决定加载哪个 traineddata 的是 `--tessdata-dir`（或环境变量）。
>
> 也可以用环境变量（更省事）：
> - `OCR_POC_TESSDATA_FAST_DIR=/path/to/tessdata_fast`
> - `OCR_POC_TESSDATA_BEST_DIR=/path/to/tessdata_best`

---

### 4.3 PaddleOCR：识别单张图片
#### 先安装 PaddleOCR（CPU）
PaddleOCR 在不同平台安装方式可能略有不同；通用流程是：
```bash
pip install paddlepaddle
pip install "paddleocr[all]"
```

#### 运行
```bash
python ./ocr_poc.py run --engine paddleocr --in ./samples/test.png --out ./results/test_paddle.json \
  --paddle-lang ch --paddle-model-preset mobile
```

**重要：布尔开关的写法**
- 这些选项是 **flag**（开关），不要写 `False` 当值传入。
- 开启：写 `--paddle-use-doc-orientation-classify`
- 关闭：不写（默认关闭），或者写 `--no-paddle-use-doc-orientation-classify`

例如开启方向相关模块（可能更稳，但可能更慢）：
```bash
python ./ocr_poc.py run --engine paddleocr --in ./samples/test.png --out ./results/test_paddle.json \
  --paddle-lang ch --paddle-model-preset mobile \
  --paddle-use-doc-orientation-classify \
  --paddle-use-textline-orientation
```

> PaddleOCR 第一次运行通常会下载/初始化模型，所以你看到耗时较大是正常的。

---

## 5. 基准测试（预热 2 次 + 测 10 次平均）

### 5.1 PaddleOCR（推荐用 bench 评估）
```bash
python ./ocr_poc.py bench --engine paddleocr --in ./samples/test.png \
  --paddle-lang ch --paddle-model-preset mobile
```

输出：
- 先显示 2 次 `WARM`（不计入）
- 再显示 10 次 `MEAS`（计入平均）
- 最后输出 `[BENCH-AVG] ...` 的平均耗时
- 同时写入 `*.bench_summary.json`

> PaddleOCR bench 采用单进程复用模型缓存。`run` 中如果你设置 `--workers > 1`，程序会自动强制回到 1（避免每个进程重复加载模型造成统计失真）。

---

### 5.2 Tesseract（说明）
```bash
python ./ocr_poc.py bench --engine tesseract --in ./samples/test.png --lang "eng+chi_sim"
```

说明：
- 当前 Tesseract 走 `pytesseract`（CLI 调用）路径；每次识别都会启动/调用 tesseract 进程，语言包加载成本会在每次迭代里体现。
- 如果你希望 Tesseract 也能“像 PaddleOCR 一样只加载一次模型再多次识别”，下一步建议加 `tesserocr`（in-process API）实现。

---

## 6. 输出格式（JSON）
`run/bench` 输出的 JSON 里核心字段：

- `meta`: 输入图片路径、宽高
- `engine`: 引擎信息（tesseract/paddleocr 的参数）
- `blocks`: 识别到的文本块（`text/conf/bbox`）
- `text`: 拼接后的全文
- `timing_ms`: 分阶段耗时（`read/preprocess/ocr/postprocess/...`）
- `errors/diagnostics`: 错误与诊断信息（例如引擎未安装/语言包缺失等）

---

## 7. 常见问题排查

### 7.1 `tesseract --list-langs` 只有 `eng/osd`
说明缺少中文语言包。按 “第 3 节”把 `chi_sim/chi_tra` 的 `.traineddata` 放到 `tessdata` 目录，或用 `--tessdata-dir` 指向项目目录。

### 7.2 `Got unexpected extra arguments (False False False)`
你把布尔 flag 当作“带值选项”传了。正确写法见 4.3。

### 7.3 PaddleOCR 运行很慢 / 卡在模型源检查
首次运行会下载/初始化模型，且可能做连通性检查。可尝试设置：
```bash
# Windows PowerShell
$env:DISABLE_MODEL_SOURCE_CHECK="True"
# macOS/Linux
export DISABLE_MODEL_SOURCE_CHECK=True
```

---

## 8. 快速确认（推荐步骤）
1) `python ocr_poc.py doctor`（确认 tesseract 可用）  
2) `python ocr_poc.py run --in ./samples/test.png --out ./results/test_tess.json --lang "eng+chi_sim"`  
3) `python ocr_poc.py bench --engine paddleocr --in ./samples/test.png --paddle-lang ch --paddle-model-preset mobile`
