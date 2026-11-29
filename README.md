# Comfyui-talkinghead（中文版）

一张人物照片 + 一段语音，生成带口型同步（lip-sync）的 talking-head 视频的 ComfyUI 自定义节点。
推理仅使用 PyTorch，不依赖 TensorRT / ONNX Runtime / Core ML；设备自动选择（有 CUDA 用 CUDA，否则用 CPU）。

> 本仓库为 [knishika62/Comfyui-talkinghead](https://github.com/knishika62/Comfyui-talkinghead) 的中文分支：完整翻译原文档，并补充了 **Windows 便携版 + 国内网络环境的安装要点**（见 [安装要点](#安装要点windows-便携版--国内网络)）。

## 目录

- [概览](#概览)
- [上游项目](#上游项目)
- [节点说明](#节点说明-talkinghead-photo--audio--video)
- [工作流示例](#工作流示例)
- [安装](#安装)
- [安装要点（Windows 便携版 / 国内网络）](#安装要点windows-便携版--国内网络)
- [TTS 说明](#tts-说明)
- [注意事项](#注意事项)
- [许可证](#许可证)

## 概览

- **输入**：人物照片（必填）、台词语音（可选）
- **无语音时**：用文本经 TTS 朗读，支持英语和中文普通话（男女声均有多个音色可选）
- **输出**：带音频的视频（另外还输出 `frames` 和 `audio`）
- **模型权重**：首次运行时自动下载，保存在本文件夹的 `weights/` 内

## 上游项目

本节点是对以下项目的封装，模型与推理代码来自上游：

- 主体：[Ampixa/talkinghead](https://github.com/Ampixa/talkinghead)（Apache-2.0）
- 权重：[ampixa/talkinghead（Hugging Face）](https://huggingface.co/ampixa/talkinghead)
- TTS：[hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)（Apache-2.0），经 [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx) 使用

## 节点说明：`Talkinghead (photo + audio → video)`

节点分类为 `talkinghead`。

| 输入 | 说明 |
|---|---|
| `image`（必填） | 人物照片。若输入多张，仅使用第 1 张 |
| `audio`（可选） | 自备台词语音。连接后 `text` 与 `voice` 将被忽略 |
| `text` / `voice` / `tts_speed` | 无语音时的 TTS。`voice` 可选英语 female / male，或中文 `zh_*`（男女各 4 种） |
| `renderer` | `full`（高质量）或 `realtime`（轻量、快速） |
| `emotion` | 表情：default, neutral, happy, sad, angry, disgust, fear, surprise, contempt |
| `head_motion` | 头部动作幅度。0 为静止，1.5 为较明显 |
| `gestures` | `auto` 时随语音节奏加入点头、倾斜 |
| `seed` | 相同输入 + 相同 seed 可复现同一视频 |
| `keep_loaded` | 是否将模型常驻显存，供下次运行复用 |
| `output_frames` | 默认关闭。是否把全部帧作为 IMAGE 返回；**只用 video 输出时务必保持关闭**，否则长视频会占用数 GB 内存导致 OOM |
| `lip_gain` | 嘴部开合强度，默认 1.8。模型默认（1.0）常导致嘴唇几乎不动、像在舌头里发声；1.8 口型明显；超过 2.5 可能失真 |

输出为 `video`（VIDEO，含音频）、`frames`（IMAGE，25fps）、`audio`（AUDIO）。旧版 ComfyUI 无 VIDEO 类型时，仅输出 `frames` 和 `audio`。

## 工作流示例

最小结构：Load Image → Talkinghead → Save Video。不接 `audio` 时，会用 TTS 朗读 `text`。

![workflow](docs/workflow.jpg)

## 安装

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/pixelaigc/Comfyui-talkinghead Comfyui-talkinghead
cd Comfyui-talkinghead
pip install --no-deps git+https://github.com/Ampixa/talkinghead   # 主体，不加依赖约束（避免破坏 ComfyUI 的 torch / numpy）
pip install -r requirements.txt
```

`pip` 请在与 ComfyUI 本体**相同的 Python 环境**中执行，安装完成后重启 ComfyUI。

如已有完整的权重目录，可将环境变量 `AMPIXA_TH_WEIGHTS` 指向该目录。

## 安装要点（Windows 便携版 / 国内网络）

> 这一节是本中文分支新增的内容，来自 Windows 便携版（windows-standalone-build）+ Python 3.13 环境的实际安装排错。原版 README 未覆盖这些坑。若你用的是 Linux / macOS 或非便携版环境，按上面的「安装」章节操作即可。

### 1. 必须用 ComfyUI 自带的 Python

便携版（Windows portable / standalone）的 `pip` 要用内嵌 Python 调用，**不要**用系统的 `python` / `pip`，否则包装到了别处，ComfyUI 启动时依然报 `ModuleNotFoundError`。

设 ComfyUI 根目录为 `<ComfyUI>`，其内嵌 Python 通常在 `<ComfyUI>/../python_embeded/python.exe`（独立版常见布局）。所有安装命令统一写成：

```bat
"<PYTHON_EMBEDED>\python.exe" -m pip install <包名>
```

### 2. 依赖要分装，不要一次性全装

`requirements.txt` 里包含 `mediapipe`，而 `mediapipe` 默认会拉 `opencv-contrib-python`，它尝试覆盖 ComfyUI 已有的 `cv2.pyd`，导致 `WinError 5 拒绝访问`，并且**整批安装回滚**——表现为别的包也一起没装上。正确做法是分步安装：

```bat
REM 1) 主体（--no-deps 避免覆盖 torch / numpy）
"<PYTHON_EMBEDED>\python.exe" -m pip install --no-deps git+https://github.com/Ampixa/talkinghead

REM 2) TTS（英文；中文音色还需第 6 节的 misaki[zh]）
"<PYTHON_EMBEDED>\python.exe" -m pip install "kokoro-onnx>=0.6.1"

REM 3) 音频依赖（单独装）
"<PYTHON_EMBEDED>\python.exe" -m pip install librosa

REM 4) mediapipe（--no-deps，保护现有 cv2）
"<PYTHON_EMBEDED>\python.exe" -m pip install --no-deps mediapipe

REM 5) 其余轻量依赖
"<PYTHON_EMBEDED>\python.exe" -m pip install scipy einops imageio imageio-ffmpeg huggingface_hub
```

> 若你的环境本就没有 opencv，可去掉 `--no-deps` 让 pip 自动装齐；但**已有可用 cv2 时务必用 `--no-deps`**。

### 3. pip 源：kokoro-onnx 用阿里云镜像

`kokoro-onnx` 在部分国内 PyPI 镜像（如清华源）上可能显示 "No matching distribution found"，而官方 PyPI 和阿里云镜像有 0.6.1。可指定镜像：

```bat
"<PYTHON_EMBEDED>\python.exe" -m pip install "kokoro-onnx>=0.6.1" -i https://mirrors.aliyun.com/pypi/simple/
```

`kokoro-onnx` 是纯 Python 包，兼容 Python 3.10–3.13；依赖 `onnxruntime`（CPU 版即可）、`espeakng-loader`、`phonemizer` 等，pip 会自动装齐。**中文音色还需另外安装 `misaki[zh]`**（见 [中文普通话音色](#中文普通话音色v11-zh-专用模型) 一节）。

### 4. 模型权重：国内用 HF 镜像预下载

节点首次运行会自动从 Hugging Face 下载两类权重。国内直连 huggingface.co 经常失败或极慢，建议用镜像 `https://hf-mirror.com` 预先下载：

```bat
set HF_ENDPOINT=https://hf-mirror.com
```

| 权重 | 用途 | 目标目录 | 大小 |
|---|---|---|---|
| `kokoro-v1.0.onnx`、`voices-v1.0.bin`（英语） | TTS（节点自动从 GitHub release 下载，国内通常直连可用） | `<节点目录>/weights/kokoro/` | 约 311 MB + 27 MB |
| `kokoro-v1.1-zh.onnx`、`voices-v1.1-zh.bin`、`config-zh.json`（中文） | 中文 TTS（节点按音色自动下载；`config-zh.json` 走 HF 镜像） | `<节点目录>/weights/kokoro/` | 约 311 MB + 52 MB + 3 KB |
| `ampixa/talkinghead` 的 `common/*`、`full/*`、`MANIFEST.json` | 数字人渲染（HF 下载） | `<节点目录>/weights/talkinghead/` | 约 265 MB（全部权重约 0.55 GB） |

预下载 HF 权重的 Python 示例（用内嵌 Python 执行）：

```python
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="ampixa/talkinghead",
    revision="4b65dd2b5df7c69264302a086d09dd999f26a185",
    allow_patterns=["common/*", "full/*", "MANIFEST.json"],  # renderer=full + PyTorch 只需这两组
    local_dir=r"<节点目录>\weights\talkinghead",
)
```

若改用 `renderer=realtime`，把 `allow_patterns` 换成 `common/*`、`realtime/*`、`MANIFEST.json`。
已有完整权重目录时，设置环境变量 `AMPIXA_TH_WEIGHTS` 指向它即可跳过下载。

### 5. 按报错顺序排查

依赖缺失会一层层暴露，每次重启只报下一个。若安装后仍报错，按以下顺序对照：

| 报错关键词 | 缺什么 | 修复 |
|---|---|---|
| `No module named 'kokoro_onnx'` | TTS 包 | 见第 3 节 |
| `ampixa_talkinghead is not installed` | 主体包 | 见第 2 节第 1 步 |
| `No module named 'librosa'` | 音频依赖 | `pip install librosa` |
| `No module named 'mediapipe'` | 人脸检测 | `pip install --no-deps mediapipe` |
| 下载超时 / HF 连接失败 | 权重 | 见第 4 节 |
| `DefaultCPUAllocator: not enough memory: you tried to allocate ... bytes`（报在 `nodes.py` 的 `torch.from_numpy(frames)`） | **CPU 内存**不足，不是显存。`frames` 输出把整段视频解码成 float32，396 帧就要 ~7 GB | 保持 `output_frames=false`；只用 `video` 输出即可。确需 `frames` 时缩短视频或增大页面文件 |

全部装完后，可用下面的命令一次性自检（把路径替换为你的实际路径）：

```bat
"<PYTHON_EMBEDED>\python.exe" -c "import cv2, librosa, mediapipe, kokoro_onnx, onnxruntime; from ampixa_talkinghead import Avatar, renderers; print('all deps OK')"
```

> 实测环境：ComfyUI 0.45.3 / Python 3.13.14 / PyTorch 2.14.1+cu130 / Windows；`cv2` 5.0.0 未被破坏，`onnxruntime` 1.31.1（CPU）正常。

## TTS 说明

- **采用模型**：[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)。英语女声 `af_heart`、男声 `am_michael`；中文普通话女声 4 个、男声 4 个（见下表）。
- **运行方式**：经 [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx)，在 onnxruntime 的 **CPU** 上运行。
- **为何不用官方 `kokoro` 包**：官方包在 Python 3.13+ 上无法安装（其依赖 `misaki` 仅支持到 3.12），因此改用 `kokoro-onnx`，模型与音色相同。`kokoro-onnx` 不需要 torch / spacy / transformers，对 ComfyUI 环境影响更小。
- **为何固定用 CPU**：若环境装了 `onnxruntime-gpu`，`kokoro-onnx` 会尝试包括 TensorRT 在内的全部 provider；TensorRT 的 DLL 缺失时会导致整个 ComfyUI 进程崩溃。TTS 很轻，CPU 足够。视频生成走 PyTorch（CUDA），与 TTS 设置无关。
- **模型文件（双模型）**：首次运行时自动下载到 `weights/kokoro/`。
  - 英语：`kokoro-v1.0.onnx`（311 MB）+ `voices-v1.0.bin`（27 MB）
  - 中文：`kokoro-v1.1-zh.onnx`（311 MB）+ `voices-v1.1-zh.bin`（52 MB）+ `config-zh.json`（中文词表，来自 HF 镜像）
  - 两个模型**按需分别加载、各自缓存**，只跑一种语言时不会都占内存。

### 中文普通话音色（v1.1-zh 专用模型）

**为什么必须用 v1.1-zh**：英文 v1.0 模型的词表只有 114 个音素、**不含声调数字**。若把中文音色塞进 v1.0，espeak 生成的声调（`ni2`、`kɑu5`）会被词表全部过滤掉，语音变得非常生硬、像机器人。v1.1-zh 模型的词表有 171 个音素、含声调 1-5，中文自然度显著提升。

节点按音色 ID 前缀自动路由：`z*` → v1.1-zh + misaki 中文 G2P + 中文词表；其余 → v1.0 + espeak `en-us`。**下拉框选项名保持不变**，工作流无需改动。选中文音色时 `text` 请填中文。

| 下拉框选项 | 内部音色 ID（v1.1-zh） | 性别 |
|---|---|---|
| `zh_female_xiaobei` | `zf_001` | 女 |
| `zh_female_xiaoni` | `zf_002` | 女 |
| `zh_female_xiaoxiao` | `zf_003` | 女 |
| `zh_female_xiaoyi` | `zf_004` | 女 |
| `zh_male_yunjian` | `zm_009` | 男 |
| `zh_male_yunxi` | `zm_010` | 男 |
| `zh_male_yunxia` | `zm_011` | 男 |
| `zh_male_yunyang` | `zm_012` | 男 |

> **关于 HF 上的 `hexgrad/Kokoro-82M/voices/*.pt`**：那些是 PyTorch 原版音色文件（约 523 kB/个），音色 ID 沿用 `zf_xiaoxiao` 这类名字，属于 v1.0 体系。中文音质真正好的 v1.1-zh 模型（`hexgrad/Kokoro-82M-v1.1-zh`）音色 ID 是数字编号（`zf_001` 等，共 100 个），本节点选了其中男女各 4 个映射成易记的下拉框名字。
>
> **英文音色**：仍走 espeak `en-us`（espeak 的语言代码用 `cmn` 表示普通话，`zh` 不被支持）。中文音色已不走 espeak，改用下述 misaki 方案。
>
> **中文 G2P 与声调映射（关键）**：`kokoro-onnx` 0.6.1 的音素化只调用 espeak-ng，对中文会输出带箭头声调（`→↓↗↘`）的 IPA，而 171 音素中文词表用的是数字声调 1-5。箭头声调会被词表**全部过滤掉**，结果就是含混的乱音、完全听不懂——即使模型文件正确也一样。
>
> 本节点改用 PyPI 上的 `misaki[zh]`（含 `jieba`／`pypinyin`／`cn2an`）做中文 G2P，再把箭头声调映射成数字 `→=1、↗=2、↓=3、↘=4`，并以 `is_phonemes=True` 直接把音素传给模型，绕开 espeak。misaki 输出的 `ꭧ`、`ɻ`、`ɤ` 三个 IPA 符号不在词表中，分别映射为 `ʨ`、`ɹ`、`ə`。经实测，中英文音色均可清晰朗读、转录 100% 准确。
>
> 因此 **`misaki[zh]` 是中文音色的必需依赖**，请按第 3 节用阿里云镜像安装：`pip install "misaki[zh]>=0.7.4" -i https://mirrors.aliyun.com/pypi/simple/`。（官方示例中的 `misaki-fork[zh]` 只在 GitHub 提供、PyPI 无镜像，无需使用。）

- **日语、法语等其他语言**：当前 `voice` 选项只覆盖英语和中文普通话。其他语言请自备语音连接到 `audio` 输入。

## 注意事项

- **TTS 支持英语和中文普通话**（Kokoro-82M，基于 onnxruntime）。连接 `audio` 输入后 TTS 不会被使用。
- 日语、法语等其他语言请自备语音连接到 `audio`；英语、中文、尼泊尔语以外的唇形同步精度不作保证。
- Mac 的 MPS 会导致输出异常（出现条纹），因此不使用 MPS 而回退到 CPU（较慢）。CUDA 环境（Windows，如 RTX 4080 SUPER）下，短音频的生成几乎瞬间完成。
- 生成物为 AI 生成内容，使用真人照片时请获得本人许可。

## 许可证

本文件夹中的代码（节点部分）为 [MIT 许可证](LICENSE)。
上游项目（Apache-2.0）、Kokoro-82M（Apache-2.0）及各模型权重分别遵循各自的许可证。
