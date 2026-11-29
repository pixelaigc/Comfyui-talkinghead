"""ampixa/talkinghead 的 ComfyUI 节点：一张照片 + 语音（自备音频或英文 TTS）→ 口型同步视频。

仅使用 PyTorch（不依赖 TensorRT / ONNX Runtime / Core ML）：Avatar 以 network_backend="torch" 构建，
渲染网络直接作为 PyTorch 模块创建在当前 CUDA 设备上。
"""
import contextlib
import gc
import hashlib
import logging
import os
import shutil
import tempfile
from unittest import mock
from pathlib import Path

import numpy as np
import torch

log = logging.getLogger("comfyui-talkinghead")

EMOTIONS = ["default", "neutral", "happy", "sad", "angry", "disgust", "fear", "surprise", "contempt"]
FPS = 25

# 所有模型权重在首次使用时自动下载到 <本节点目录>/weights/。
# 若已设置 AMPIXA_TH_WEIGHTS（完整的本地权重目录），talkinghead 模型优先使用它。
WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
os.environ.setdefault("AMPIXA_TH_CACHE", str(WEIGHTS_DIR / "talkinghead"))


def _talkinghead():
    try:
        import ampixa_talkinghead  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "未安装 ampixa_talkinghead。请在 ComfyUI 的 Python 环境中执行："
            "pip install --no-deps git+https://github.com/Ampixa/talkinghead  "
            "&&  pip install -r requirements.txt"
        ) from exc
    from ampixa_talkinghead import Avatar, renderers
    return Avatar, renderers


# 缓存单个 Avatar（人脸注册耗时 1-3 秒，渲染器权重较大）。
_cache = {"key": None, "avatar": None}


def _release():
    _cache["key"], _cache["avatar"] = None, None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _get_avatar(image_np, renderer, workdir):
    import cv2
    Avatar, renderers = _talkinghead()
    key = (hashlib.sha1(image_np.tobytes()).hexdigest(), image_np.shape, renderer)
    if _cache["key"] == key:
        return _cache["avatar"]
    _release()
    path = os.path.join(workdir, "face.png")
    cv2.imwrite(path, cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR))
    with _torch_renderer_only():
        avatar = Avatar(path, renderer=renderer, network_backend="torch")
    _cache["key"], _cache["avatar"] = key, avatar
    return avatar


@contextlib.contextmanager
def _lip_gain(gain):
    """放大嘴部开合幅度，不修改已安装的 ampixa_talkinghead 包。

    模型默认把驱动表情的嘴部通道权重设为 1.0，常常导致嘴唇几乎不动。
    这里只放大「驱动表情 − 源图表情」在 7 个嘴部通道上的差值，眼睛和姿态不受影响。
    """
    if gain == 1.0:
        yield
        return
    from ampixa_talkinghead.ops import motion_stitch
    original = motion_stitch._fix_exp_for_x_d_info_v2
    lip = np.zeros((1, 63), dtype=np.float32)
    lip.reshape(1, 21, 3)[0, [6, 12, 14, 17, 19, 20], :] = 1.0

    def patched(x_d_info, x_s_info, delta_eye, a1, a2, a3):
        src = x_s_info["exp"]
        base = src * a2 + delta_eye * a3
        original(x_d_info, x_s_info, delta_eye, a1, a2, a3)
        delta = (x_d_info["exp"] - base) * lip * (gain - 1.0)
        x_d_info["exp"] = x_d_info["exp"] + delta
        return x_d_info

    with mock.patch.object(motion_stitch, "_fix_exp_for_x_d_info_v2", patched):
        yield


@contextlib.contextmanager
def _torch_renderer_only():
    """只要能导入 tensorrt，renderers.create() 就会选用 TensorRT；此处强制其始终返回 PyTorch。"""
    _, renderers = _talkinghead()

    def device():  # 有 CUDA 用 CUDA，否则用 CPU。跳过 MPS：实测会渲染出损坏画面（条纹）。
        return "cuda" if torch.cuda.is_available() else "cpu"

    def create(renderer="auto"):
        dev = device()
        return renderers.TorchRenderer("full" if renderer == "full" else "realtime", dev), f"torch-{dev}"

    with mock.patch.object(renderers, "create", create), mock.patch.object(renderers, "torch_device", device):
        yield


# Kokoro TTS。使用两套模型：v1.0 英文模型的词表只有 114 个音素、不含声调数字，
# 中文音色走它会把声调全部过滤掉、听起来很生硬；因此中文改用 v1.1-zh
# （171 个音素，含声调数字 1-5）。下拉框选项名保持不变，内部映射到 v1.1-zh 音色 ID。
VOICES = {
    "female": "af_heart",
    "male": "am_michael",
    "zh_female_xiaobei": "zf_001",
    "zh_female_xiaoni": "zf_002",
    "zh_female_xiaoxiao": "zf_003",
    "zh_female_xiaoyi": "zf_004",
    "zh_male_yunjian": "zm_009",
    "zh_male_yunxi": "zm_010",
    "zh_male_yunxia": "zm_011",
    "zh_male_yunyang": "zm_012",
}
_TTS_FILES = {  # 首次使用时下载到 weights/kokoro/
    "kokoro-v1.0.onnx": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
    "voices-v1.0.bin": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
    "kokoro-v1.1-zh.onnx": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.1-zh.onnx",
    "voices-v1.1-zh.bin": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.1-zh.bin",
    "config-zh.json": "https://hf-mirror.com/hexgrad/Kokoro-82M-v1.1-zh/resolve/main/config.json",
}
_tts = {"en": None, "zh": None}

# kokoro-onnx 0.6.1 只调用 espeak-ng 做音素化：中文会输出带箭头声调（→↓↗↘）的 IPA，
# 而 171 音素中文词表里放的是数字声调 1-5，箭头会被全部过滤掉，结果就是含混的乱音、
# 完全听不懂。解决方法是改用 misaki 的中文 G2P 生成音素，把箭头声调映射成数字 1-5，
# 并以 is_phonemes=True 直接传给模型，绕开 kokoro-onnx 的 espeak 音素化。
_ZH_TONE = {"→": "1", "↗": "2", "↓": "3", "↘": "4"}
_ZH_PUNCT = {"，": ",", "。": ".", "？": "?", "！": "!", "；": ";", "：": ":"}
_ZH_IPA = {"ꭧ": "ʨ", "ɻ": "ɹ", "ɤ": "ə"}  # misaki 输出但不在 171 音素词表中的 IPA 符号
_zh_g2p = None


def _zh_phonemize(text, vocab):
    """中文文本 → 仅含中文词表内符号的音素串。"""
    global _zh_g2p
    if _zh_g2p is None:
        from misaki import zh
        _zh_g2p = zh.ZHG2P()
    out = []
    for c in _zh_g2p(text):
        c = _ZH_TONE.get(c) or _ZH_PUNCT.get(c) or _ZH_IPA.get(c) or c
        if c in vocab:
            out.append(c)
    return "".join(out)


def _download(url, dst):
    import urllib.request
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    log.info("正在下载 %s", url)
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dst)


def _synthesize(text, voice, speed):
    """文本 → AUDIO 字典（经 kokoro-onnx 调用 Kokoro-82M，Apache-2.0；支持 Python 3.10-3.13）。
    中文用 v1.1-zh 模型以保留声调，英文用 v1.0。"""
    try:
        from kokoro_onnx import Kokoro
    except ImportError as exc:
        raise ImportError("文本转语音需要 `kokoro-onnx` 包：请执行 pip install -r requirements.txt "
                          "（或改为连接一个 audio 输入）") from exc
    voice_id = VOICES[voice]
    is_zh = voice_id.startswith("z")
    key = "zh" if is_zh else "en"
    if _tts[key] is None:
        paths = {}
        for name, url in _TTS_FILES.items():
            paths[name] = WEIGHTS_DIR / "kokoro" / name
            if not paths[name].exists():
                _download(url, paths[name])
        # 显式固定使用 CPU：若装了 onnxruntime-gpu，kokoro-onnx 会尝试所有 provider
        #（包括 TensorRT），当 TensorRT 的 DLL 缺失时会导致整个 ComfyUI 进程崩溃。
        import onnxruntime as ort
        if is_zh:
            session = ort.InferenceSession(str(paths["kokoro-v1.1-zh.onnx"]), providers=["CPUExecutionProvider"])
            # 必须显式传入 171 音素的中文词表（含声调数字），否则 espeak 的声调会被
            # 默认 114 音素英文词表过滤掉，语音听起来像机器人。
            _tts[key] = Kokoro.from_session(session, str(paths["voices-v1.1-zh.bin"]),
                                            vocab_config=str(paths["config-zh.json"]))
        else:
            session = ort.InferenceSession(str(paths["kokoro-v1.0.onnx"]), providers=["CPUExecutionProvider"])
            _tts[key] = Kokoro.from_session(session, str(paths["voices-v1.0.bin"]))
    if is_zh:
        # 绕开 kokoro-onnx 的 espeak 音素化：它会把声调符号过滤掉。
        phonemes = _zh_phonemize(text, _tts[key].tokenizer.vocab)
        if not phonemes:
            raise ValueError("中文音素化结果为空；请检查文本内容及 misaki[zh] 依赖。")
        wav, sr = _tts[key].create(phonemes, voice=voice_id, speed=speed, lang="cmn", is_phonemes=True)
    else:
        wav, sr = _tts[key].create(text, voice=voice_id, speed=speed, lang="en-us")
    if len(wav) == 0:
        raise ValueError("文本转语音未产生音频；文本是否为空或语言不受支持？")
    return {"waveform": torch.from_numpy(wav).float()[None, None], "sample_rate": int(sr)}


def _write_wav(audio, path):
    from scipy.io import wavfile
    wav = audio["waveform"][0].float().mean(dim=0).cpu().numpy()  # [B, C, T] → 单声道 [T]
    wavfile.write(path, int(audio["sample_rate"]), wav.astype(np.float32))


try:  # ComfyUI >= 0.3.x
    from comfy_api.input_impl import VideoFromFile
except Exception:  # 旧版 ComfyUI：无 VIDEO 类型
    VideoFromFile = None


class TalkingheadGenerate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "text": ("STRING", {"multiline": True, "default": "Hello! Nice to meet you.",
                                    "tooltip": "未连接 audio 时由 TTS 朗读。英文音色请用英文文本，zh_* 中文音色请用中文文本。"}),
                "voice": (list(VOICES), {"default": "female", "tooltip": "TTS 音色（仅在未连接 audio 时生效）"}),
                "renderer": (["full", "realtime"], {"default": "full",
                             "tooltip": "full = 原始解码器，质量最佳；realtime = 轻量渲染器，速度更快。"}),
                "emotion": (EMOTIONS, {"default": "default"}),
                "head_motion": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05,
                                          "tooltip": "0 = 头部静止，1.5 = 动作更明显"}),
                "gestures": (["none", "auto"], {"default": "auto",
                             "tooltip": "auto = 随语音节奏点头、倾斜"}),
                "seed": ("INT", {"default": 1, "min": 0, "max": 0xFFFFFFFF}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "自备台词语音。连接后 text 与 voice 将被忽略。"}),
                "tts_speed": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.05}),
                "keep_loaded": ("BOOLEAN", {"default": True,
                                "tooltip": "将 Avatar 和渲染器保留在显存中，供下次运行复用"}),
                "output_frames": ("BOOLEAN", {"default": False,
                                  "tooltip": "默认关闭。把所有帧作为 IMAGE 返回会占用数 GB 内存；只用 video 输出时无需开启"}),
                "lip_gain": ("FLOAT", {"default": 1.8, "min": 1.0, "max": 3.0, "step": 0.1,
                                  "tooltip": "嘴部开合强度。1.0=模型默认（常几乎不动）；1.8=口型更清晰；超过 2.5 可能失真"}),
            },
        }

    RETURN_TYPES = (("VIDEO",) if VideoFromFile else ()) + ("IMAGE", "AUDIO")
    RETURN_NAMES = (("video",) if VideoFromFile else ()) + ("frames", "audio")
    FUNCTION = "generate"
    CATEGORY = "talkinghead"

    def generate(self, image, text, voice, renderer, emotion, head_motion, gestures, seed, audio=None,
                 tts_speed=1.0, keep_loaded=True, output_frames=False, lip_gain=1.8):
        import imageio
        if audio is None:
            if not text.strip():
                raise ValueError("请连接 audio 输入，或输入文本以使用 TTS 语音。")
            audio = _synthesize(text.strip(), voice, tts_speed)
        np_img = (image[0].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)  # 仅使用第一帧
        with tempfile.TemporaryDirectory(prefix="talkinghead_") as tmp:
            avatar = _get_avatar(np_img, renderer, tmp)
            wav_path, out_path = os.path.join(tmp, "speech.wav"), os.path.join(tmp, "out.mp4")
            _write_wav(audio, wav_path)
            with _torch_renderer_only(), _lip_gain(lip_gain):
                avatar.speak(wav_path, out_path, emotion=None if emotion == "default" else emotion,
                             head_motion=head_motion, gestures="auto" if gestures == "auto" else None, seed=seed)
            log.info("talkinghead: %s", avatar.last_stats)
            if output_frames:
                # 此处内存峰值约为视频体积的 4 倍（uint8 帧 + float32 副本）。
                # 用 div_() 原地除法，全程只分配一份 float32 副本。
                reader = imageio.get_reader(out_path, "ffmpeg")
                try:
                    frames = np.stack([f for f in reader])
                finally:
                    reader.close()
                frames_tensor = torch.from_numpy(frames).float().div_(255.0)
                del frames
            else:
                # 视频输出已包含全部帧；除非 frames 输出真的被连接，否则不再把整段视频解码进内存。
                frames_tensor = torch.zeros((1, 8, 8, 3), dtype=torch.float32)
            result = [frames_tensor, audio]
            if VideoFromFile:
                import folder_paths
                dst = os.path.join(folder_paths.get_temp_directory(), f"talkinghead_{os.getpid()}_{seed}_{id(result)}.mp4")
                shutil.move(out_path, dst)
                result.insert(0, VideoFromFile(dst))
        if not keep_loaded:
            _release()
        return tuple(result)


NODE_CLASS_MAPPINGS = {"TalkingheadGenerate": TalkingheadGenerate}
NODE_DISPLAY_NAME_MAPPINGS = {"TalkingheadGenerate": "Talkinghead（照片 + 音频 → 视频）"}
