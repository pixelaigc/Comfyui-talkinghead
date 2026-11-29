"""ComfyUI nodes for ampixa/talkinghead: one photo + speech (your clip, or English TTS) -> lip-synced video.

PyTorch only (no TensorRT / ONNX Runtime / Core ML): the Avatar is built with network_backend="torch" and the
render networks are created directly as PyTorch modules on the current CUDA device.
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

# All model weights are downloaded automatically on first use into <this node folder>/weights/.
# AMPIXA_TH_WEIGHTS (a complete local weights folder) still takes precedence for the talkinghead models.
WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
os.environ.setdefault("AMPIXA_TH_CACHE", str(WEIGHTS_DIR / "talkinghead"))


def _talkinghead():
    try:
        import ampixa_talkinghead  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "ampixa_talkinghead is not installed. In the ComfyUI Python environment run: "
            "pip install --no-deps git+https://github.com/Ampixa/talkinghead  "
            "&&  pip install -r requirements.txt"
        ) from exc
    from ampixa_talkinghead import Avatar, renderers
    return Avatar, renderers


# One cached Avatar (face registration costs 1-3 s, the renderer weights are large).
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
def _torch_renderer_only():
    """renderers.create() picks TensorRT whenever `tensorrt` is importable; make it always return PyTorch."""
    _, renderers = _talkinghead()

    def device():  # CUDA when available, else CPU. MPS is skipped: it renders corrupted frames (verified).
        return "cuda" if torch.cuda.is_available() else "cpu"

    def create(renderer="auto"):
        dev = device()
        return renderers.TorchRenderer("full" if renderer == "full" else "realtime", dev), f"torch-{dev}"

    with mock.patch.object(renderers, "create", create), mock.patch.object(renderers, "torch_device", device):
        yield


VOICES = {"female": "af_heart", "male": "am_michael"}  # Kokoro-82M American English voices
_TTS_FILES = {  # downloaded on first use into weights/kokoro/
    "kokoro-v1.0.onnx": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
    "voices-v1.0.bin": "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
}
_tts = {"model": None}


def _download(url, dst):
    import urllib.request
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    log.info("downloading %s", url)
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dst)


def _synthesize(text, voice, speed):
    """English text -> AUDIO dict (Kokoro-82M via kokoro-onnx, Apache-2.0; Python 3.10-3.13)."""
    try:
        from kokoro_onnx import Kokoro
    except ImportError as exc:
        raise ImportError("Text-to-speech needs the `kokoro-onnx` package: pip install -r requirements.txt "
                          "(or connect an audio input instead)") from exc
    if _tts["model"] is None:
        paths = {}
        for name, url in _TTS_FILES.items():
            paths[name] = WEIGHTS_DIR / "kokoro" / name
            if not paths[name].exists():
                _download(url, paths[name])
        # CPU only, explicitly: with onnxruntime-gpu installed kokoro-onnx would otherwise try every provider
        # (TensorRT included), which crashes the whole ComfyUI process when TensorRT's DLLs are missing.
        import onnxruntime as ort
        session = ort.InferenceSession(str(paths["kokoro-v1.0.onnx"]), providers=["CPUExecutionProvider"])
        _tts["model"] = Kokoro.from_session(session, str(paths["voices-v1.0.bin"]))
    wav, sr = _tts["model"].create(text, voice=VOICES[voice], speed=speed, lang="en-us")
    if len(wav) == 0:
        raise ValueError("text-to-speech produced no audio; is the text empty or non-English?")
    return {"waveform": torch.from_numpy(wav).float()[None, None], "sample_rate": int(sr)}


def _write_wav(audio, path):
    from scipy.io import wavfile
    wav = audio["waveform"][0].float().mean(dim=0).cpu().numpy()  # [B, C, T] -> mono [T]
    wavfile.write(path, int(audio["sample_rate"]), wav.astype(np.float32))


try:  # ComfyUI >= 0.3.x
    from comfy_api.input_impl import VideoFromFile
except Exception:  # older ComfyUI: no VIDEO type
    VideoFromFile = None


class TalkingheadGenerate:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "text": ("STRING", {"multiline": True, "default": "Hello! Nice to meet you.",
                                    "tooltip": "English only. Spoken by the TTS voice when no audio is connected."}),
                "voice": (list(VOICES), {"default": "female", "tooltip": "TTS voice (used only without audio)"}),
                "renderer": (["full", "realtime"], {"default": "full",
                             "tooltip": "full = original decoder, best quality. realtime = slim renderer, faster."}),
                "emotion": (EMOTIONS, {"default": "default"}),
                "head_motion": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05,
                                          "tooltip": "0 = still head, 1.5 = livelier"}),
                "gestures": (["none", "auto"], {"default": "auto",
                             "tooltip": "auto = nods and tilts that follow the speech rhythm"}),
                "seed": ("INT", {"default": 1, "min": 0, "max": 0xFFFFFFFF}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "Your own speech clip. When connected, text and voice are ignored."}),
                "tts_speed": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.05}),
                "keep_loaded": ("BOOLEAN", {"default": True,
                                "tooltip": "Keep the avatar and renderer in VRAM for the next run"}),
            },
        }

    RETURN_TYPES = (("VIDEO",) if VideoFromFile else ()) + ("IMAGE", "AUDIO")
    RETURN_NAMES = (("video",) if VideoFromFile else ()) + ("frames", "audio")
    FUNCTION = "generate"
    CATEGORY = "talkinghead"

    def generate(self, image, text, voice, renderer, emotion, head_motion, gestures, seed, audio=None,
                 tts_speed=1.0, keep_loaded=True):
        import imageio
        if audio is None:
            if not text.strip():
                raise ValueError("Connect an audio input or enter some text for the TTS voice.")
            audio = _synthesize(text.strip(), voice, tts_speed)
        np_img = (image[0].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)  # first frame only
        with tempfile.TemporaryDirectory(prefix="talkinghead_") as tmp:
            avatar = _get_avatar(np_img, renderer, tmp)
            wav_path, out_path = os.path.join(tmp, "speech.wav"), os.path.join(tmp, "out.mp4")
            _write_wav(audio, wav_path)
            with _torch_renderer_only():
                avatar.speak(wav_path, out_path, emotion=None if emotion == "default" else emotion,
                             head_motion=head_motion, gestures="auto" if gestures == "auto" else None, seed=seed)
            log.info("talkinghead: %s", avatar.last_stats)
            reader = imageio.get_reader(out_path, "ffmpeg")
            try:
                frames = np.stack([f for f in reader])
            finally:
                reader.close()
            result = [torch.from_numpy(frames).float() / 255.0, audio]
            if VideoFromFile:
                import folder_paths
                dst = os.path.join(folder_paths.get_temp_directory(), f"talkinghead_{os.getpid()}_{seed}_{id(frames)}.mp4")
                shutil.move(out_path, dst)
                result.insert(0, VideoFromFile(dst))
        if not keep_loaded:
            _release()
        return tuple(result)


NODE_CLASS_MAPPINGS = {"TalkingheadGenerate": TalkingheadGenerate}
NODE_DISPLAY_NAME_MAPPINGS = {"TalkingheadGenerate": "Talkinghead (photo + audio → video)"}
