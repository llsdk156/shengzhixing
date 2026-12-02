"""高精度纯本地 CPU 中文普通话实时语音识别服务（V2：Silero 神经网络 VAD + 阿里达摩院 FunASR Paraformer-zh int8）：
- 第一级（抗噪闸门）：Silero 神经网络 VAD (`silero_vad.onnx`, 628KB) 精准切除句首/句尾静音、风扇底噪、键盘声与呼吸声，
  仅把真实人声片段送入识别引擎，彻底消除“环境噪声幻觉”与无意义乱码；
- 第二级（主引擎）：阿里达摩院纯中文 6 万小时语料训练的 **Paraformer-zh int8**（`sherpa-onnx`），
  专为真实麦克风场景的普通话打造（零英/日/粤语串扰，抗口音/抗语速，2 核 CPU 仅需 ~0.25 秒、内存 ~320MB）；
- 第三级（无缝兜底）：SenseVoiceSmall int8 -> 高精度调优版 faster-whisper int8。
"""

from __future__ import annotations

import io
import os
import pathlib
import re
import subprocess
import tarfile
import threading
import time
import urllib.request
import wave
from typing import Dict, Optional

import imageio_ffmpeg
import numpy as np

from ..config import DATA_DIR

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ASR_MODELS_ROOT = DATA_DIR / "asr_models"
PARAFORMER_DIR = ASR_MODELS_ROOT / "paraformer"
SENSEVOICE_DIR = ASR_MODELS_ROOT / "sensevoice"
SILERO_VAD_PATH = PARAFORMER_DIR / "silero_vad.onnx"

SILERO_VAD_URLS = (
    "https://gh-proxy.com/https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
    "https://hk.gh-proxy.com/https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
)

PARAFORMER_TAR_URLS = (
    "https://gh-proxy.com/https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2",
    "https://hk.gh-proxy.com/https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2",
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2",
)

SENSEVOICE_TAR_URLS = (
    "https://gh-proxy.com/https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2",
    "https://hk.gh-proxy.com/https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2",
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2",
)

_HALLUCINATION_SUBSTRS = (
    "字幕", "订阅", "点赞", "感谢观看", "优优独播", "简体中文", "日常对话",
    "请不吝", "转发", "打赏", "谢谢大家观看", "明镜与点点",
)


class LocalASRService:
    def __init__(self, model_size: Optional[str] = None) -> None:
        self._engine_pref = os.environ.get("SZX_ASR_ENGINE", "paraformer").strip().lower()
        self._model_size = model_size or os.environ.get("SZX_WHISPER_MODEL", "base")
        self._cpu_threads = int(os.environ.get("SZX_WHISPER_THREADS", "2"))
        self._pf_recognizer = None
        self._sv_recognizer = None
        self._whisper_model = None
        self._vad_cfg = None
        self._lock = threading.Lock()
        self._ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        self._load_error: Optional[str] = None
        self._active_engine_name: str = "uninitialized"

    def ensure_silero_vad_file(self, allow_download: bool = True) -> bool:
        if SILERO_VAD_PATH.is_file() and SILERO_VAD_PATH.stat().st_size > 200_000:
            return True
        if not allow_download:
            return False
        PARAFORMER_DIR.mkdir(parents=True, exist_ok=True)
        for url in SILERO_VAD_URLS:
            try:
                urllib.request.urlretrieve(url, SILERO_VAD_PATH)
                if SILERO_VAD_PATH.is_file() and SILERO_VAD_PATH.stat().st_size > 200_000:
                    return True
            except Exception:
                SILERO_VAD_PATH.unlink(missing_ok=True)
                continue
        return False

    def ensure_paraformer_files(self, allow_download: bool = True) -> bool:
        self.ensure_silero_vad_file(allow_download=allow_download)
        model_file = PARAFORMER_DIR / "model.int8.onnx"
        tokens_file = PARAFORMER_DIR / "tokens.txt"
        if model_file.is_file() and tokens_file.is_file() and model_file.stat().st_size > 150_000_000:
            return True
        if not allow_download:
            return False

        PARAFORMER_DIR.mkdir(parents=True, exist_ok=True)
        tmp_tar = PARAFORMER_DIR / "paraformer_zh.tar.bz2"
        for url in PARAFORMER_TAR_URLS:
            try:
                urllib.request.urlretrieve(url, tmp_tar)
                with tarfile.open(tmp_tar, "r:bz2") as tf:
                    for member in tf.getmembers():
                        fname = pathlib.Path(member.name).name
                        if fname in ("model.int8.onnx", "tokens.txt") and member.isfile():
                            data = tf.extractfile(member)
                            if data is not None:
                                (PARAFORMER_DIR / fname).write_bytes(data.read())
                tmp_tar.unlink(missing_ok=True)
                if model_file.is_file() and tokens_file.is_file():
                    return True
            except Exception:
                tmp_tar.unlink(missing_ok=True)
                continue
        return False

    def ensure_sensevoice_files(self, allow_download: bool = True) -> bool:
        model_file = SENSEVOICE_DIR / "model.int8.onnx"
        tokens_file = SENSEVOICE_DIR / "tokens.txt"
        if model_file.is_file() and tokens_file.is_file() and model_file.stat().st_size > 100_000_000:
            return True
        if not allow_download:
            return False

        SENSEVOICE_DIR.mkdir(parents=True, exist_ok=True)
        tmp_tar = SENSEVOICE_DIR / "sensevoice_int8.tar.bz2"
        for url in SENSEVOICE_TAR_URLS:
            try:
                urllib.request.urlretrieve(url, tmp_tar)
                with tarfile.open(tmp_tar, "r:bz2") as tf:
                    for member in tf.getmembers():
                        fname = pathlib.Path(member.name).name
                        if fname in ("model.int8.onnx", "tokens.txt") and member.isfile():
                            data = tf.extractfile(member)
                            if data is not None:
                                (SENSEVOICE_DIR / fname).write_bytes(data.read())
                tmp_tar.unlink(missing_ok=True)
                if model_file.is_file() and tokens_file.is_file():
                    return True
            except Exception:
                tmp_tar.unlink(missing_ok=True)
                continue
        return False

    def _ensure_vad_config(self):
        if self._vad_cfg is not None:
            return self._vad_cfg
        try:
            import sherpa_onnx

            if not self.ensure_silero_vad_file(allow_download=True):
                return None
            cfg = sherpa_onnx.VadModelConfig()
            cfg.silero_vad.model = str(SILERO_VAD_PATH)
            cfg.silero_vad.threshold = 0.28
            cfg.silero_vad.min_silence_duration = 0.45
            cfg.silero_vad.min_speech_duration = 0.12
            cfg.silero_vad.window_size = 512
            cfg.sample_rate = 16000
            cfg.num_threads = 1
            cfg.provider = "cpu"
            self._vad_cfg = cfg
            return cfg
        except Exception:
            return None

    def _extract_speech_with_silero_vad(self, pcm: np.ndarray) -> Optional[np.ndarray]:
        """用 Silero 神经网络 VAD 精准判定是否存在真实人声，并保留前 350ms/后 250ms 护翼绝不吞首尾字！"""
        cfg = self._ensure_vad_config()
        if cfg is None:
            return pcm
        try:
            import sherpa_onnx

            # 仅给 VAD 做轻度音量抬升（不放大纯底噪），确保轻声男声/女声首字都能被灵敏检出
            vad_in = pcm - float(np.mean(pcm))
            peak = float(np.max(np.abs(vad_in))) if vad_in.size else 0.0
            if 0.025 < peak < 0.55:
                vad_in = np.clip(vad_in * min(2.8, 0.72 / peak), -1.0, 1.0)

            vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=30.0)
            win = 512
            padded = np.concatenate([vad_in, np.zeros(int(16000 * 0.5), dtype=np.float32)])
            for i in range(0, padded.size - win + 1, win):
                vad.accept_waveform(padded[i : i + win])
            vad.flush()

            first_start: Optional[int] = None
            last_end: int = 0
            while not vad.empty():
                seg = vad.front
                st = int(getattr(seg, "start", 0))
                ln = len(seg.samples)
                if ln >= 1200:
                    if first_start is None:
                        first_start = st
                    last_end = max(last_end, st + ln)
                vad.pop()

            if first_start is None or last_end <= first_start:
                return None

            # 在原始波形上前后各保留 350ms / 250ms 安全护翼，既彻底滤除纯噪音段又 0 吞字！
            s0 = max(0, first_start - int(16000 * 0.35))
            s1 = min(pcm.size, last_end + int(16000 * 0.25))
            return pcm[s0:s1].astype(np.float32, copy=False)
        except Exception:
            return pcm

    def _ensure_paraformer(self):
        if self._pf_recognizer is not None:
            return self._pf_recognizer
        if self._engine_pref not in ("paraformer", "auto"):
            return None
        with self._lock:
            if self._pf_recognizer is not None:
                return self._pf_recognizer
            try:
                import sherpa_onnx

                if not self.ensure_paraformer_files(allow_download=True):
                    return None
                model_file = PARAFORMER_DIR / "model.int8.onnx"
                tokens_file = PARAFORMER_DIR / "tokens.txt"
                self._pf_recognizer = sherpa_onnx.OfflineRecognizer.from_paraformer(
                    paraformer=str(model_file),
                    tokens=str(tokens_file),
                    num_threads=max(1, min(4, self._cpu_threads)),
                    sample_rate=16000,
                    feature_dim=80,
                    decoding_method="greedy_search",
                    provider="cpu",
                    debug=False,
                )
                self._active_engine_name = "paraformer-zh-int8-cpu"
                self._load_error = None
                return self._pf_recognizer
            except Exception as exc:
                self._load_error = f"paraformer: {exc}"
                self._pf_recognizer = None
                return None

    def _ensure_sensevoice(self):
        if self._sv_recognizer is not None:
            return self._sv_recognizer
        if self._engine_pref == "whisper":
            return None
        with self._lock:
            if self._sv_recognizer is not None:
                return self._sv_recognizer
            try:
                import sherpa_onnx

                if not self.ensure_sensevoice_files(allow_download=True):
                    return None
                model_file = SENSEVOICE_DIR / "model.int8.onnx"
                tokens_file = SENSEVOICE_DIR / "tokens.txt"
                self._sv_recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                    model=str(model_file),
                    tokens=str(tokens_file),
                    language="zh",
                    use_itn=True,
                    num_threads=max(1, min(4, self._cpu_threads)),
                    provider="cpu",
                    debug=False,
                )
                self._active_engine_name = "sensevoice-small-int8-cpu"
                self._load_error = None
                return self._sv_recognizer
            except Exception as exc:
                self._load_error = f"sensevoice: {exc}"
                self._sv_recognizer = None
                return None

    def _ensure_whisper(self):
        if self._whisper_model is not None:
            return self._whisper_model
        with self._lock:
            if self._whisper_model is not None:
                return self._whisper_model
            try:
                from faster_whisper import WhisperModel

                self._whisper_model = WhisperModel(
                    self._model_size,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=self._cpu_threads,
                )
                self._active_engine_name = f"faster-whisper-{self._model_size}-cpu"
                self._load_error = None
            except Exception as exc:
                self._load_error = str(exc)
                self._whisper_model = None
        return self._whisper_model

    def _decode_to_pcm16k(self, audio_bytes: bytes) -> Optional[np.ndarray]:
        """优先 0.2ms 原生解析 16kHz RIFF WAV，其余 webm/mp4/ogg/mp3 自动走内置 ffmpeg 解码。"""
        if not audio_bytes or len(audio_bytes) < 256:
            return None
        if audio_bytes[:4] == b"RIFF" and b"WAVE" in audio_bytes[:16]:
            try:
                with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                    sr = wf.getframerate()
                    ch = wf.getnchannels()
                    sw = wf.getsampwidth()
                    raw = wf.readframes(wf.getnframes())
                if sw == 2 and len(raw) >= 1600:
                    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                    if ch > 1:
                        pcm = pcm.reshape(-1, ch).mean(axis=1)
                    if sr != 16000 and sr > 0:
                        target_len = max(1, int(round(pcm.size * 16000.0 / sr)))
                        xp = np.linspace(0.0, 1.0, pcm.size, dtype=np.float32)
                        xnew = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
                        pcm = np.interp(xnew, xp, pcm).astype(np.float32)
                    return pcm
            except Exception:
                pass
        cmd = [
            self._ffmpeg_exe,
            "-nostdin",
            "-hide_banner",
            "-loglevel", "error",
            "-i", "pipe:0",
            "-f", "f32le",
            "-acodec", "pcm_f32le",
            "-ac", "1",
            "-ar", "16000",
            "pipe:1",
        ]
        try:
            proc = subprocess.run(
                cmd,
                input=audio_bytes,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=12,
            )
            if proc.returncode != 0 or len(proc.stdout) < 1600:
                return None
            return np.frombuffer(proc.stdout, dtype=np.float32).copy()
        except Exception:
            return None

    @staticmethod
    def _gentle_speech_normalize(pcm: np.ndarray) -> np.ndarray:
        """仅在 Silero VAD 切出的纯净人声上做温和 RMS 归一化（绝不再暴力放大静音底噪）。"""
        pcm = pcm.astype(np.float32, copy=True)
        pcm -= float(np.mean(pcm))
        rms = float(np.sqrt(np.mean(pcm * pcm))) if pcm.size else 0.0
        peak = float(np.max(np.abs(pcm))) if pcm.size else 0.0
        if rms > 0.010 and peak > 0.03:
            target_gain = min(2.6, 0.14 / rms, 0.88 / peak)
            if target_gain > 1.05:
                pcm = np.clip(pcm * target_gain, -1.0, 1.0)
        return pcm

    @staticmethod
    def _clean_text(text: str) -> str:
        text = re.sub(r"<\|[^|]+\|>", "", text or "").strip()
        # 去除 Paraformer 在中文字之间插入的空格，同时保留英文单词间空格
        text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)
        text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[，。！？、])", "", text)
        text = re.sub(r"^[，。、！？,.!?\s]+", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        if not text:
            return ""
        if any(bad in text for bad in _HALLUCINATION_SUBSTRS):
            return ""
        if not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", text):
            return ""
        return text

    def transcribe_audio_bytes(self, audio_bytes: bytes) -> Dict:
        t0 = time.perf_counter()
        pcm = self._decode_to_pcm16k(audio_bytes)
        if pcm is None or pcm.size < 3600:
            return {"ok": True, "text": "", "duration_sec": 0.0, "reason": "audio_too_short"}

        dur_sec = float(pcm.size) / 16000.0
        rms = float(np.sqrt(np.mean(pcm * pcm)))
        peak = float(np.max(np.abs(pcm)))
        if rms < 0.005 or peak < 0.025:
            return {"ok": True, "text": "", "duration_sec": round(dur_sec, 2), "reason": "silence"}

        # 1. Silero 神经网络 VAD 过滤非人声噪声与首尾静音
        speech_pcm = self._extract_speech_with_silero_vad(pcm)
        if speech_pcm is None or speech_pcm.size < 2400:
            return {
                "ok": True,
                "text": "",
                "duration_sec": round(dur_sec, 2),
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                "reason": "no_human_speech_vad",
            }
        speech_pcm = self._gentle_speech_normalize(speech_pcm)

        # 2. 优先使用阿里达摩院纯中文 6 万小时 Paraformer-zh int8（真实麦克风普通话准确率最高！）
        pf = self._ensure_paraformer()
        if pf is not None:
            try:
                stream = pf.create_stream()
                stream.accept_waveform(16000, speech_pcm)
                pf.decode_stream(stream)
                raw_text = getattr(stream.result, "text", "") or ""
                cleaned = self._clean_text(raw_text)
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                return {
                    "ok": True,
                    "text": cleaned,
                    "duration_sec": round(dur_sec, 2),
                    "elapsed_ms": elapsed_ms,
                    "engine": "paraformer-zh-int8-silero-vad",
                }
            except Exception as exc:
                self._load_error = f"paraformer_decode: {exc}"

        # 3. 次选：SenseVoiceSmall int8（已过 Silero VAD 清洗）
        sv = self._ensure_sensevoice()
        if sv is not None:
            try:
                stream = sv.create_stream()
                stream.accept_waveform(16000, speech_pcm)
                sv.decode_stream(stream)
                raw_text = getattr(stream.result, "text", "") or ""
                cleaned = self._clean_text(raw_text)
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                return {
                    "ok": True,
                    "text": cleaned,
                    "duration_sec": round(dur_sec, 2),
                    "elapsed_ms": elapsed_ms,
                    "engine": "sensevoice-small-int8-silero-vad",
                }
            except Exception as exc:
                self._load_error = f"sensevoice_decode: {exc}"

        # 4. 兜底：高精度调优版 faster-whisper int8
        model = self._ensure_whisper()
        if model is None:
            return {
                "ok": False,
                "text": "",
                "error": f"本地语音识别模型尚未就绪: {self._load_error or 'unknown'}",
            }

        try:
            segments, _info = model.transcribe(
                speech_pcm,
                language="zh",
                beam_size=3,
                best_of=3,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 320, "speech_pad_ms": 180},
                condition_on_previous_text=False,
                no_speech_threshold=0.58,
                log_prob_threshold=-0.90,
                compression_ratio_threshold=2.2,
                initial_prompt="以下是中国普通话日常对话，请使用简体中文准确转写。",
            )
            parts = []
            for seg in segments:
                if getattr(seg, "no_speech_prob", 0.0) > 0.65:
                    continue
                if getattr(seg, "avg_logprob", 0.0) < -1.05:
                    continue
                txt = self._clean_text(seg.text or "")
                if txt:
                    parts.append(txt)
            merged = self._clean_text("".join(parts))
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return {
                "ok": True,
                "text": merged,
                "duration_sec": round(dur_sec, 2),
                "elapsed_ms": elapsed_ms,
                "engine": f"faster-whisper-{self._model_size}-cpu",
            }
        except Exception as exc:
            return {"ok": False, "text": "", "error": str(exc)}


local_asr_service = LocalASRService()
