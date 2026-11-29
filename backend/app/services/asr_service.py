"""纯本地 CPU 中文普通话实时语音识别服务（faster-whisper int8，零外网谷歌依赖、零占用 GPU 显存）。"""

from __future__ import annotations

import io
import os
import re
import subprocess
import threading
import time
import wave
from typing import Dict, Optional

import imageio_ffmpeg
import numpy as np

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


class LocalASRService:
    def __init__(self, model_size: Optional[str] = None) -> None:
        self._model_size = model_size or os.environ.get("SZX_WHISPER_MODEL", "base")
        self._cpu_threads = int(os.environ.get("SZX_WHISPER_THREADS", "4"))
        self._model = None
        self._lock = threading.Lock()
        self._ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        self._load_error: Optional[str] = None

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(
                    self._model_size,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=self._cpu_threads,
                )
                self._load_error = None
            except Exception as exc:
                self._load_error = str(exc)
                self._model = None
        return self._model

    def _decode_to_pcm16k(self, audio_bytes: bytes) -> Optional[np.ndarray]:
        """优先 0.2ms 原生解析 16kHz RIFF WAV，其余 webm/mp4/ogg/mp3 自动走内置 ffmpeg 解码。"""
        if not audio_bytes or len(audio_bytes) < 256:
            return None
        # 快路径：前端 WebAudio PCM VAD 直传标准 WAV，免启动子进程延迟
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
            pcm = np.frombuffer(proc.stdout, dtype=np.float32).copy()
            return pcm
        except Exception:
            return None

    def transcribe_audio_bytes(self, audio_bytes: bytes) -> Dict:
        t0 = time.perf_counter()
        pcm = self._decode_to_pcm16k(audio_bytes)
        if pcm is None or pcm.size < 3200:
            return {"ok": True, "text": "", "duration_sec": 0.0, "reason": "audio_too_short"}

        dur_sec = float(pcm.size) / 16000.0
        rms = float(np.sqrt(np.mean(pcm * pcm)))
        if rms < 0.004:
            return {"ok": True, "text": "", "duration_sec": round(dur_sec, 2), "reason": "silence"}

        model = self._ensure_model()
        if model is None:
            return {
                "ok": False,
                "text": "",
                "error": f"本地语音识别模型尚未就绪: {self._load_error or 'unknown'}",
            }

        try:
            segments, _info = model.transcribe(
                pcm,
                language="zh",
                beam_size=1,
                best_of=1,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 300, "speech_pad_ms": 150},
                condition_on_previous_text=False,
                no_speech_threshold=0.55,
                initial_prompt="以下是中国普通话日常对话简体中文：",
            )
            parts = []
            for seg in segments:
                txt = (seg.text or "").strip()
                # 过滤 Whisper 常见的静音幻觉字幕
                if not txt or any(
                    bad in txt
                    for bad in ("字幕", "订阅", "点赞", "感谢观看", "优优独播", "简体中文", "日常对话")
                ):
                    continue
                parts.append(txt)
            merged = "".join(parts).strip()
            merged = re.sub(r"^[，。、！？\s]+", "", merged)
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
