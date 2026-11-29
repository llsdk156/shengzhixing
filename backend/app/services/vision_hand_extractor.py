"""真实单图与手语视频 21 点双手骨骼提取器 (`vision_hand_extractor.py`)。

复用本地已缓存的 CPU `RTMPose Wholebody + RTMPose-hand5 (256×256)` 零显存占用推理管线，
彻底取代早期前端上传图片/视频时的占位关键点：
1. `extract_hands_from_image_bytes(img_bytes)` -> 提取真实单手/双手 21 点坐标（归一化 [0, 1] 兼容全后端服务）；
2. `extract_hands_from_video_bytes(video_bytes, max_frames=90)` -> 均匀抽帧提取整段手语视频的真实双手 42 点时序轨迹，供 328 词时序识别与速度谷值切分诊断！
"""

from __future__ import annotations

import os
import tempfile
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

WHOLEBODY_URL = "https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/ort/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip"
HAND_POSE_URL = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip"


class VisionHandExtractor:
    """线程安全、懒加载 CPU ONNX 双阶段手部骨骼提取服务（零 GPU 显存竞争）。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._wholebody = None
        self._hand5 = None
        self._load_error: Optional[str] = None

    def _ensure_models(self) -> bool:
        if self._wholebody is not None and self._hand5 is not None:
            return True
        with self._lock:
            if self._wholebody is not None and self._hand5 is not None:
                return True
            try:
                from rtmlib import RTMPose, Wholebody

                self._wholebody = Wholebody(
                    pose=WHOLEBODY_URL,
                    pose_input_size=(288, 384),
                    to_openpose=False,
                    mode="balanced",
                    backend="onnxruntime",
                    device="cpu",
                )
                self._hand5 = RTMPose(
                    HAND_POSE_URL,
                    model_input_size=(256, 256),
                    to_openpose=False,
                    backend="onnxruntime",
                    device="cpu",
                )
                self._load_error = None
                return True
            except Exception as exc:
                self._load_error = str(exc)
                return False

    def extract_from_bgr(self, bgr: np.ndarray) -> Dict:
        """从单帧 BGR 图像提取高精度双手 21 点归一化坐标（含宽高比与置信度）。"""
        h, w = bgr.shape[:2]
        aspect = float(w) / max(1.0, float(h))
        if not self._ensure_models():
            return {"ok": False, "error": self._load_error or "模型未就绪", "right": None, "left": None, "aspect": aspect}

        kpts_all, scores_all = self._wholebody(bgr)
        if kpts_all is None or len(kpts_all) == 0:
            return {"ok": True, "right": None, "left": None, "aspect": aspect, "primary": None}

        # 选取画面中手部/上身置信度最高的主体人物
        best_i = int(np.argmax([float(np.mean(s)) for s in scores_all]))
        k = np.asarray(kpts_all[best_i], dtype=np.float32)
        s = np.asarray(scores_all[best_i], dtype=np.float32)

        def _refine_hand(h_off: int, w_idx: int) -> Optional[List[List[float]]]:
            h_sc = s[h_off : h_off + 21]
            h_pt = k[h_off : h_off + 21]
            if float(np.mean(h_sc)) < 0.22 and float(s[w_idx]) < 0.30:
                return None
            if float(np.mean(h_sc)) >= 0.22:
                x0, y0 = float(h_pt[:, 0].min()), float(h_pt[:, 1].min())
                x1, y1 = float(h_pt[:, 0].max()), float(h_pt[:, 1].max())
                span = max(x1 - x0, y1 - y0, min(w, h) * 0.14)
                cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            else:
                cx, cy = float(k[w_idx, 0]), float(k[w_idx, 1])
                span = min(w, h) * 0.18
            half = 0.85 * span
            bx0, by0 = max(0.0, cx - half), max(0.0, cy - half)
            bx1, by1 = min(float(w - 1), cx + half), min(float(h - 1), cy + half)
            if bx1 - bx0 >= 20 and by1 - by0 >= 20:
                try:
                    hk, hs = self._hand5(bgr, bboxes=[[bx0, by0, bx1, by1]])
                    if hk is not None and len(hk) > 0 and float(np.mean(hs[0])) >= 0.24:
                        h_pt = hk[0]
                except Exception:
                    pass
            return [
                [round(float(pt[0]) / max(1.0, float(w)), 4), round(float(pt[1]) / max(1.0, float(h)), 4), 0.0]
                for pt in h_pt[:21]
            ]

        left_lm = _refine_hand(92, 7)
        right_lm = _refine_hand(113, 4)
        primary = right_lm or left_lm
        return {
            "ok": True,
            "right": right_lm,
            "left": left_lm,
            "primary": primary,
            "aspect": round(aspect, 4),
            "width": w,
            "height": h,
        }

    def extract_hands_from_image_bytes(self, img_bytes: bytes) -> Dict:
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            return {"ok": False, "error": "无法解码上传的图片文件，请上传清晰的 JPG/PNG 手势照片。"}
        # 适度限宽提速（最长边 720px 已足够 256×256 Hand5 精准精修）
        h, w = bgr.shape[:2]
        if max(h, w) > 720:
            scale = 720.0 / float(max(h, w))
            bgr = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        return self.extract_from_bgr(bgr)

    def extract_hands_from_video_bytes(
        self,
        video_bytes: bytes,
        filename: str = "upload.mp4",
        target_fps: float = 6.0,
        max_sampled_frames: int = 28,
    ) -> Dict:
        suffix = Path(filename or "upload.mp4").suffix or ".mp4"
        tmp_path = ""
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
                tf.write(video_bytes)
                tmp_path = tf.name

            cap = cv2.VideoCapture(tmp_path)
            if not cap.isOpened():
                return {"ok": False, "error": "无法打开上传的视频文件，请上传常见 MP4/WEBM/MOV 格式。"}

            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if src_fps <= 1.0 or src_fps > 120.0:
                src_fps = 25.0
            total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            step = max(1, int(round(src_fps / max(2.0, target_fps))))
            if total_raw > 0 and (total_raw / step) > max_sampled_frames:
                step = max(1, int(np.ceil(total_raw / float(max_sampled_frames))))

            two_hand_frames: List[Dict] = []
            primary_frames: List[List[List[float]]] = []
            frame_i = 0
            eff_fps = src_fps / float(step)
            aspect = 4.0 / 3.0

            while len(two_hand_frames) < max_sampled_frames:
                ok, bgr = cap.read()
                if not ok:
                    break
                if frame_i % step == 0:
                    h, w = bgr.shape[:2]
                    if max(h, w) > 640:
                        sc = 640.0 / float(max(h, w))
                        bgr = cv2.resize(bgr, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
                    res = self.extract_from_bgr(bgr)
                    if not res.get("ok"):
                        cap.release()
                        return res
                    aspect = float(res.get("aspect", aspect))
                    two_hand_frames.append({"right": res["right"], "left": res["left"], "aspect": aspect})
                    if res["primary"] is not None:
                        primary_frames.append(res["primary"])
                frame_i += 1
            cap.release()

            return {
                "ok": True,
                "fps": round(eff_fps, 2),
                "aspect": round(aspect, 4),
                "total_sampled_frames": len(two_hand_frames),
                "detected_hand_frames": len(primary_frames),
                "two_hand_frames": two_hand_frames,
                "primary_frames": primary_frames,
            }
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass


vision_hand_extractor = VisionHandExtractor()
