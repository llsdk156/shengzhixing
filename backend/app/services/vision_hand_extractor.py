"""真实单图与手语视频 21 点双手骨骼提取与可视化标注服务 (`vision_hand_extractor.py`)。

复用本地已缓存的 CPU `RTMPose Wholebody + RTMPose-hand5 (256×256)` 零显存占用推理管线：
1. `extract_hands_from_image_bytes(img_bytes)` -> 提取真实单手/双手 21 点归一化坐标，并支持生成带松绿骨骼与琥珀纠偏环的可视化标注图；
2. `extract_hands_from_video_bytes(video_bytes)` -> 针对云端 2 核 CPU 优化的均匀抽帧双手轨迹提取（4~8s 完成），并保留关键帧供逐势骨骼缩略图渲染；
3. `render_hand_skeleton_overlay(...)` -> 输出轻量抗锯齿 Base64 JPEG 骨骼标注图，彻底兼容手机浏览器与自签 HTTPS。
"""

from __future__ import annotations

import base64
import os
import tempfile
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

WHOLEBODY_URL = "https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/ort/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip"
HAND_POSE_URL = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip"

HAND_BONES: Tuple[Tuple[int, int, str], ...] = (
    # 大拇指
    (0, 1, "thumb"), (1, 2, "thumb"), (2, 3, "thumb"), (3, 4, "thumb"),
    # 食指
    (0, 5, "index"), (5, 6, "index"), (6, 7, "index"), (7, 8, "index"),
    # 中指
    (0, 9, "middle"), (9, 10, "middle"), (10, 11, "middle"), (11, 12, "middle"),
    # 无名指
    (0, 13, "ring"), (13, 14, "ring"), (14, 15, "ring"), (15, 16, "ring"),
    # 小指
    (0, 17, "pinky"), (17, 18, "pinky"), (18, 19, "pinky"), (19, 20, "pinky"),
    # 掌弓横向连线
    (5, 9, "palm"), (9, 13, "palm"), (13, 17, "palm"),
)

FINGER_TIP_IDX: Dict[str, int] = {
    "thumb": 4,
    "index": 8,
    "middle": 12,
    "ring": 16,
    "pinky": 20,
}

FINGER_JOINT_SET: Dict[str, Tuple[int, ...]] = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}


def render_hand_skeleton_overlay(
    bgr: np.ndarray,
    right_lm: Optional[List[List[float]]] = None,
    left_lm: Optional[List[List[float]]] = None,
    highlight_finger: Optional[str] = None,
    warn_fingers: Optional[List[str]] = None,
    max_side: int = 560,
    jpeg_quality: int = 80,
) -> str:
    """在原始画面上抗锯齿绘制 21/42 点松绿手部骨骼，并对需纠正手指高亮琥珀警示环，返回 Base64 JPEG Data URI。"""
    if bgr is None or bgr.size == 0:
        return ""

    canvas = bgr.copy()
    h, w = canvas.shape[:2]
    if max(h, w) > max_side:
        sc = float(max_side) / float(max(h, w))
        canvas = cv2.resize(canvas, (max(1, int(round(w * sc))), max(1, int(round(h * sc)))), interpolation=cv2.INTER_AREA)
        h, w = canvas.shape[:2]

    warn_set = set(warn_fingers or [])
    if highlight_finger:
        warn_set.add(highlight_finger)

    # BGR 配色：松绿 (#1F6E5C -> BGR 92,110,31) 与明亮嫩松绿骨骼 (#2FA384 -> BGR 132,163,47)；警示琥珀 (#E67E22 -> BGR 34,126,230)
    bone_ok = (132, 168, 52)
    bone_ok_left = (156, 178, 72)
    bone_warn = (34, 132, 235)
    ring_alert = (32, 92, 238)
    thick = max(2, int(round(min(w, h) / 230.0)))
    rad = max(2, int(round(min(w, h) / 170.0)))

    def _draw_one_hand(lm: Optional[List[List[float]]], is_right: bool, apply_warn: bool) -> None:
        if not lm or len(lm) < 21:
            return
        xs = [float(p[0]) for p in lm[:21]]
        ys = [float(p[1]) for p in lm[:21]]
        # 过滤裁切在画面最底边沿的静待袖口手（避免边缘一团绿点干扰视觉）
        if float(np.median(ys)) > 0.92 and (max(ys) - min(ys)) < 0.12:
            return
        if max(max(xs) - min(xs), max(ys) - min(ys)) < 0.035:
            return
        pts = [
            (
                max(0, min(w - 1, int(round(float(p[0]) * w)))),
                max(0, min(h - 1, int(round(float(p[1]) * h)))),
            )
            for p in lm[:21]
        ]
        base_col = bone_ok if is_right else bone_ok_left

        # 1) 细白描边 + 抗锯齿主骨骼线（纤细清晰不遮手指本身）
        for a, b, fname in HAND_BONES:
            col = bone_warn if (apply_warn and fname in warn_set) else base_col
            cv2.line(canvas, pts[a], pts[b], (255, 255, 255), thick + 2, cv2.LINE_AA)
            cv2.line(canvas, pts[a], pts[b], col, thick, cv2.LINE_AA)

        # 2) 关节点精致小圆点
        for idx, pt in enumerate(pts):
            is_warn_joint = apply_warn and any(idx in FINGER_JOINT_SET.get(f, ()) for f in warn_set)
            dot_col = bone_warn if is_warn_joint else (92, 110, 31)
            cv2.circle(canvas, pt, rad + 1, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, pt, rad, dot_col, -1, cv2.LINE_AA)

        # 3) 重点偏差指尖绘制醒目双层琥珀提示圈
        if apply_warn and highlight_finger in FINGER_TIP_IDX:
            tip_pt = pts[FINGER_TIP_IDX[highlight_finger]]
            cv2.circle(canvas, tip_pt, rad * 4 + 1, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.circle(canvas, tip_pt, rad * 4 + 1, ring_alert, 2, cv2.LINE_AA)
            cv2.circle(canvas, tip_pt, rad * 2 + 1, bone_warn, 2, cv2.LINE_AA)

    primary_is_right = right_lm is not None
    if left_lm is not None:
        _draw_one_hand(left_lm, is_right=False, apply_warn=not primary_is_right)
    if right_lm is not None:
        _draw_one_hand(right_lm, is_right=True, apply_warn=True)

    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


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

    def extract_from_bgr(self, bgr: np.ndarray, fast_video_mode: bool = False) -> Dict:
        """从单帧 BGR 图像提取高精度双手 21 点归一化坐标（含宽高比与置信度）。"""
        h, w = bgr.shape[:2]
        aspect = float(w) / max(1.0, float(h))
        if not self._ensure_models():
            return {
                "ok": False,
                "error": self._load_error or "视觉模型初始化中，请稍后重试",
                "right": None,
                "left": None,
                "aspect": aspect,
                "hand_conf": 0.0,
            }

        kpts_all, scores_all = self._wholebody(bgr)
        if kpts_all is None or len(kpts_all) == 0:
            return {"ok": True, "right": None, "left": None, "aspect": aspect, "primary": None, "hand_conf": 0.0}

        # 选取画面中手部/上身置信度最高的主体人物
        best_i = int(np.argmax([float(np.mean(s)) for s in scores_all]))
        k = np.asarray(kpts_all[best_i], dtype=np.float32)
        raw_s = np.asarray(scores_all[best_i], dtype=np.float32)
        # rtmw-dw-x-l 输出未归一化 SimCC logit (~0..10)，与训练阶段 extract_v2_precision_poses 严格同构归一化到 [0..1]
        s = np.clip((raw_s - 1.5) / 5.5, 0.0, 1.0)

        def _refine_hand(h_off: int, w_idx: int) -> Tuple[Optional[List[List[float]]], float]:
            h_raw = raw_s[h_off : h_off + 21]
            h_sc = s[h_off : h_off + 21]
            h_pt = k[h_off : h_off + 21]
            wrist_pt = k[w_idx]
            wrist_logit = float(raw_s[w_idx])
            # 离屏 / 垂落底边休眠手严格门控，杜绝非比划手干扰单手/双手识别
            if wrist_logit < 2.1 or float(wrist_pt[1]) > h - 10 or float(np.percentile(h_raw, 75)) < 2.2:
                return None, 0.0
            mean_sc = float(np.mean(h_sc))
            if mean_sc < 0.22 and float(s[w_idx]) < 0.30:
                return None, 0.0
            conf_out = mean_sc
            # 视频多帧追踪时，若 Wholebody 规范化手部置信度已 >= 0.58，跳过重复 Hand5 裁剪提速 2.5 倍
            need_hand5 = not (fast_video_mode and mean_sc >= 0.58)
            if need_hand5:
                if mean_sc >= 0.22:
                    x0, y0 = float(h_pt[:, 0].min()), float(h_pt[:, 1].min())
                    x1, y1 = float(h_pt[:, 0].max()), float(h_pt[:, 1].max())
                    span = max(x1 - x0, y1 - y0, min(w, h) * 0.14)
                    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                else:
                    cx, cy = float(wrist_pt[0]), float(wrist_pt[1])
                    span = min(w, h) * 0.18
                half = 0.85 * span
                bx0, by0 = max(0.0, cx - half), max(0.0, cy - half)
                bx1, by1 = min(float(w - 1), cx + half), min(float(h - 1), cy + half)
                if bx1 - bx0 >= 20 and by1 - by0 >= 20:
                    try:
                        hk, hs = self._hand5(bgr, bboxes=[[bx0, by0, bx1, by1]])
                        if hk is not None and len(hk) > 0:
                            h5_sc = float(np.mean(hs[0]))
                            if h5_sc >= 0.24:
                                h_pt = hk[0]
                                conf_out = max(conf_out, h5_sc)
                    except Exception:
                        pass
            lm = [
                [round(float(pt[0]) / max(1.0, float(w)), 4), round(float(pt[1]) / max(1.0, float(h)), 4), 0.0]
                for pt in h_pt[:21]
            ]
            return lm, round(conf_out, 3)

        # COCO-WholeBody 133 点严格索引 (to_openpose=False):
        # 左手 91:112 (手腕索引 9)，右手 112:133 (手腕索引 10)
        left_lm, left_conf = _refine_hand(91, 9)
        right_lm, right_conf = _refine_hand(112, 10)

        def _median_y(lm: Optional[List[List[float]]]) -> float:
            if not lm or len(lm) < 21:
                return 1.0
            return float(np.median([float(p[1]) for p in lm[:21]]))

        r_y = _median_y(right_lm)
        l_y = _median_y(left_lm)
        # 若一只手已抬至胸肩区比划 (y < 0.78)，另一只手垂于画幅底缘静待 (y > 0.86)，屏蔽静待手以免破坏单手特征
        if right_lm is not None and r_y < 0.78 and left_lm is not None and l_y > 0.86:
            left_lm, left_conf = None, 0.0
        elif left_lm is not None and l_y < 0.78 and right_lm is not None and r_y > 0.86:
            right_lm, right_conf = None, 0.0

        r_active = right_lm is not None and r_y <= 0.88
        l_active = left_lm is not None and l_y <= 0.88
        if r_active and not l_active:
            primary = right_lm
        elif l_active and not r_active:
            primary = left_lm
        else:
            primary = right_lm or left_lm
        best_conf = max(right_conf, left_conf)
        return {
            "ok": True,
            "right": right_lm,
            "left": left_lm,
            "primary": primary,
            "hand_conf": best_conf,
            "aspect": round(aspect, 4),
            "width": w,
            "height": h,
        }

    def extract_hands_from_image_bytes(self, img_bytes: bytes, keep_bgr: bool = False) -> Dict:
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            return {"ok": False, "error": "无法解码上传的图片文件，请上传清晰的 JPG/PNG 手势照片。"}
        # 适度限宽提速（最长边 720px 已足够精准提取五指细节并控制单图延迟）
        h, w = bgr.shape[:2]
        if max(h, w) > 720:
            scale = 720.0 / float(max(h, w))
            bgr = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        res = self.extract_from_bgr(bgr)
        if keep_bgr and res.get("ok"):
            res["bgr"] = bgr
        return res

    def extract_hands_from_video_bytes(
        self,
        video_bytes: bytes,
        filename: str = "upload.mp4",
        target_fps: float = 4.5,
        max_sampled_frames: int = 16,
        keep_frames_bgr: bool = False,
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
            hand_scores: List[float] = []
            frames_bgr: List[np.ndarray] = []
            frame_i = 0
            eff_fps = src_fps / float(step)
            aspect = 4.0 / 3.0

            while len(two_hand_frames) < max_sampled_frames:
                ok, bgr = cap.read()
                if not ok:
                    break
                if frame_i % step == 0:
                    h, w = bgr.shape[:2]
                    if max(h, w) > 512:
                        sc = 512.0 / float(max(h, w))
                        bgr = cv2.resize(bgr, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
                    res = self.extract_from_bgr(bgr, fast_video_mode=True)
                    if not res.get("ok"):
                        cap.release()
                        return res
                    aspect = float(res.get("aspect", aspect))
                    two_hand_frames.append({"right": res["right"], "left": res["left"], "aspect": aspect})
                    hand_scores.append(float(res.get("hand_conf", 0.0)))
                    if keep_frames_bgr:
                        frames_bgr.append(bgr)
                    if res["primary"] is not None:
                        primary_frames.append(res["primary"])
                frame_i += 1
            cap.release()

            total_sampled = len(two_hand_frames)
            duration_sec = round(total_raw / src_fps, 2) if total_raw > 0 else round(total_sampled / max(1.0, eff_fps), 2)
            hand_coverage_pct = int(round((len(primary_frames) / max(1, total_sampled)) * 100))

            out: Dict = {
                "ok": True,
                "fps": round(eff_fps, 2),
                "duration_sec": duration_sec,
                "aspect": round(aspect, 4),
                "total_sampled_frames": total_sampled,
                "detected_hand_frames": len(primary_frames),
                "hand_coverage_pct": hand_coverage_pct,
                "hand_scores": hand_scores,
                "two_hand_frames": two_hand_frames,
                "primary_frames": primary_frames,
            }
            if keep_frames_bgr:
                out["frames_bgr"] = frames_bgr
            return out
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass


vision_hand_extractor = VisionHandExtractor()
