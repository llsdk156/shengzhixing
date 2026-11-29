"""328 词《国家通用手语》双手骨骼时空特征提取器 (`csl_feature_extractor.py`)。

设计原则：
- **训练与摄像头推理 100% 同构**：既可直接读取 `backend/data/ai_anchor_poses_v2/tracks/*.npz`（RTMPose 134 点），
  也可直接读取前端 MediaPipe `HandLandmarker` 双手 42 点流或单手 21 点流，以及真实图片/视频提取结果；
- **距离、位置、画幅宽高比无关**：每只手以手腕 (0) 为原点、以掌骨基准 (`||p9 - p0||`) 归一化，
  并自动乘以 `aspect = width / height` 消除 4:3 / 16:9 摄像头拉伸畸变；
- **捕捉真实动态手语**：除 20 关节相对形态 + 五指伸展/指距/捏合/掌朝向外，显式编码归一化手腕速度 `(vx, vy)`、
  相对起手位移 `(dx0, dy0)` 与双手相对向量，能够清晰区分静态手形与动态轨迹（如「谢谢」弯拇指、「再见」挥手、「下雨」下落、「朋友」双拇指并靠）。
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

SEQ_LEN = 24
HAND_FEAT_DIM = 60
INTER_FEAT_DIM = 8
TOTAL_FEAT_DIM = HAND_FEAT_DIM * 2 + INTER_FEAT_DIM  # 128

FINGER_TIPS = (4, 8, 12, 16, 20)
FINGER_PIPS = (3, 6, 10, 14, 18)
FINGER_MCPS = (2, 5, 9, 13, 17)


def _single_hand_features(
    pts_xy: Optional[np.ndarray],
    prev_wrist_xy: Optional[np.ndarray],
    palm_scale_fallback: float = 0.12,
) -> Tuple[np.ndarray, Optional[np.ndarray], float]:
    """将单只手 21×2 像素/等比归一化坐标转为 60 维尺度与平移无关特征向量。"""
    feat = np.zeros((HAND_FEAT_DIM,), dtype=np.float32)
    if pts_xy is None or pts_xy.shape[0] < 21 or not np.isfinite(pts_xy).all():
        return feat, None, palm_scale_fallback

    wrist = pts_xy[0].astype(np.float32)
    mid_mcp = pts_xy[9].astype(np.float32)
    palm_vec = mid_mcp - wrist
    palm_scale = float(np.linalg.norm(palm_vec))
    if palm_scale < 1e-4:
        return feat, None, palm_scale_fallback

    rel = (pts_xy[:21].astype(np.float32) - wrist[None, :]) / palm_scale
    # 1) 1..20 共 20 个相对关节点 (dx, dy) -> 40 维
    feat[0:40] = np.clip(rel[1:21].reshape(-1), -3.5, 3.5)

    # 2) 五指伸展度（指尖距腕 - 中节距腕 + 0.5）-> 5 维
    # 3) 五指指尖到掌腕归一化距离 -> 5 维
    for idx, (tip_i, pip_i) in enumerate(zip(FINGER_TIPS, FINGER_PIPS)):
        d_tip = float(np.linalg.norm(rel[tip_i]))
        d_pip = float(np.linalg.norm(rel[pip_i]))
        feat[40 + idx] = float(np.clip(d_tip - d_pip + 0.5, 0.0, 2.0))
        feat[45 + idx] = float(np.clip(d_tip, 0.0, 3.2))

    # 4) 相邻指尖张开距（4 缝）-> 4 维
    for idx in range(4):
        d_gap = float(np.linalg.norm(rel[FINGER_TIPS[idx]] - rel[FINGER_TIPS[idx + 1]]))
        feat[50 + idx] = float(np.clip(d_gap, 0.0, 3.0))

    # 5) 拇食指捏合距 -> 1 维
    feat[54] = float(np.clip(np.linalg.norm(rel[4] - rel[8]), 0.0, 3.0))

    # 6) 手掌朝向单位向量 (cos, sin) -> 2 维
    pv_unit = palm_vec / palm_scale
    feat[55] = float(pv_unit[0])
    feat[56] = float(pv_unit[1])

    # 7) 相对上一帧手腕归一化速度 -> 2 维
    if prev_wrist_xy is not None:
        vel = (wrist - prev_wrist_xy) / max(palm_scale, 1e-4)
        feat[57] = float(np.clip(vel[0], -3.0, 3.0))
        feat[58] = float(np.clip(vel[1], -3.0, 3.0))

    # 8) 手部存在标志 -> 1 维
    feat[59] = 1.0
    return feat, wrist, palm_scale


def build_feature_sequence_from_two_hand_arrays(
    right_seq: List[Optional[np.ndarray]],
    left_seq: List[Optional[np.ndarray]],
    seq_len: int = SEQ_LEN,
) -> np.ndarray:
    """将任意帧长的双手 21×2 序列裁剪有效段并重采样为标准 `(seq_len, 128)` 时空特征矩阵。"""
    n_raw = max(len(right_seq), len(left_seq))
    if n_raw == 0:
        return np.zeros((seq_len, TOTAL_FEAT_DIM), dtype=np.float32)

    # 统一补齐长度并裁掉纯空首尾帧
    r_list = [right_seq[i] if i < len(right_seq) else None for i in range(n_raw)]
    l_list = [left_seq[i] if i < len(left_seq) else None for i in range(n_raw)]
    valid_idxs = [i for i in range(n_raw) if (r_list[i] is not None or l_list[i] is not None)]
    if not valid_idxs:
        return np.zeros((seq_len, TOTAL_FEAT_DIM), dtype=np.float32)

    s0, s1 = valid_idxs[0], valid_idxs[-1] + 1
    r_trim = r_list[s0:s1]
    l_trim = l_list[s0:s1]
    m = len(r_trim)

    # 均匀采样到 seq_len 帧（保持时间轨迹节奏）
    sample_idx = np.linspace(0, m - 1, seq_len).round().astype(int)
    out = np.zeros((seq_len, TOTAL_FEAT_DIM), dtype=np.float32)

    prev_rw: Optional[np.ndarray] = None
    prev_lw: Optional[np.ndarray] = None
    first_rw: Optional[np.ndarray] = None
    first_lw: Optional[np.ndarray] = None
    r_scale_ref = 0.12
    l_scale_ref = 0.12

    for t, src_i in enumerate(sample_idx):
        r_pts = r_trim[src_i]
        l_pts = l_trim[src_i]

        r_feat, rw, r_sc = _single_hand_features(r_pts, prev_rw, r_scale_ref)
        l_feat, lw, l_sc = _single_hand_features(l_pts, prev_lw, l_scale_ref)

        if rw is not None:
            if first_rw is None:
                first_rw = rw.copy()
            r_scale_ref = r_sc
            prev_rw = rw
        if lw is not None:
            if first_lw is None:
                first_lw = lw.copy()
            l_scale_ref = l_sc
            prev_lw = lw

        out[t, 0:HAND_FEAT_DIM] = r_feat
        out[t, HAND_FEAT_DIM : HAND_FEAT_DIM * 2] = l_feat

        inter = np.zeros((INTER_FEAT_DIM,), dtype=np.float32)
        mean_sc = max(0.5 * (r_scale_ref + l_scale_ref), 1e-4)
        if rw is not None and lw is not None:
            diff_rl = (rw - lw) / mean_sc
            inter[0] = float(np.clip(diff_rl[0], -8.0, 8.0))
            inter[1] = float(np.clip(diff_rl[1], -8.0, 8.0))
            inter[2] = float(np.clip(np.linalg.norm(diff_rl), 0.0, 10.0))
            inter[3] = 1.0
        if rw is not None and first_rw is not None:
            d0_r = (rw - first_rw) / max(r_scale_ref, 1e-4)
            inter[4] = float(np.clip(d0_r[0], -6.0, 6.0))
            inter[5] = float(np.clip(d0_r[1], -6.0, 6.0))
        if lw is not None and first_lw is not None:
            d0_l = (lw - first_lw) / max(l_scale_ref, 1e-4)
            inter[6] = float(np.clip(d0_l[0], -6.0, 6.0))
            inter[7] = float(np.clip(d0_l[1], -6.0, 6.0))

        out[t, HAND_FEAT_DIM * 2 :] = inter

    return out


def extract_two_hand_arrays_from_rtmpose_track(
    kpts: np.ndarray,
    scores: np.ndarray,
    score_thr: float = 0.22,
) -> Tuple[List[Optional[np.ndarray]], List[Optional[np.ndarray]]]:
    """从 `tracks/*.npz` (T, 134, 2) 提取等比右手 [113:134] 与左手 [92:113] 轨迹。"""
    t_len = int(kpts.shape[0])
    r_seq: List[Optional[np.ndarray]] = []
    l_seq: List[Optional[np.ndarray]] = []
    for t in range(t_len):
        r_sc = float(np.mean(scores[t, 113:134]))
        l_sc = float(np.mean(scores[t, 92:113]))
        r_seq.append(kpts[t, 113:134, :2].astype(np.float32) if r_sc >= score_thr else None)
        l_seq.append(kpts[t, 92:113, :2].astype(np.float32) if l_sc >= score_thr else None)
    return r_seq, l_seq


def parse_camera_frames_to_two_hand_arrays(
    frames: Optional[List[List[List[float]]]] = None,
    two_hand_frames: Optional[List[Dict]] = None,
    aspect_ratio: float = 4.0 / 3.0,
    mirror_x: bool = False,
) -> Tuple[List[Optional[np.ndarray]], List[Optional[np.ndarray]]]:
    """将浏览器 MediaPipe 发来的单手或双手关键点帧统一转为等比 2D 坐标序列。

    兼容两种格式：
    1. 新版双手流 `two_hand_frames`: `[{"right": [[x,y,z]...], "left": [[x,y,z]...], "aspect": 1.333}, ...]`
    2. 兼容旧版单手流 `frames`: `[[[x,y,z], ...], ...]`（单只主手放入 right 通道）
    """
    r_seq: List[Optional[np.ndarray]] = []
    l_seq: List[Optional[np.ndarray]] = []

    def _to_xy(raw_pts, asp: float) -> Optional[np.ndarray]:
        if not raw_pts or len(raw_pts) < 21:
            return None
        arr = np.asarray(raw_pts[:21], dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] < 2:
            return None
        xy = arr[:, :2].copy()
        # MediaPipe 归一化坐标 [0,1] 需乘宽高比恢复真实几何比例
        if float(np.max(np.abs(xy))) <= 2.5:
            if mirror_x:
                xy[:, 0] = 1.0 - xy[:, 0]
            xy[:, 0] *= float(asp)
        elif mirror_x:
            xy[:, 0] = -xy[:, 0]
        return xy

    if two_hand_frames:
        for f in two_hand_frames:
            asp = float(f.get("aspect", aspect_ratio) or aspect_ratio)
            r_raw = f.get("right")
            l_raw = f.get("left")
            if mirror_x:
                r_raw, l_raw = l_raw, r_raw
            r_seq.append(_to_xy(r_raw, asp))
            l_seq.append(_to_xy(l_raw, asp))
        return r_seq, l_seq

    if frames:
        for fr in frames:
            xy = _to_xy(fr, aspect_ratio)
            r_seq.append(xy)
            l_seq.append(None)
    return r_seq, l_seq


def mirror_two_hand_arrays(
    r_seq: List[Optional[np.ndarray]],
    l_seq: List[Optional[np.ndarray]],
) -> Tuple[List[Optional[np.ndarray]], List[Optional[np.ndarray]]]:
    """水平镜像双手坐标（兼容自拍镜像 / 左利手惯用手对调）。"""
    def _flip(pts: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if pts is None:
            return None
        out = pts.copy()
        out[:, 0] = -out[:, 0]
        return out

    # 镜像时左右手通道互换
    return [_flip(p) for p in l_seq], [_flip(p) for p in r_seq]


def augment_two_hand_arrays(
    r_seq: List[Optional[np.ndarray]],
    l_seq: List[Optional[np.ndarray]],
    rng: np.random.Generator,
) -> Tuple[List[Optional[np.ndarray]], List[Optional[np.ndarray]]]:
    """面向真实前置摄像头的物理级数据增强（旋转 ±18°、宽高比拉伸、速度变速、首尾裁剪、关节点噪声与丢帧）。"""
    n = max(len(r_seq), len(l_seq))
    if n < 2:
        return list(r_seq), list(l_seq)

    # 1. 随机起止裁剪（模拟摄像头自动切分偏差 ±12%）
    max_trim = max(0, int(n * 0.12))
    s0 = int(rng.integers(0, max_trim + 1)) if max_trim > 0 else 0
    s1 = n - (int(rng.integers(0, max_trim + 1)) if max_trim > 0 else 0)
    if s1 - s0 < 4:
        s0, s1 = 0, n

    # 2. 非线性变速重采样（模拟快打/慢打）
    m = s1 - s0
    warp_gamma = float(rng.uniform(0.78, 1.28))
    u = np.linspace(0.0, 1.0, m) ** warp_gamma
    idxs = (s0 + np.round(u * (m - 1)).astype(int)).tolist()

    # 3. 2D 相机倾角旋转 ±18° + 非均匀宽高比缩放 ±12%
    angle = math.radians(float(rng.uniform(-18.0, 18.0)))
    ca, sa = math.cos(angle), math.sin(angle)
    rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float32)
    sx = float(rng.uniform(0.88, 1.12))
    sy = float(rng.uniform(0.88, 1.12))
    scale_vec = np.array([sx, sy], dtype=np.float32)
    noise_sigma = float(rng.uniform(0.012, 0.042))
    drop_prob = float(rng.uniform(0.0, 0.08))

    out_r: List[Optional[np.ndarray]] = []
    out_l: List[Optional[np.ndarray]] = []

    def _xform(pts: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if pts is None or rng.random() < drop_prob:
            return None
        p = pts.astype(np.float32) @ rot.T
        p = p * scale_vec[None, :]
        palm_s = max(float(np.linalg.norm(p[9] - p[0])), 1e-3)
        p = p + rng.normal(0.0, noise_sigma * palm_s, size=p.shape).astype(np.float32)
        return p

    for i in idxs:
        out_r.append(_xform(r_seq[i] if i < len(r_seq) else None))
        out_l.append(_xform(l_seq[i] if i < len(l_seq) else None))

    # 若单手手势且随机命中，额外给 15% 概率水平翻转兼容左利手
    r_cnt = sum(1 for p in out_r if p is not None)
    l_cnt = sum(1 for p in out_l if p is not None)
    if (r_cnt == 0 or l_cnt == 0) and rng.random() < 0.15:
        out_r, out_l = mirror_two_hand_arrays(out_r, out_l)

    return out_r, out_l
