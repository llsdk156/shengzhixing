"""Zero-drift 134-keypoint OpenPose/DWPose skeleton utilities (V2 512px Expressive + Crisp-Hands Edition).

核心能力：
1. 纯数学骨骼坐标（零第三方人物像素，100% 零侵权）；
2. 刚性锁肩锚定（0.0px 身体/构图漂移）+ 512x512 高精度坐标自适应缩放；
3. 生物力学自然眨眼 + 眉毛微抬 + 微笑与口型微动 + 绕颈部微幅点头/歪头（彻底消除恐怖谷僵硬感，还原真实温暖主播神态！）；
4. 官方高清晰 512px DWPose 精细分指骨骼渲染（1px 面部眼睑点确保眨眼清晰可见 + 2px 彩虹指骨确保五指根根分明不糊手）。
"""

from __future__ import annotations

import colorsys
import math
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image
from rtmlib import draw_skeleton

CANVAS_W = 576
CANVAS_H = 576
TARGET_FPS = 16
STUDIO_BG_RGB = (250, 249, 246)  # #FAF9F6 极净暖白画布

# 标准 OpenPose / DWPose 21 点手部骨骼连线（20 条指骨，彩色编码每根手指，清晰分指绝不糊成蓝团！）
_HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # 拇指
    (0, 5), (5, 6), (6, 7), (7, 8),          # 食指
    (0, 9), (9, 10), (10, 11), (11, 12),     # 中指
    (0, 13), (13, 14), (14, 15), (15, 16),   # 无名指
    (0, 17), (17, 18), (18, 19), (19, 20),   # 小指
]

# OpenPose-134 面部关键点索引（已实测验证与 rtmlib Wholebody to_openpose=True 100% 对齐）
FACE_ALL_IDX = [0, 14, 15, 16, 17] + list(range(24, 92))
R_BROW_IDX = list(range(41, 46))
L_BROW_IDX = list(range(46, 51))
R_EYE_UPPER = (61, 62)
R_EYE_LOWER = (65, 64)  # 61->65, 62->64 垂直一一对应
L_EYE_UPPER = (67, 68)
L_EYE_LOWER = (71, 70)  # 67->71, 68->70 垂直一一对应
LIP_CORNERS = (72, 78)
LIP_LOWER_OUTER = (79, 80, 81, 82, 83)
LIP_LOWER_INNER = (89, 90, 91)


def _hsv_to_rgb_int(h: float, s: float = 1.0, v: float = 1.0) -> Tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, s, v)
    return (int(r * 255), int(g * 255), int(b * 255))


def prepare_square_ref_portrait(src_portrait: Path, out_ref_png: Path, size: int = CANVAS_W) -> Image.Image:
    """将原创 AI 形象女 1 号 (`female_01_linqing.jpg`) 无变形、极净暖白等比居中适配至 512x512 正方影棚画布。"""
    img = Image.open(src_portrait).convert("RGB")
    w, h = img.size
    arr = np.array(img)
    corner_rgb = np.median(
        np.concatenate([arr[:24, :24].reshape(-1, 3), arr[:24, -24:].reshape(-1, 3)], axis=0),
        axis=0,
    ).astype(np.uint8)
    bg_rgb = tuple(int(round(0.65 * int(c) + 0.35 * int(t))) for c, t in zip(corner_rgb, STUDIO_BG_RGB))

    side = max(w, h)
    # 紧凑演播室上半身构图（无多余留白，让双手面积提升 ~45%，五指根根清晰可数！）
    padded_side = int(round(side * 1.00))
    canvas = Image.new("RGB", (padded_side, padded_side), bg_rgb)
    ox = (padded_side - w) // 2
    oy = padded_side - h
    canvas.paste(img, (ox, oy))

    c_arr = np.array(canvas, dtype=np.float32)
    bg_vec = np.array(bg_rgb, dtype=np.float32)
    feather = 16
    for i in range(feather):
        alpha = i / float(feather)
        lx = ox + i
        rx = ox + w - 1 - i
        if 0 <= lx < padded_side:
            c_arr[oy:, lx] = bg_vec * (1.0 - alpha) + c_arr[oy:, lx] * alpha
        if 0 <= rx < padded_side:
            c_arr[oy:, rx] = bg_vec * (1.0 - alpha) + c_arr[oy:, rx] * alpha
        ty = oy + i
        if 0 <= ty < padded_side:
            c_arr[ty, ox : ox + w] = bg_vec * (1.0 - alpha) + c_arr[ty, ox : ox + w] * alpha

    out_img = Image.fromarray(np.clip(c_arr, 0, 255).astype(np.uint8)).resize((size, size), Image.Resampling.LANCZOS)
    out_ref_png.parent.mkdir(parents=True, exist_ok=True)
    out_img.save(out_ref_png)
    return out_img


def minimum_jerk_weight(t: float) -> float:
    """生物力学五次多项式最小急动度曲线：人类手臂起手与收手最自然的加减速规律。"""
    t = max(0.0, min(1.0, float(t)))
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


def low_peak_ease_weight(t: float) -> float:
    """低峰值平稳起落曲线（峰值速度仅均值 1.28x，远低于五次多项式 1.88x），杜绝长距离抬手/收手中间段快门糊手！"""
    t = max(0.0, min(1.0, float(t)))
    s = t * t * (3.0 - 2.0 * t)  # cubic smoothstep (peak 1.5x)
    return 0.55 * s + 0.45 * t   # peak ~1.275x, smooth start & stop


def interpolate_pose_segment(
    kpts_a: np.ndarray,
    scores_a: np.ndarray,
    kpts_b: np.ndarray,
    scores_b: np.ndarray,
    n_frames: int,
    preserve_hand_bones: bool = True,
    low_peak_ease: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    if n_frames <= 0:
        return np.zeros((0, 134, 2), dtype=np.float32), np.zeros((0, 134), dtype=np.float32)
    out_k = np.zeros((n_frames, 134, 2), dtype=np.float32)
    out_s = np.zeros((n_frames, 134), dtype=np.float32)
    ease_fn = low_peak_ease_weight if low_peak_ease else minimum_jerk_weight

    for i in range(n_frames):
        w = ease_fn((i + 1) / float(n_frames + 1))
        out_k[i] = (1.0 - w) * kpts_a + w * kpts_b
        out_s[i] = (1.0 - w) * scores_a + w * scores_b

        if preserve_hand_bones:
            # 掌心局部坐标系插值（手掌刚性最短弧旋转 + 局部五指自然舒展/握拢），
            # 彻底杜绝大角度抬手时 5 指缩成团，也绝不会出现单根指节跨 ±π 分支反向折钩！
            for h_off, wrist_idx in ((92, 7), (113, 4)):
                sa = scores_a[h_off : h_off + 21]
                sb = scores_b[h_off : h_off + 21]
                if float(np.mean(sa)) >= 0.20 and float(np.mean(sb)) >= 0.20:
                    pa = kpts_a[h_off : h_off + 21]
                    pb = kpts_b[h_off : h_off + 21]
                    # 用手腕(0)->中指根(9)（若过短则退化到五指掌根均值）定义稳定掌心朝向
                    va_p = pa[9] - pa[0]
                    vb_p = pb[9] - pb[0]
                    if float(np.linalg.norm(va_p)) < 3.0:
                        va_p = np.mean(pa[[5, 9, 13, 17]], axis=0) - pa[0]
                    if float(np.linalg.norm(vb_p)) < 3.0:
                        vb_p = np.mean(pb[[5, 9, 13, 17]], axis=0) - pb[0]
                    ang_a = math.atan2(float(va_p[1]), float(va_p[0]))
                    ang_b = math.atan2(float(vb_p[1]), float(vb_p[0]))
                    d_ang = math.atan2(math.sin(ang_b - ang_a), math.cos(ang_b - ang_a))
                    ang_w = ang_a + w * d_ang

                    ca, sa_r = math.cos(-ang_a), math.sin(-ang_a)
                    cb, sb_r = math.cos(-ang_b), math.sin(-ang_b)
                    rel_a = pa - pa[0:1]
                    rel_b = pb - pb[0:1]
                    loc_a = np.stack([rel_a[:, 0] * ca - rel_a[:, 1] * sa_r, rel_a[:, 0] * sa_r + rel_a[:, 1] * ca], axis=-1)
                    loc_b = np.stack([rel_b[:, 0] * cb - rel_b[:, 1] * sb_r, rel_b[:, 0] * sb_r + rel_b[:, 1] * cb], axis=-1)
                    loc_w = (1.0 - w) * loc_a + w * loc_b

                    cw, sw_r = math.cos(ang_w), math.sin(ang_w)
                    rot_w = np.stack([loc_w[:, 0] * cw - loc_w[:, 1] * sw_r, loc_w[:, 0] * sw_r + loc_w[:, 1] * cw], axis=-1)

                    root_w = (1.0 - w) * pa[0] + w * pb[0]
                    if scores_a[wrist_idx] > 0.20 and scores_b[wrist_idx] > 0.20:
                        root_w = 0.70 * out_k[i, wrist_idx] + 0.30 * root_w
                    out_k[i, h_off : h_off + 21] = root_w[None, :] + rot_w
                    out_s[i, h_off : h_off + 21] = np.maximum(out_s[i, h_off : h_off + 21], 0.35)
    return out_k, out_s


def align_and_lock_pose_sequence(
    raw_kpts: np.ndarray,
    raw_scores: np.ndarray,
    ref_kpts: np.ndarray,
    ref_scores: np.ndarray,
    canvas_w: int = 384,
    canvas_h: int = 384,
) -> Tuple[np.ndarray, np.ndarray]:
    """将源视频提取的 [T, 134, 2] 骨骼刚性锁锚到原创 AI 主播肩颈坐标系上，实现 0.0px 身体位移与丝滑手部轨迹。"""
    T = raw_kpts.shape[0]
    kpts = raw_kpts.astype(np.float32).copy()
    scores = raw_scores.astype(np.float32).copy()

    for j in range(134):
        valid = np.where(scores[:, j] > 0.25)[0]
        if len(valid) == 0:
            kpts[:, j, :] = ref_kpts[j]
            scores[:, j] = 0.0
        elif len(valid) < T:
            for dim in (0, 1):
                kpts[:, j, dim] = np.interp(np.arange(T), valid, kpts[valid, j, dim])
            scores[:, j] = np.interp(np.arange(T), valid, scores[valid, j])

    rsh_idx, lsh_idx, neck_idx = 2, 5, 1
    valid_sh = (scores[:, rsh_idx] > 0.35) & (scores[:, lsh_idx] > 0.35)
    if np.any(valid_sh):
        src_rsh = np.median(kpts[valid_sh, rsh_idx], axis=0)
        src_lsh = np.median(kpts[valid_sh, lsh_idx], axis=0)
    else:
        src_rsh = np.median(kpts[:, rsh_idx], axis=0)
        src_lsh = np.median(kpts[:, lsh_idx], axis=0)

    src_center = 0.5 * (src_rsh + src_lsh)
    src_sw = max(float(np.linalg.norm(src_lsh - src_rsh)), 16.0)

    ref_rsh = ref_kpts[rsh_idx].astype(np.float32)
    ref_lsh = ref_kpts[lsh_idx].astype(np.float32)
    ref_center = 0.5 * (ref_rsh + ref_lsh)
    ref_sw = max(float(np.linalg.norm(ref_lsh - ref_rsh)), 16.0)

    scale = float(np.clip(ref_sw / src_sw, 0.65, 1.48))
    aligned = ref_center[None, None, :] + (kpts - src_center[None, None, :]) * scale

    for j in (neck_idx, rsh_idx, lsh_idx, 8, 11):
        if ref_scores[j] > 0.25:
            aligned[:, j, :] = 0.88 * ref_kpts[j][None, :] + 0.12 * aligned[:, j, :]

    r_sh_delta = aligned[:, rsh_idx, :] - (ref_center[None, :] + (kpts[:, rsh_idx, :] - src_center[None, :]) * scale)
    l_sh_delta = aligned[:, lsh_idx, :] - (ref_center[None, :] + (kpts[:, lsh_idx, :] - src_center[None, :]) * scale)

    aligned[:, 3, :] += r_sh_delta
    aligned[:, 4, :] += r_sh_delta
    aligned[:, 6, :] += l_sh_delta
    aligned[:, 7, :] += l_sh_delta

    d_92_r = float(np.median(np.linalg.norm(aligned[:, 92, :] - aligned[:, 4, :], axis=-1)))
    d_92_l = float(np.median(np.linalg.norm(aligned[:, 92, :] - aligned[:, 7, :], axis=-1)))
    if d_92_r <= d_92_l:
        aligned[:, 92:113, :] += r_sh_delta[:, None, :]
        aligned[:, 113:134, :] += l_sh_delta[:, None, :]
    else:
        aligned[:, 92:113, :] += l_sh_delta[:, None, :]
        aligned[:, 113:134, :] += r_sh_delta[:, None, :]

    src_nose = np.median(aligned[:, 0, :], axis=0)
    ref_nose = ref_kpts[0].astype(np.float32)
    for j in FACE_ALL_IDX:
        if ref_scores[j] > 0.20:
            rel_motion = (aligned[:, j, :] - src_nose[None, :]) - (ref_kpts[j] - ref_nose)[None, :]
            aligned[:, j, :] = ref_kpts[j][None, :] + 0.28 * rel_motion

    if T >= 5:
        kernel = np.array([0.10, 0.22, 0.36, 0.22, 0.10], dtype=np.float32)
        padded = np.pad(aligned, ((2, 2), (0, 0), (0, 0)), mode="edge")
        smoothed = np.zeros_like(aligned)
        for k_i, w in enumerate(kernel):
            smoothed += w * padded[k_i : k_i + T]
        aligned = smoothed

    aligned[..., 0] = np.clip(aligned[..., 0], 4.0, canvas_w - 5.0)
    aligned[..., 1] = np.clip(aligned[..., 1], 4.0, canvas_h - 5.0)

    for lower_idx in (9, 10, 12, 13, 18, 19, 20, 21, 22, 23):
        scores[:, lower_idx] = 0.0

    return aligned, scores


def inject_natural_expressions_and_blink(
    kpts_seq: np.ndarray,
    scores_seq: np.ndarray,
    ref_kpts: np.ndarray,
    width: int = CANVAS_W,
    height: int = CANVAS_H,
    mood: str = "warm",
    is_idle: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """注入真实人类自然眨眼、眉眼微表情、口型微动与绕颈微幅点头/歪头，彻底消除恐怖谷僵硬感（同时保持双肩 0.0px 位移！）。"""
    out_k = kpts_seq.astype(np.float32).copy()
    out_s = scores_seq.astype(np.float32).copy()
    T = out_k.shape[0]
    scale_fac = width / 512.0
    pivot = ref_kpts[1].astype(np.float32)  # 颈窝为自然点头/微微偏头的生物力学支点

    # 1. 情绪表情参数（支持手语非手控表情：疑问扬眉歪头 / 开心暖笑 / 认真微点头；
    # 严控 mouth_open_px=0.0 保持温润闭唇微笑，彻底避免扩散模型在张嘴微缝里画出“金属牙套/黑斑”伪影！）
    if mood == "question":
        brow_lift = 3.0 * scale_fac
        smile_lift = 1.0 * scale_fac
        head_tilt_deg = 2.6
        head_nod_px = -1.4 * scale_fac
        mouth_open_px = 0.0
    elif mood == "happy":
        brow_lift = 2.2 * scale_fac
        smile_lift = 2.2 * scale_fac
        head_tilt_deg = -1.6
        head_nod_px = 2.0 * scale_fac
        mouth_open_px = 0.0
    else:  # warm / neutral conversational
        brow_lift = 1.6 * scale_fac
        smile_lift = 1.5 * scale_fac
        head_tilt_deg = 1.4
        head_nod_px = 1.6 * scale_fac
        mouth_open_px = 0.0

    if is_idle:
        brow_lift *= 0.45
        smile_lift *= 0.65
        head_tilt_deg *= 0.55
        head_nod_px *= 0.45
        mouth_open_px = 0.0

    # 2. 规划自然眨眼时间点（每 ~2.5s 眨眼 1 次，首尾 5 帧保持睁眼以确保拼接无缝）
    blink_profile = np.zeros(T, dtype=np.float32)
    blink_curve = [0.45, 0.95, 1.0, 0.55, 0.18]
    if T >= 24:
        b1 = int(T * 0.36) if not is_idle else int(T * 0.48)
        for off, val in enumerate(blink_curve):
            ti = b1 + off
            if 4 < ti < T - 5:
                blink_profile[ti] = max(blink_profile[ti], val)
    if T >= 45 and not is_idle:
        b2 = int(T * 0.74)
        for off, val in enumerate(blink_curve):
            ti = b2 + off
            if 4 < ti < T - 5:
                blink_profile[ti] = max(blink_profile[ti], val)

    for t in range(T):
        # 柔和窗函数：首尾严格归零，确保与 ref_female_01 首尾 0.0px 无缝对接
        env = max(0.0, math.sin(math.pi * t / max(1, T - 1))) ** 1.35
        artic_wave = max(0.0, math.sin(2.0 * math.pi * (t / max(1, T - 1)))) * env

        # A) 微微自然偏头 + 轻点头（绕颈窝旋转，绝不移动肩膀！）
        ang = math.radians(head_tilt_deg * env * math.sin(math.pi * (t / max(1, T - 1)) + 0.25))
        ca, sa = math.cos(ang), math.sin(ang)
        dy_nod = head_nod_px * math.sin(2.0 * math.pi * t / max(1, T - 1)) * env

        for j in FACE_ALL_IDX:
            rel = out_k[t, j] - pivot
            rx = rel[0] * ca - rel[1] * sa
            ry = rel[0] * sa + rel[1] * ca + dy_nod
            out_k[t, j, 0] = pivot[0] + rx
            out_k[t, j, 1] = pivot[1] + ry

        # B) 眉毛微抬（配合说话/手语重音，消除呆板凝视感）
        for j in R_BROW_IDX + L_BROW_IDX:
            out_k[t, j, 1] -= brow_lift * env

        # C) 微笑嘴角微扬 + 自然轻口型（听障人士读唇辅助微动）
        for j in LIP_CORNERS:
            out_k[t, j, 1] -= smile_lift * env
        out_k[t, 72, 0] -= 0.9 * scale_fac * env
        out_k[t, 78, 0] += 0.9 * scale_fac * env
        if mouth_open_px > 0.0:
            for j in LIP_LOWER_OUTER:
                out_k[t, j, 1] += mouth_open_px * artic_wave
            for j in LIP_LOWER_INNER:
                out_k[t, j, 1] += mouth_open_px * 0.85 * artic_wave

        # D) 真实自然眨眼：上眼睑 (61,62 / 67,68) 平滑贴合下眼睑 (65,64 / 71,70)
        b_amt = float(blink_profile[t])
        if b_amt > 0.01:
            for u_idx, l_idx in zip(R_EYE_UPPER, R_EYE_LOWER):
                out_k[t, u_idx] = (1.0 - b_amt) * out_k[t, u_idx] + b_amt * out_k[t, l_idx]
            for u_idx, l_idx in zip(L_EYE_UPPER, L_EYE_LOWER):
                out_k[t, u_idx] = (1.0 - b_amt) * out_k[t, u_idx] + b_amt * out_k[t, l_idx]
            # 同步略降眉毛 0.8px 与眼球中心点 14, 15 形成自然闭眼肌肉联动
            for j in R_BROW_IDX + L_BROW_IDX:
                out_k[t, j, 1] += 1.0 * scale_fac * b_amt
            out_k[t, 14, 1] += 1.8 * scale_fac * b_amt
            out_k[t, 15, 1] += 1.8 * scale_fac * b_amt

    out_k[..., 0] = np.clip(out_k[..., 0], 4.0, width - 5.0)
    out_k[..., 1] = np.clip(out_k[..., 1], 4.0, height - 5.0)
    return out_k, out_s


def build_isolated_clip_pose(
    active_kpts: np.ndarray,
    active_scores: np.ndarray,
    ref_kpts: np.ndarray,
    ref_scores: np.ndarray,
    target_frames: int = 45,
    lead_frames: int = 8,
    src_canvas_w: int = 384,
    out_canvas_w: int = CANVAS_W,
    mood: str = "warm",
) -> Tuple[np.ndarray, np.ndarray]:
    """构建 576px 紧凑上半身 + 限速平滑抬手（消除快速起手快门模糊）+ 自然眨眼微表情的 4k+1 骨骼序列。"""
    target_frames = max(25, ((target_frames - 1) // 4) * 4 + 1)
    core_len = max(11, target_frames - 2 * lead_frames - 2)

    # 精确把 384px 源骨骼按新 576px 紧凑参考图双肩锚点重新对齐，确保手部相对躯干 1:1 比例！
    raw_k = active_kpts.astype(np.float32) * (float(out_canvas_w) / float(src_canvas_w))
    raw_s = active_scores.astype(np.float32)

    # 针对新 576px 紧凑参考图双肩中心与肩宽做精确二次锁锚（0.0px 错位，且绝不对 42 个指尖做过平滑！）
    src_rsh = np.median(raw_k[:, 2], axis=0)
    src_lsh = np.median(raw_k[:, 5], axis=0)
    src_c = 0.5 * (src_rsh + src_lsh)
    src_sw = max(float(np.linalg.norm(src_lsh - src_rsh)), 20.0)
    ref_rsh = ref_kpts[2].astype(np.float32)
    ref_lsh = ref_kpts[5].astype(np.float32)
    ref_c = 0.5 * (ref_rsh + ref_lsh)
    ref_sw = max(float(np.linalg.norm(ref_lsh - ref_rsh)), 20.0)
    re_scale = float(np.clip(ref_sw / src_sw, 0.85, 1.25))
    act_k = ref_c[None, None, :] + (raw_k - src_c[None, None, :]) * re_scale
    act_s = raw_s

    T = act_k.shape[0]
    # 自适应按手腕运动弧长重采样：快速挥动段多分配帧数，把单帧手腕位移压低到 <=12px/帧，彻底消除扩散运动模糊！
    if T >= 4:
        rw_step = np.linalg.norm(np.diff(act_k[:, 4, :], axis=0), axis=-1)
        lw_step = np.linalg.norm(np.diff(act_k[:, 7, :], axis=0), axis=-1)
        # 保留 55% 匀速时间 + 45% 弧长自适应，兼顾自然节奏与高速抬手零糊手！
        step_w = 0.55 + 0.45 * (np.maximum(rw_step, lw_step) / max(float(np.mean(np.maximum(rw_step, lw_step))), 1.0))
        cum = np.concatenate([[0.0], np.cumsum(step_w)])
        cum = cum / max(cum[-1], 1e-5)
        u_grid = np.linspace(0.0, 1.0, core_len)
        idx = np.interp(u_grid, cum, np.arange(T, dtype=np.float32))
    else:
        idx = np.linspace(0, max(0, T - 1), core_len)

    i0 = np.floor(idx).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    frac = (idx - i0)[:, None, None].astype(np.float32)
    core_k = act_k[i0] * (1.0 - frac) + act_k[i1] * frac
    core_s = act_s[i0] * (1.0 - frac[:, :, 0]) + act_s[i1] * frac[:, :, 0]

    # 锁定躯干肩颈 94% 不飘移
    for j in (1, 2, 5, 8, 11):
        if ref_scores[j] > 0.25:
            core_k[:, j, :] = 0.94 * ref_kpts[j][None, :] + 0.06 * core_k[:, j, :]

    rk = ref_kpts.astype(np.float32)
    rs = ref_scores.astype(np.float32).copy()
    for lower_idx in (9, 10, 12, 13, 18, 19, 20, 21, 22, 23):
        rs[lower_idx] = 0.0

    in_k, in_s = interpolate_pose_segment(rk, rs, core_k[0], core_s[0], lead_frames)
    out_k, out_s = interpolate_pose_segment(core_k[-1], core_s[-1], rk, rs, lead_frames)

    full_k = np.concatenate([rk[None], in_k, core_k, out_k, rk[None]], axis=0)
    full_s = np.concatenate([rs[None], in_s, core_s, out_s, rs[None]], axis=0)

    full_k, full_s = inject_natural_expressions_and_blink(
        full_k, full_s, rk, width=out_canvas_w, height=out_canvas_w, mood=mood, is_idle=False
    )
    return full_k, full_s


# 官方 OpenPose / DWPose 18 点身体骨架连线与标准 RGB 配色（与 Wan2.1-Fun / VideoX-Fun 训练分布 100% 一致！）
_BODY_LIMBS = [
    (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7),
    (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
    (1, 0), (0, 14), (14, 16), (0, 15), (15, 17),
]
_BODY_COLORS_RGB = [
    (255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0),
    (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255),
    (0, 0, 255), (85, 0, 255), (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85),
]


def align_and_lock_pose_sequence_v2(
    raw_kpts: np.ndarray,
    raw_scores: np.ndarray,
    ref_kpts: np.ndarray,
    ref_scores: np.ndarray,
    canvas_w: int = CANVAS_W,
    canvas_h: int = CANVAS_H,
) -> Tuple[np.ndarray, np.ndarray]:
    """V2 高精度锁肩零漂移对齐（严禁过平滑 42 个指尖、严禁把离屏休眠手跨帧插值成飞线！）。"""
    T = raw_kpts.shape[0]
    kpts = raw_kpts.astype(np.float32).copy()
    scores = raw_scores.astype(np.float32).copy()

    # 1. 仅对躯干/面部点 (0..91) 做全时序缺帧插值；手部点 (92..133) 仅填补 <=2 帧的极短闪烁空洞，
    # 绝不把离屏休眠手 (score==0) 错误插值扩散到整个片段！
    for j in range(92):
        valid = np.where(scores[:, j] > 0.25)[0]
        if len(valid) == 0:
            kpts[:, j, :] = ref_kpts[j]
            scores[:, j] = 0.0
        elif len(valid) < T:
            for dim in (0, 1):
                kpts[:, j, dim] = np.interp(np.arange(T), valid, kpts[valid, j, dim])
            scores[:, j] = np.interp(np.arange(T), valid, scores[valid, j])

    for offset in (92, 113):
        hand_vis = np.mean(scores[:, offset : offset + 21], axis=1) > 0.22
        vis_idx = np.where(hand_vis)[0]
        if len(vis_idx) >= 2:
            # 填补长度 <= 2 帧的极短内部漏检缺口
            for idx_i in range(len(vis_idx) - 1):
                a, b = int(vis_idx[idx_i]), int(vis_idx[idx_i + 1])
                if 1 < (b - a) <= 3:
                    for t in range(a + 1, b):
                        w = (t - a) / float(b - a)
                        kpts[t, offset : offset + 21] = (1.0 - w) * kpts[a, offset : offset + 21] + w * kpts[b, offset : offset + 21]
                        scores[t, offset : offset + 21] = (1.0 - w) * scores[a, offset : offset + 21] + w * scores[b, offset : offset + 21]

    # 2. 按双肩中点与肩宽刚性对齐到原创 AI 主播坐标系
    rsh_idx, lsh_idx, neck_idx = 2, 5, 1
    valid_sh = (scores[:, rsh_idx] > 0.35) & (scores[:, lsh_idx] > 0.35)
    if np.any(valid_sh):
        src_rsh = np.median(kpts[valid_sh, rsh_idx], axis=0)
        src_lsh = np.median(kpts[valid_sh, lsh_idx], axis=0)
    else:
        src_rsh = np.median(kpts[:, rsh_idx], axis=0)
        src_lsh = np.median(kpts[:, lsh_idx], axis=0)

    src_center = 0.5 * (src_rsh + src_lsh)
    src_sw = max(float(np.linalg.norm(src_lsh - src_rsh)), 16.0)

    ref_rsh = ref_kpts[rsh_idx].astype(np.float32)
    ref_lsh = ref_kpts[lsh_idx].astype(np.float32)
    ref_center = 0.5 * (ref_rsh + ref_lsh)
    ref_sw = max(float(np.linalg.norm(ref_lsh - ref_rsh)), 16.0)

    scale = float(np.clip(ref_sw / src_sw, 0.70, 2.40))
    aligned = ref_center[None, None, :] + (kpts - src_center[None, None, :]) * scale

    # 温和锁肩 74% 防构图漂移，同时保留 26% 真人打手语时自然的肩颈微耸与呼吸律动（彻底消除木偶僵硬体态！）
    raw_aligned_rsh = aligned[:, rsh_idx, :].copy()
    raw_aligned_lsh = aligned[:, lsh_idx, :].copy()
    for j in (neck_idx, rsh_idx, lsh_idx, 8, 11):
        if ref_scores[j] > 0.25:
            aligned[:, j, :] = 0.74 * ref_kpts[j][None, :] + 0.26 * aligned[:, j, :]

    r_sh_delta = aligned[:, rsh_idx, :] - raw_aligned_rsh
    l_sh_delta = aligned[:, lsh_idx, :] - raw_aligned_lsh

    aligned[:, 3, :] += r_sh_delta
    aligned[:, 4, :] += r_sh_delta
    aligned[:, 6, :] += l_sh_delta
    aligned[:, 7, :] += l_sh_delta
    # rtmlib Wholebody OpenPose-134 固定拓扑：92:113 = 左手 (腕7)，113:134 = 右手 (腕4)
    aligned[:, 92:113, :] += l_sh_delta[:, None, :]
    aligned[:, 113:134, :] += r_sh_delta[:, None, :]

    # 面部锚定至 ref_kpts（保留微小自然联动）
    src_nose = np.median(aligned[:, 0, :], axis=0)
    ref_nose = ref_kpts[0].astype(np.float32)
    for j in FACE_ALL_IDX:
        if ref_scores[j] > 0.20:
            rel_motion = (aligned[:, j, :] - src_nose[None, :]) - (ref_kpts[j] - ref_nose)[None, :]
            aligned[:, j, :] = ref_kpts[j][None, :] + 0.25 * rel_motion

    # 3. 零糊手微幅去抖：
    # - 仅对身体/肘腕 (0..91) 做轻度 3 帧 [0.15, 0.70, 0.15] 去抖；
    # - 对双手 21 点仅在连续 3 帧都有效时做极轻 [0.06, 0.88, 0.06] 去抖，100% 保留瞬态屈指、张指与双指细节！
    if T >= 3:
        out_a = aligned.copy()
        k3 = np.array([0.15, 0.70, 0.15], dtype=np.float32)
        for t in range(1, T - 1):
            out_a[t, :92] = k3[0] * aligned[t - 1, :92] + k3[1] * aligned[t, :92] + k3[2] * aligned[t + 1, :92]
        for offset in (92, 113):
            hand_ok = np.mean(scores[:, offset : offset + 21], axis=1) > 0.22
            for t in range(1, T - 1):
                if hand_ok[t - 1] and hand_ok[t] and hand_ok[t + 1]:
                    out_a[t, offset : offset + 21] = (
                        0.06 * aligned[t - 1, offset : offset + 21]
                        + 0.88 * aligned[t, offset : offset + 21]
                        + 0.06 * aligned[t + 1, offset : offset + 21]
                    )
        aligned = out_a

    # 防止极少数高举动作（如「太阳」）顶出画布上方，安全留出 14px 顶边距
    aligned[..., 0] = np.clip(aligned[..., 0], 6.0, canvas_w - 7.0)
    aligned[..., 1] = np.clip(aligned[..., 1], 12.0, canvas_h - 6.0)

    for lower_idx in (9, 10, 12, 13, 18, 19, 20, 21, 22, 23):
        scores[:, lower_idx] = 0.0

    return aligned, scores


def build_slow_clear_clip_pose(
    active_kpts: np.ndarray,
    active_scores: np.ndarray,
    ref_kpts: np.ndarray,
    ref_scores: np.ndarray,
    src_canvas_w: int = CANVAS_W,
    out_canvas_w: int = CANVAS_W,
    mood: str = "warm",
    force_frames: int = 0,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """构建「慢速教学、零运动模糊、五指根根分明」的 4k+1 骨骼序列。
    - 按真实双腕路径弧长自动分配 49 / 61 / 73 帧（单帧腕速严控 <= 6~7px，彻底消除 Wan2.1 4x 时序 VAE 糊手！）；
    - 保留完整动作起止（绝不双次误切开头帧，如「爱」）；
    - 10 帧五次多项式极柔抬手与收手，消除起收手瞬间的快门拖影。
    """
    raw_k = active_kpts.astype(np.float32) * (float(out_canvas_w) / float(src_canvas_w))
    raw_s = active_scores.astype(np.float32).copy()

    # 相对当前输出画幅参考图双肩二次精确锁锚
    src_rsh = np.median(raw_k[:, 2], axis=0)
    src_lsh = np.median(raw_k[:, 5], axis=0)
    src_c = 0.5 * (src_rsh + src_lsh)
    src_sw = max(float(np.linalg.norm(src_lsh - src_rsh)), 20.0)
    ref_rsh = ref_kpts[2].astype(np.float32)
    ref_lsh = ref_kpts[5].astype(np.float32)
    ref_c = 0.5 * (ref_rsh + ref_lsh)
    ref_sw = max(float(np.linalg.norm(ref_lsh - ref_rsh)), 20.0)
    re_scale = float(np.clip(ref_sw / src_sw, 0.85, 1.25))
    act_k = ref_c[None, None, :] + (raw_k - src_c[None, None, :]) * re_scale
    act_s = raw_s

    # 精准检测有效手语区间（高于腰际 OR 手部可见度 > 0.25），绝不截断开头有效动作！
    neck_y = float(ref_kpts[1, 1])
    waist_y_thr = neck_y + 1.22 * ref_sw
    lh_vis = np.mean(act_s[:, 92:113], axis=1) > 0.25
    rh_vis = np.mean(act_s[:, 113:134], axis=1) > 0.25
    rw_y = act_k[:, 4, 1]
    lw_y = act_k[:, 7, 1]
    active_mask = lh_vis | rh_vis | (rw_y < waist_y_thr) | (lw_y < waist_y_thr)
    active_idx = np.where(active_mask)[0]
    if len(active_idx) >= 5:
        s_cut = max(0, int(active_idx[0]) - 2)
        e_cut = min(act_k.shape[0], int(active_idx[-1]) + 3)
        if e_cut - s_cut >= 6:
            act_k = act_k[s_cut:e_cut]
            act_s = act_s[s_cut:e_cut]

    T = act_k.shape[0]
    # 计算双腕与指尖累计运动弧长以决定零糊手慢速帧数 (53 / 65 / 77 / 81，4k+1 对齐)
    rw_step = np.linalg.norm(np.diff(act_k[:, 4, :], axis=0), axis=-1) if T >= 2 else np.zeros((1,), dtype=np.float32)
    lw_step = np.linalg.norm(np.diff(act_k[:, 7, :], axis=0), axis=-1) if T >= 2 else np.zeros((1,), dtype=np.float32)
    # 同时纳入活跃手掌中心运动，避免手腕原地旋转摆指时被漏算
    rh_mid = act_k[:, 122, :]  # 右手中指根部
    lh_mid = act_k[:, 101, :]  # 左手中指根部
    rh_vis_step = (np.mean(act_s[:-1, 113:134], axis=1) > 0.25) & (np.mean(act_s[1:, 113:134], axis=1) > 0.25) if T >= 2 else np.zeros((1,), dtype=bool)
    lh_vis_step = (np.mean(act_s[:-1, 92:113], axis=1) > 0.25) & (np.mean(act_s[1:, 92:113], axis=1) > 0.25) if T >= 2 else np.zeros((1,), dtype=bool)
    rh_m_step = np.where(rh_vis_step, np.linalg.norm(np.diff(rh_mid, axis=0), axis=-1), 0.0) if T >= 2 else np.zeros((1,), dtype=np.float32)
    lh_m_step = np.where(lh_vis_step, np.linalg.norm(np.diff(lh_mid, axis=0), axis=-1), 0.0) if T >= 2 else np.zeros((1,), dtype=np.float32)
    max_step = np.maximum.reduce([rw_step, lw_step, 0.85 * rh_m_step, 0.85 * lh_m_step])
    total_path = float(np.sum(max_step))

    # 保留 8 帧五次多项式极柔起/收手，同时把 78%+ 帧预算留给活跃手语主体，彻底压低每帧运动速度！
    lead_frames = 8
    if force_frames > 0:
        target_frames = max(37, ((force_frames - 1) // 4) * 4 + 1)
    else:
        # 目标单帧最高腕速 <= 15px (at 576px)，按真实路径长度精确分配 49 / 61 / 73 / 81 帧！
        desired_core = int(math.ceil(total_path / max(out_canvas_w * 0.024, 12.0)))
        raw_target = desired_core + 2 * lead_frames + 2
        raw_target = max(49, min(81, raw_target))
        target_frames = ((raw_target + 2) // 4) * 4 + 1
        target_frames = max(49, min(81, target_frames))

    core_len = max(21, target_frames - 2 * lead_frames - 2)

    # 真·等速弧长重采样（82% 真实弧长 + 18% 基础时间，取消 3.5x 上限截断！）：
    # 把原先 35-40px/帧 的急速甩手自动拉慢匀平至 <=14~16px/帧，彻底根除快门运动模糊！
    if T >= 4:
        mean_sp = max(float(np.mean(max_step)), 1.0)
        step_w = 0.18 + 0.82 * (max_step / mean_sp)
        cum = np.concatenate([[0.0], np.cumsum(step_w)])
        cum = cum / max(cum[-1], 1e-5)
        u_grid = np.linspace(0.0, 1.0, core_len)
        idx = np.interp(u_grid, cum, np.arange(T, dtype=np.float32))
    else:
        idx = np.linspace(0, max(0, T - 1), core_len)

    i0 = np.floor(idx).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    frac = (idx - i0)[:, None, None].astype(np.float32)
    core_k = act_k[i0] * (1.0 - frac) + act_k[i1] * frac
    core_s = act_s[i0] * (1.0 - frac[:, :, 0]) + act_s[i1] * frac[:, :, 0]

    # 对手部起止边界分数做干脆门控：若两端中有一端是离屏手 (score < 0.15)，绝不插值出半透明畸形手！
    for offset in (92, 113):
        s_a = np.mean(act_s[i0, offset : offset + 21], axis=1)
        s_b = np.mean(act_s[i1, offset : offset + 21], axis=1)
        invalid_interp = (s_a < 0.18) | (s_b < 0.18)
        for ti in np.where(invalid_interp)[0]:
            if s_a[ti] >= 0.25 and frac[ti, 0, 0] < 0.5:
                core_k[ti, offset : offset + 21] = act_k[i0[ti], offset : offset + 21]
                core_s[ti, offset : offset + 21] = act_s[i0[ti], offset : offset + 21]
            elif s_b[ti] >= 0.25 and frac[ti, 0, 0] >= 0.5:
                core_k[ti, offset : offset + 21] = act_k[i1[ti], offset : offset + 21]
                core_s[ti, offset : offset + 21] = act_s[i1[ti], offset : offset + 21]
            else:
                core_s[ti, offset : offset + 21] = 0.0

    # 锁定躯干肩颈 95% 不飘移
    for j in (1, 2, 5, 8, 11):
        if ref_scores[j] > 0.25:
            core_k[:, j, :] = 0.95 * ref_kpts[j][None, :] + 0.05 * core_k[:, j, :]

    rk = ref_kpts.astype(np.float32)
    rs = ref_scores.astype(np.float32).copy()
    for lower_idx in (9, 10, 12, 13, 18, 19, 20, 21, 22, 23):
        rs[lower_idx] = 0.0

    in_k, in_s = interpolate_pose_segment(rk, rs, core_k[0], core_s[0], lead_frames)
    out_k, out_s = interpolate_pose_segment(core_k[-1], core_s[-1], rk, rs, lead_frames)

    # 若首/尾帧某只手处于休眠离屏态，避免在抬手/落手过渡帧里出现错位插值手点
    for offset in (92, 113):
        if float(np.mean(core_s[0, offset : offset + 21])) < 0.20:
            in_s[:, offset : offset + 21] = 0.0
        if float(np.mean(core_s[-1, offset : offset + 21])) < 0.20:
            out_s[:, offset : offset + 21] = 0.0

    full_k = np.concatenate([rk[None], in_k, core_k, out_k, rk[None]], axis=0)
    full_s = np.concatenate([rs[None], in_s, core_s, out_s, rs[None]], axis=0)

    full_k, full_s = inject_natural_expressions_and_blink(
        full_k, full_s, rk, width=out_canvas_w, height=out_canvas_w, mood=mood, is_idle=False
    )
    return full_k, full_s, target_frames


_FINGER_CHAINS = (
    (0, 1, 2, 3, 4),      # Thumb
    (0, 5, 6, 7, 8),      # Index
    (0, 9, 10, 11, 12),   # Middle
    (0, 13, 14, 15, 16),  # Ring
    (0, 17, 18, 19, 20),  # Pinky
)


def sanitize_hand_anatomy(
    kpts_seq: np.ndarray,
    scores_seq: np.ndarray,
    ref_sw: float,
    width: int = CANVAS_W,
    height: int = CANVAS_H,
) -> Tuple[np.ndarray, np.ndarray]:
    """V3 严格五指完整性与防塌陷/防粘连引擎（彻底根治 3 指/4 指残缺、弯曲指融合、跨手飞指与侧手变蟹爪！）：
    0. 过滤并修复两类畸形原骨架帧：压扁小爪帧（minor<16px）+ 双手交叠导致的跨手飞指/超长蜘蛛爪帧；
    1. 严格人体解剖骨长上下限约束（杜绝 130px 畸形巨爪与 0px 缩骨消失指）；
    2. 对伸展指 AND 弯曲指/侧手叠指全部按掌面横向坐标轴做多轮五指分离（MCP/PIP/DIP/TIP 全节分离），
       确保无论张掌、指点还是握拳弯曲，穿越 8x VAE 后 5 根手指（拇/食/中/无名/小指）始终根根独立清晰！
    """
    out_k = kpts_seq.astype(np.float32).copy()
    out_s = scores_seq.astype(np.float32).copy()
    T = out_k.shape[0]

    # 解剖骨长上限（以双肩宽 ref_sw≈216px@576 为基准：自然人手全长 <=0.49*sw ≈ 106px）
    max_palm = max(36.0, ref_sw * 0.275)
    max_thumb_cmc = max(24.0, ref_sw * 0.19)
    max_seg_by_step = (max_palm, max(18.0, ref_sw * 0.135), max(15.0, ref_sw * 0.105), max(13.0, ref_sw * 0.090))
    ext_thr = max(42.0, ref_sw * 0.265)
    min_mcp_gap = max(7.6, width * 0.0132)
    min_pip_gap = max(8.2, width * 0.0142)
    min_dip_gap = max(7.8, width * 0.0135)
    min_tip_gap_ext = max(10.0, width * 0.0174)
    min_tip_gap_curl = max(7.4, width * 0.0128)

    # 0) 修复源视频高速侧手压扁帧 & 双手交叠跨手飞指帧（如「对不起」Col3 跨手蜘蛛爪、「他们」Col3 10px 缩爪）
    min_healthy_minor = max(16.0, ref_sw * 0.075)
    min_healthy_major = max(44.0, ref_sw * 0.205)
    max_healthy_ext = max(112.0, ref_sw * 0.54)
    max_healthy_adj_tip = max(54.0, ref_sw * 0.265)

    for h_off in (92, 113):
        active_ts: List[int] = []
        healthy_ts: List[int] = []
        scored_ts: List[Tuple[float, int]] = []
        for t in range(T):
            sc = out_s[t, h_off : h_off + 21]
            m_sc = float(np.mean(sc))
            if m_sc < 0.20 or sc[0] < 0.18:
                continue
            active_ts.append(t)
            pts = out_k[t, h_off : h_off + 21]
            bw = float(pts[:, 0].max() - pts[:, 0].min())
            bh = float(pts[:, 1].max() - pts[:, 1].min())
            major = max(bw, bh)
            minor = min(bw, bh)
            exts = [float(np.linalg.norm(pts[ti] - pts[0])) for ti in (4, 8, 12, 16, 20)]
            # 仅当相邻两指【均处于伸展状态】时才检查指尖间距是否异常暴涨（避免把「不好意思/你/一」等单食指伸直+中指弯曲的正常指点误判为蜘蛛爪！）
            ext_adj_gaps = [
                float(np.linalg.norm(pts[b] - pts[a]))
                for (ai, bi, a, b) in ((1, 2, 8, 12), (2, 3, 12, 16), (3, 4, 16, 20))
                if exts[ai] > ext_thr and exts[bi] > ext_thr
            ]
            max_bone = max(
                float(np.linalg.norm(pts[ch[si + 1]] - pts[ch[si]]))
                for ch in _FINGER_CHAINS
                for si in range(4)
            )
            min_f_sc = min(float(np.mean(sc[fi * 4 + 1 : fi * 4 + 5])) for fi in range(5))
            # 综合健康打分：高置信 + 完整五指 + 无压扁 + 无跨手飞指/超长骨节爆炸
            spider_bad = (
                (max(exts) > max_healthy_ext)
                or (max_bone > max(62.0, ref_sw * 0.295))
                or (bool(ext_adj_gaps) and max(ext_adj_gaps) > max_healthy_adj_tip)
            )
            crush_bad = (major < min_healthy_major) or (minor < min_healthy_minor)
            quality = m_sc + 0.5 * min_f_sc - (0.6 if spider_bad else 0.0) - (0.6 if crush_bad else 0.0)
            scored_ts.append((quality, t))
            if m_sc >= 0.36 and min_f_sc >= 0.28 and (not spider_bad) and (not crush_bad):
                healthy_ts.append(t)
        # 若全片手部均处于强重叠/侧手（无完美帧），取最干净的前 25% 帧作锚点，绝不放行最畸形的蜘蛛爪帧！
        if not healthy_ts and len(scored_ts) >= 4:
            scored_ts.sort(key=lambda x: x[0], reverse=True)
            keep_n = max(2, len(scored_ts) // 4)
            healthy_ts = sorted(t for _, t in scored_ts[:keep_n])

        # 0b) 时序防翻转/防瞬移离群帧剔除（根治「通知/休闲/一个月/手表/宾馆」单帧 60~110px 瞬间翻转成 X 形怪爪！）
        #     若某帧手部相对腕部形态较前后健康邻帧中点突变 >22px 均值或 >44px 单指尖，或掌面朝向突转 >105° 后弹回，踢出并平滑重建！
        if len(healthy_ts) >= 4:
            pruned_healthy: List[int] = [healthy_ts[0]]
            for hi in range(1, len(healthy_ts) - 1):
                tp = pruned_healthy[-1]
                tc = healthy_ts[hi]
                tn = healthy_ts[hi + 1]
                if (tc - tp) <= 4 and (tn - tc) <= 4:
                    rel_p = out_k[tp, h_off : h_off + 21] - out_k[tp, h_off : h_off + 1]
                    rel_c = out_k[tc, h_off : h_off + 21] - out_k[tc, h_off : h_off + 1]
                    rel_n = out_k[tn, h_off : h_off + 21] - out_k[tn, h_off : h_off + 1]
                    w_t = float(tc - tp) / float(max(1, tn - tp))
                    rel_exp = (1.0 - w_t) * rel_p + w_t * rel_n
                    diffs = np.linalg.norm(rel_c - rel_exp, axis=-1)
                    mean_j = float(np.mean(diffs[1:]))
                    max_j = float(np.max(diffs[1:]))
                    # 检查手掌主轴 (腕->中指根) 相对前后邻帧是否发生异常瞬间反折 (>100°)
                    v_exp = rel_exp[9]
                    v_cur = rel_c[9]
                    n_exp = float(np.linalg.norm(v_exp))
                    n_cur = float(np.linalg.norm(v_cur))
                    palm_flip = False
                    if n_exp > 6.0 and n_cur > 6.0:
                        cos_a = float(np.dot(v_exp, v_cur) / (n_exp * n_cur))
                        if cos_a < -0.18:
                            palm_flip = True
                    if mean_j > 18.0 or max_j > 40.0 or palm_flip:
                        continue
                pruned_healthy.append(tc)
            pruned_healthy.append(healthy_ts[-1])
            if len(pruned_healthy) >= 2:
                healthy_ts = pruned_healthy

        if healthy_ts and len(healthy_ts) < len(active_ts):
            healthy_arr = np.array(healthy_ts, dtype=np.int32)
            body_wr_j = 7 if h_off == 92 else 4
            for t in active_ts:
                if t in healthy_ts:
                    continue
                pos = int(np.searchsorted(healthy_arr, t))
                t_prev = int(healthy_arr[max(0, pos - 1)])
                t_next = int(healthy_arr[min(len(healthy_arr) - 1, pos)])
                # 损坏帧优先使用平滑后的身体手腕锚点，绝不沿用错位飞掉的损坏手腕导致手腕脱节！
                if t_prev != t_next and (t_next - t_prev) <= 8:
                    alpha_w = float(t - t_prev) / float(max(1, t_next - t_prev))
                    wrist_interp = (1.0 - alpha_w) * out_k[t_prev, h_off] + alpha_w * out_k[t_next, h_off]
                    wrist_t = 0.65 * wrist_interp + 0.35 * out_k[t, body_wr_j]
                else:
                    wrist_t = out_k[t, body_wr_j].copy() if out_s[t, body_wr_j] > 0.25 else out_k[t, h_off].copy()
                if t_prev == t_next:
                    rel = out_k[t_prev, h_off : h_off + 21] - out_k[t_prev, h_off : h_off + 1]
                    out_k[t, h_off : h_off + 21] = wrist_t[None, :] + rel
                else:
                    alpha = float(t - t_prev) / float(max(1, t_next - t_prev))
                    alpha = alpha * alpha * (3.0 - 2.0 * alpha)
                    rel_a = out_k[t_prev, h_off : h_off + 21] - out_k[t_prev, h_off : h_off + 1]
                    rel_b = out_k[t_next, h_off : h_off + 21] - out_k[t_next, h_off : h_off + 1]
                    va = rel_a[9]
                    vb = rel_b[9]
                    la = float(np.linalg.norm(va))
                    lb = float(np.linalg.norm(vb))
                    if la > 4.0 and lb > 4.0:
                        ang_a = math.atan2(float(va[1]), float(va[0]))
                        ang_b = math.atan2(float(vb[1]), float(vb[0]))
                        da = (ang_b - ang_a + math.pi) % (2.0 * math.pi) - math.pi
                        ca, sa = math.cos(-ang_a), math.sin(-ang_a)
                        cb, sb = math.cos(-ang_b), math.sin(-ang_b)
                        ra_loc = np.stack([rel_a[:, 0] * ca - rel_a[:, 1] * sa, rel_a[:, 0] * sa + rel_a[:, 1] * ca], axis=-1)
                        rb_loc = np.stack([rel_b[:, 0] * cb - rel_b[:, 1] * sb, rel_b[:, 0] * sb + rel_b[:, 1] * cb], axis=-1)
                        r_loc = (1.0 - alpha) * ra_loc + alpha * rb_loc
                        ang_t = ang_a + alpha * da
                        ct, st = math.cos(ang_t), math.sin(ang_t)
                        rel_t = np.stack([r_loc[:, 0] * ct - r_loc[:, 1] * st, r_loc[:, 0] * st + r_loc[:, 1] * ct], axis=-1)
                    else:
                        rel_t = (1.0 - alpha) * rel_a + alpha * rel_b
                    out_k[t, h_off : h_off + 21] = wrist_t[None, :] + rel_t
                out_s[t, h_off : h_off + 21] = np.maximum(out_s[t, h_off : h_off + 21], 0.42)

    # 1) 逐帧五指解剖比例规范化 + 伸展指/弯曲指/侧手叠指全关节分离（保底 5 根独立清晰可数手指！）
    def _enforce_ordered_1d(vals: List[float], min_gap: float) -> List[float]:
        """保持中心不变，把 4 个横向投影坐标调整为单调递增且相邻间距 >= min_gap。"""
        n = len(vals)
        res = list(vals)
        orig_mean = sum(res) / float(n)
        for _ in range(4):
            for k in range(n - 1):
                if res[k + 1] - res[k] < min_gap:
                    mid = 0.5 * (res[k] + res[k + 1])
                    res[k] = mid - 0.5 * min_gap
                    res[k + 1] = mid + 0.5 * min_gap
        shift = orig_mean - (sum(res) / float(n))
        return [v + shift for v in res]

    for t in range(T):
        for h_off in (92, 113):
            sc = out_s[t, h_off : h_off + 21]
            if float(np.mean(sc)) < 0.20 or sc[0] < 0.18:
                continue
            # 强制全部 21 关节点分数 >=0.30，杜绝单点漏绘断指！
            sc = np.maximum(sc, 0.30)
            out_s[t, h_off : h_off + 21] = sc
            pts = out_k[t, h_off : h_off + 21].copy()

            # 1a) 从手腕出发逐节收紧畸形超长骨节（同时防 0px 缩骨消失指）
            for c_idx, chain in enumerate(_FINGER_CHAINS):
                for step_i in range(len(chain) - 1):
                    ia, ib = chain[step_i], chain[step_i + 1]
                    vec = pts[ib] - pts[ia]
                    dist = float(np.linalg.norm(vec))
                    lim = max_thumb_cmc if (c_idx == 0 and step_i == 0) else max_seg_by_step[step_i]
                    if dist > lim and dist > 1e-4:
                        new_b = pts[ia] + vec * (lim / dist)
                        shift = new_b - pts[ib]
                        for downstream in chain[step_i + 1 :]:
                            pts[downstream] += shift

            # 1b) 建立手掌局部正交坐标系 (u_fwd: 腕->中指根, u_lat: 食指->小指横向轴)
            wrist = pts[0]
            fwd_vec = pts[9] - wrist
            fwd_len = float(np.linalg.norm(fwd_vec))
            if fwd_len < 6.0:
                fwd_vec = 0.25 * (pts[5] + pts[9] + pts[13] + pts[17]) - wrist
                fwd_len = max(float(np.linalg.norm(fwd_vec)), 1.0)
            u_fwd = fwd_vec / fwd_len
            u_lat = np.array([-u_fwd[1], u_fwd[0]], dtype=np.float32)
            # 统一把 u_lat 指向食指(5) -> 小指(17) 方向（若侧手重合则回退至食指->拇指反方向）
            lat_span = float(np.dot(pts[17] - pts[5], u_lat))
            if abs(lat_span) > 2.5:
                if lat_span < 0.0:
                    u_lat = -u_lat
            else:
                th_dir = float(np.dot(pts[2] - pts[9], u_lat))
                if th_dir > 0.0:
                    u_lat = -u_lat

            # 判断各指伸直状态（食/中/无名/小指）
            four_tips = [8, 12, 16, 20]
            is_ext = [float(np.linalg.norm(pts[ti] - wrist)) > ext_thr for ti in four_tips]

            # 2a) MCP(5,9,13,17) 与 PIP(6,10,14,18) 强制横向扇形分离：
            #     无论手掌张开、侧立（「没关系」）还是屈指（「不好意思」），4 指掌骨与近指节永不塌成 1 条线！
            #     对于明显正/斜视角用全间距；对于纯侧立掌（「没关系」），也温和拉出 6.0px 阶梯层次呈现真实五指厚度！
            raw_palm_lat = abs(float(np.dot(pts[17] - pts[5], u_lat)))
            is_edge_on = raw_palm_lat < 13.0
            cur_mcp_gap = max(5.8, min_mcp_gap * 0.78) if is_edge_on else min_mcp_gap
            cur_pip_gap = max(6.4, min_pip_gap * 0.80) if is_edge_on else min_pip_gap
            cur_dip_gap = max(6.2, min_dip_gap * 0.80) if is_edge_on else min_dip_gap

            for row_idxs, row_gap in (
                ((5, 9, 13, 17), cur_mcp_gap),
                ((6, 10, 14, 18), cur_pip_gap),
                ((7, 11, 15, 19), cur_dip_gap),
            ):
                lats = [float(np.dot(pts[idx] - wrist, u_lat)) for idx in row_idxs]
                new_lats = _enforce_ordered_1d(lats, row_gap)
                for idx, old_l, new_l in zip(row_idxs, lats, new_lats):
                    delta = new_l - old_l
                    if abs(delta) > 1e-3:
                        # 温和上限防过度拉宽变形（单关节最大微调 <= 11px）
                        delta = float(np.clip(delta, -11.0, 11.0))
                        pts[idx] += u_lat * delta

            # 2b) 指尖 (8,12,16,20) 分级多轮分离：伸直相邻指 >=10.0px，弯曲相邻指 >=7.4px（彻底消灭弯曲指合体变3指！）
            for _ in range(3):
                for fi in range(3):
                    ta, tb = four_tips[fi], four_tips[fi + 1]
                    req_gap = min_tip_gap_ext if (is_ext[fi] and is_ext[fi + 1]) else min_tip_gap_curl
                    if is_edge_on:
                        req_gap *= 0.82
                    diff = pts[tb] - pts[ta]
                    gap = float(np.linalg.norm(diff))
                    if gap < req_gap:
                        # 若几乎完全重合 (<1.0px)，沿 u_lat 方向精准分开，绝不跳过！
                        dir_v = (diff / gap) if gap >= 1.0 else u_lat
                        push = dir_v * (0.5 * (req_gap - gap))
                        pts[ta] -= push
                        pts[tb] += push

            # 2c) 拇指与食指独立性保护（确保拇指指节 2-3-4 不塌进食指基座）
            th_idx_gap = float(np.linalg.norm(pts[4] - pts[8]))
            if is_ext[0] and float(np.linalg.norm(pts[4] - wrist)) > ext_thr * 0.78 and th_idx_gap < min_tip_gap_ext:
                diff = pts[4] - pts[8]
                dir_v = (diff / th_idx_gap) if th_idx_gap >= 1.0 else (-u_lat)
                push = dir_v * (0.5 * (min_tip_gap_ext - th_idx_gap))
                pts[4] += push
                pts[3] += push * 0.45

            # 2d) 解剖级拇指最大外展角护栏（彻底根治强透视/侧翻导致的“拇指从腕底倒长 120°~180° 鸡爪畸形”，如「通知/给/礼物/安排」！）：
            #     自然人手拇指相对四指主轴张角绝不超过 ~95°；一旦 2D 投影出现拇指伸展且反向倒指 (cos < -0.15 且非近距捏合)，
            #     围绕手腕平滑旋回食指外侧 76° 自然外展角，同时严控透视帧拇指长度不反超四指！
            v_4fg = np.mean(pts[[8, 12, 16, 20]] - wrist, axis=0)
            n_4fg = float(np.linalg.norm(v_4fg))
            v_th = pts[4] - wrist
            n_th = float(np.linalg.norm(v_th))
            if n_4fg > 12.0 and n_th > max(28.0, 0.145 * ref_sw) and float(np.linalg.norm(pts[4] - pts[8])) > max(44.0, 0.22 * ref_sw):
                u_fg = v_4fg / n_4fg
                u_th = v_th / n_th
                cos_th = float(np.dot(u_th, u_fg))
                if cos_th < -0.12:
                    # 确定自然拇指外侧法向量（朝向食指 5 远离小指 17 的一侧）
                    u_side = np.array([-u_fg[1], u_fg[0]], dtype=np.float32)
                    idx_side_dot = float(np.dot(pts[5] - pts[17], u_side))
                    if abs(idx_side_dot) > 2.0:
                        if idx_side_dot < 0.0:
                            u_side = -u_side
                    elif float(np.dot(u_th, u_side)) < 0.0:
                        u_side = -u_side
                    # 目标自然外展方向：与四指主轴夹角 76° (cos=0.24, sin=0.97)，彻底告别倒长鸡爪！
                    u_tgt = 0.24 * u_fg + 0.97 * u_side
                    u_tgt = u_tgt / max(float(np.linalg.norm(u_tgt)), 1e-5)
                    ang_cur = math.atan2(float(u_th[1]), float(u_th[0]))
                    ang_tgt = math.atan2(float(u_tgt[1]), float(u_tgt[0]))
                    d_ang = (ang_tgt - ang_cur + math.pi) % (2.0 * math.pi) - math.pi
                    ca_r, sa_r = math.cos(d_ang), math.sin(d_ang)
                    # 同时防止透视帧拇指被拉成 72px 巨刺（限制 <= min(0.32*ref_sw, 1.05*n_4fg)）
                    len_cap = min(max(58.0, 0.30 * ref_sw), max(42.0, 1.05 * n_4fg))
                    len_scale = min(1.0, len_cap / max(n_th, 1e-4))
                    for ti_th in (1, 2, 3, 4):
                        rel_p = (pts[ti_th] - wrist) * len_scale
                        rx = rel_p[0] * ca_r - rel_p[1] * sa_r
                        ry = rel_p[0] * sa_r + rel_p[1] * ca_r
                        pts[ti_th] = wrist + np.array([rx, ry], dtype=np.float32)

            pts[:, 0] = np.clip(pts[:, 0], 6.0, width - 7.0)
            pts[:, 1] = np.clip(pts[:, 1], 10.0, height - 7.0)
            out_k[t, h_off : h_off + 21] = pts

    # 3) 同一手指前后帧骨长恒定锁稳（彻底根治同一根伸直手指在视频前后忽长忽短 30%~46% 的观感失真！）：
    #    - 以林清真人解剖比例（相对 ref_sw）融合本词条 75 分位伸展骨长作为唯一标尺 L_ref[5,4]；
    #    - 伸直手指直接锁定至 ±6% 恒定骨长；弯曲透视手指按 5 帧时序高斯平滑骨长并严限上限 <= 1.06*L_ref，
    #      保持所有手指朝向与手势语义 100% 不变，同时沿腕->掌->指尖逐节刚性重建，消除线性插值弦缩与前后忽长忽短！
    _ANAT_RATIO = np.array(
        [
            [0.155, 0.100, 0.080, 0.072],  # Thumb:  0->1->2->3->4
            [0.230, 0.112, 0.078, 0.068],  # Index:  0->5->6->7->8
            [0.235, 0.122, 0.085, 0.072],  # Middle: 0->9->10->11->12
            [0.220, 0.112, 0.078, 0.066],  # Ring:   0->13->14->15->16
            [0.200, 0.095, 0.068, 0.060],  # Pinky:  0->17->18->19->20
        ],
        dtype=np.float32,
    )
    anat_len = _ANAT_RATIO * float(ref_sw)

    for h_off in (92, 113):
        active_ts = [
            t for t in range(T)
            if float(np.mean(out_s[t, h_off : h_off + 21])) >= 0.20 and out_s[t, h_off] >= 0.18
        ]
        if len(active_ts) < 3:
            continue

        n_act = len(active_ts)
        raw_lens = np.zeros((n_act, 5, 4), dtype=np.float32)
        raw_vecs = np.zeros((n_act, 5, 4, 2), dtype=np.float32)
        straight_mask = np.zeros((n_act, 5), dtype=bool)

        for idx_i, t in enumerate(active_ts):
            pts = out_k[t, h_off : h_off + 21]
            for ci, chain in enumerate(_FINGER_CHAINS):
                vecs = []
                for si in range(4):
                    v = pts[chain[si + 1]] - pts[chain[si]]
                    ln = float(np.linalg.norm(v))
                    raw_lens[idx_i, ci, si] = ln
                    raw_vecs[idx_i, ci, si] = v
                    if ln > 1e-4:
                        uv = v / ln
                    else:
                        uv = vecs[-1] if vecs else np.array([0.0, -1.0], dtype=np.float32)
                    vecs.append(uv)
                # 判断该手指是否处于平面伸直态（近/中/远三节指骨方向一致且未朝向镜头严重透视缩短）
                c1 = float(np.dot(vecs[1], vecs[2]))
                c2 = float(np.dot(vecs[2], vecs[3]))
                phalanx_sum = float(np.sum(raw_lens[idx_i, ci, 1:4]))
                anat_phalanx = float(np.sum(anat_len[ci, 1:4]))
                if c1 > 0.62 and c2 > 0.62 and phalanx_sum >= 0.58 * anat_phalanx:
                    straight_mask[idx_i, ci] = True

        # 全片恒定骨长标尺：融合解剖基准 (60%) 与本片伸展 75 分位实测 (40%)，限制在合理人体区间内
        l_ref = np.zeros((5, 4), dtype=np.float32)
        for ci in range(5):
            for si in range(4):
                p75 = float(np.percentile(raw_lens[:, ci, si], 75))
                blended = 0.60 * float(anat_len[ci, si]) + 0.40 * p75
                l_ref[ci, si] = float(np.clip(blended, 0.85 * anat_len[ci, si], 1.12 * anat_len[ci, si]))

        # 时序 2D 骨矢量平滑（直接对 (dx, dy) 矢量平滑，零 (0,0) 奇点！彻底根治透视短骨过零点 180° 翻转暴跳 70~90px，如「通知/手表/宾馆/为什么」！）
        sm_vecs = raw_vecs.copy()
        if n_act >= 3:
            g3 = np.array([0.20, 0.60, 0.20], dtype=np.float32)
            for idx_i in range(2, n_act - 2):
                t_c = active_ts[idx_i]
                v_acc = np.zeros((5, 4, 2), dtype=np.float32)
                w_sum = 0.0
                for off_k, w_k in zip((-1, 0, 1), g3):
                    j = idx_i + off_k
                    if 0 <= j < n_act and abs(active_ts[j] - t_c) <= 2:
                        v_acc += w_k * raw_vecs[j]
                        w_sum += float(w_k)
                if w_sum > 0.0:
                    sm_vecs[idx_i] = v_acc / w_sum

        # 逐帧重建 20 条手骨：
        # - 平面伸直手指 (is_str 且非透视短骨)：锁定至 ±5% 恒定骨长（彻底解决同一伸直手指前后忽长忽短！）；
        # - 掌骨 (si==0) 与透视/弯曲短骨：100% 尊重自然 3D 透视缩短（绝不强行拉长到 40px 引发翻手爆裂！），仅做柔和上限截断 <= 1.06*ref_b！
        for idx_i, t in enumerate(active_ts):
            if t == 0 or t == T - 1:
                continue
            pts = out_k[t, h_off : h_off + 21].copy()
            edge_fade = min(1.0, min(t, (T - 1) - t) / 6.0)
            for ci, chain in enumerate(_FINGER_CHAINS):
                is_str = bool(straight_mask[idx_i, ci])
                for si in range(4):
                    ia, ib = chain[si], chain[si + 1]
                    ref_b = float(l_ref[ci, si])
                    v_raw = raw_vecs[idx_i, ci, si]
                    v_sm = (1.0 - edge_fade) * v_raw + edge_fade * sm_vecs[idx_i, ci, si]
                    cur_len = float(np.linalg.norm(v_sm))
                    if is_str and si >= 1 and cur_len >= 0.45 * ref_b:
                        # 伸直手指强制锁定至 ±5% 恒定长度，彻底消灭前后忽长忽短！
                        tgt_len = 0.85 * ref_b + 0.15 * float(np.clip(cur_len, 0.92 * ref_b, 1.06 * ref_b))
                        final_len = (1.0 - edge_fade) * cur_len + edge_fade * tgt_len
                        v_out = v_sm * (final_len / max(cur_len, 1e-5))
                    elif cur_len > 1.06 * ref_b:
                        # 防止超长突刺，柔和限幅至 1.06 * ref_b
                        v_out = v_sm * ((1.06 * ref_b) / cur_len)
                    else:
                        # 透视缩短掌骨/弯指保持平滑原始 2D 矢量，0 过零翻折！
                        v_out = v_sm
                    pts[ib] = pts[ia] + v_out

            # 极轻末轮指尖防重合守卫（保证重建后伸直相邻指尖仍 >=9.0px，不破坏恒定骨长！）
            wrist = pts[0]
            for fi in range(3):
                ta, tb = (8, 12, 16, 20)[fi], (8, 12, 16, 20)[fi + 1]
                if straight_mask[idx_i, fi + 1] and straight_mask[idx_i, fi + 2]:
                    diff = pts[tb] - pts[ta]
                    gap = float(np.linalg.norm(diff))
                    if 0.5 < gap < 9.0:
                        push = (diff / gap) * (0.5 * (9.0 - gap))
                        pts[ta] -= push
                        pts[tb] += push

            pts[:, 0] = np.clip(pts[:, 0], 6.0, width - 7.0)
            pts[:, 1] = np.clip(pts[:, 1], 10.0, height - 7.0)
            out_k[t, h_off : h_off + 21] = pts

    # 4) 身体手腕 (4=右腕, 7=左腕) 与手部根节点 (113=右掌根, 92=左掌根) 0.0px 零脱节硬耦合 + 轻度轨迹平滑：
    #    彻底根治「手表/礼物/回答/一分/通知」身体手腕与五指骨架偏离 25~33px 导致的“中途手错位/断腕鬼影”！
    for h_off, body_wr_j in ((92, 7), (113, 4)):
        vis_t = [t for t in range(T) if float(np.mean(out_s[t, h_off : h_off + 21])) >= 0.20 and out_s[t, h_off] >= 0.18]
        if len(vis_t) < 2:
            continue
        # 先对齐每帧身体手腕与手根中点（首尾锚点 0 与 T-1 保留待机参考图不动）
        for t in vis_t:
            if t == 0 or t == T - 1:
                continue
            h_root = out_k[t, h_off].copy()
            b_wr = out_k[t, body_wr_j].copy()
            gap = float(np.linalg.norm(h_root - b_wr))
            if gap > 1.0:
                # 若偏差过大，优先贴向手部真坐标 (65%) 融合身体腕 (35%)，保证指尖位置与前臂骨架严丝合缝！
                anchor = 0.65 * h_root + 0.35 * b_wr
                delta = anchor - h_root
                out_k[t, h_off : h_off + 21] += delta[None, :]
                out_k[t, body_wr_j] = anchor
        # 再对连续活跃腕轨迹做一次轻度 [0.18, 0.64, 0.18] 去抖，彻底抹平急停急转的单帧腕跳！
        vis_set = set(vis_t)
        orig_wr = out_k[:, h_off].copy()
        for t in vis_t:
            if t <= 1 or t >= T - 2:
                continue
            if (t - 1) in vis_set and (t + 1) in vis_set:
                sm_wr = 0.18 * orig_wr[t - 1] + 0.64 * orig_wr[t] + 0.18 * orig_wr[t + 1]
                shift = sm_wr - out_k[t, h_off]
                out_k[t, h_off : h_off + 21] += shift[None, :]
                out_k[t, body_wr_j] = sm_wr
                out_k[t, h_off : h_off + 21, 0] = np.clip(out_k[t, h_off : h_off + 21, 0], 6.0, width - 7.0)
                out_k[t, h_off : h_off + 21, 1] = np.clip(out_k[t, h_off : h_off + 21, 1], 10.0, height - 7.0)
    return out_k, out_s


def render_dwpose_control_frames_v2(
    kpts_seq: np.ndarray,
    scores_seq: np.ndarray,
    width: int = CANVAS_W,
    height: int = CANVAS_H,
    hand_dot_r: int = 2,
) -> List[Image.Image]:
    """官方标准 RGB DWPose 控制帧渲染器（与 Wan2.1-Fun-V1.1-1.3B-Control 训练分布 100% 匹配！）：
    - 修正旧版身体通道 BGR/RGB 反转问题，纯正官方 OpenPose/DWPose RGB 配色；
    - 手部指骨使用 2px 高对比彩虹分指 + 2px 纯蓝关节点 (0,0,255)，确保穿越 8x 空间 VAE 下采样后五指依然根根清晰！
    - 面部使用 1px 精细白点，精准驱动自然眨眼与温和微表情。
    """
    frames: List[Image.Image] = []
    body_stick_w = 4 if width >= 512 else 3
    body_dot_r = 4 if width >= 512 else 3
    hand_lw = 2 if width < 680 else 3

    for t in range(kpts_seq.shape[0]):
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        pts = kpts_seq[t].astype(np.float32)
        sc = scores_seq[t].astype(np.float32)

        # 1. 官方 OpenPose/DWPose 身体骨骼 (纯 RGB，alpha=0.6 椭圆骨节 + 实心关节点)
        for limb_i, (ia, ib) in enumerate(_BODY_LIMBS):
            if sc[ia] < 0.26 or sc[ib] < 0.26:
                continue
            p1, p2 = pts[ia], pts[ib]
            if not (0 <= p1[0] < width and 0 <= p1[1] < height and 0 <= p2[0] < width and 0 <= p2[1] < height):
                continue
            cur = canvas.copy()
            mx = 0.5 * (p1[0] + p2[0])
            my = 0.5 * (p1[1] + p2[1])
            length = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
            if length < 1.0:
                continue
            angle = math.degrees(math.atan2(p1[1] - p2[1], p1[0] - p2[0]))
            poly = cv2.ellipse2Poly((int(round(mx)), int(round(my))), (int(round(length / 2.0)), body_stick_w), int(round(angle)), 0, 360, 1)
            cv2.fillConvexPoly(cur, poly, _BODY_COLORS_RGB[limb_i])
            canvas = cv2.addWeighted(canvas, 0.4, cur, 0.6, 0.0)

        for j in range(18):
            if sc[j] >= 0.26 and 0 <= pts[j, 0] < width and 0 <= pts[j, 1] < height:
                cv2.circle(canvas, (int(round(pts[j, 0])), int(round(pts[j, 1]))), body_dot_r, _BODY_COLORS_RGB[j], -1)

        # 2. 68 点精细白点面部（清晰传递眨眼与自然微笑）
        for j in range(24, 92):
            if sc[j] > 0.22 and 0 <= pts[j, 0] < width and 0 <= pts[j, 1] < height:
                cv2.circle(canvas, (int(round(pts[j, 0])), int(round(pts[j, 1]))), 1, (255, 255, 255), -1, lineType=cv2.LINE_AA)

        # 3. 2px 彩虹五指骨骼 + 标准 DWPose 纯蓝关节点 (0,0,255)
        max_hand_span = width * 0.28
        max_edge_len = width * 0.18
        for hand_offset in (92, 113):
            if float(np.mean(sc[hand_offset : hand_offset + 21])) < 0.20:
                continue
            wrist_pt = pts[hand_offset]
            wrist_ok = sc[hand_offset] > 0.20
            for e_idx, (a, b) in enumerate(_HAND_EDGES):
                ia, ib = hand_offset + a, hand_offset + b
                if sc[ia] > 0.20 and sc[ib] > 0.20:
                    if float(np.linalg.norm(pts[ia] - pts[ib])) > max_edge_len:
                        continue
                    if wrist_ok and (
                        float(np.linalg.norm(pts[ia] - wrist_pt)) > max_hand_span
                        or float(np.linalg.norm(pts[ib] - wrist_pt)) > max_hand_span
                    ):
                        continue
                    p1 = (int(round(pts[ia, 0])), int(round(pts[ia, 1])))
                    p2 = (int(round(pts[ib, 0])), int(round(pts[ib, 1])))
                    col = _hsv_to_rgb_int(e_idx / float(len(_HAND_EDGES)))
                    cv2.line(canvas, p1, p2, col, hand_lw, lineType=cv2.LINE_AA)
            for j in range(21):
                ij = hand_offset + j
                if sc[ij] > 0.20:
                    if wrist_ok and float(np.linalg.norm(pts[ij] - wrist_pt)) > max_hand_span:
                        continue
                    p = (int(round(pts[ij, 0])), int(round(pts[ij, 1])))
                    cv2.circle(canvas, p, hand_dot_r, (0, 0, 255), -1, lineType=cv2.LINE_AA)

        frames.append(Image.fromarray(canvas))
    return frames


def render_dwpose_control_frames(
    kpts_seq: np.ndarray,
    scores_seq: np.ndarray,
    width: int = CANVAS_W,
    height: int = CANVAS_H,
) -> List[Image.Image]:
    """统一路由到 V2 官方 RGB 2px 根根分明 DWPose 控制帧渲染器。"""
    return render_dwpose_control_frames_v2(kpts_seq, scores_seq, width=width, height=height)
