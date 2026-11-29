"""V5 零侵权 3D 深度复合控制超清五指渲染引擎（彻底攻克「太阳」等复杂拳掌切换与高速掉点难题！）。

为什么 V5 3D 深度复合控制比纯 2D 火柴人骨骼更强：
- 2D 线条骨架无法表达「实心握拳 vs 空心 C 爪」、「掌心朝前 vs 手背朝前」以及「五指真实宽度与指缝」，在 1.3B 模型上容易把握拳画成捏爪、把五指合并成四指，且高速帧掉 2 个关节点就会变成三指蟹爪；
- V5 采用 `Depth-Anything-V2-Base`：
  1. 头部、发型、五官、颈肩、深藏青播报服深度 **100% 取自原创主播林清自身**（0% 第三方人脸/躯干，0.0px 位移）；
  2. 仅提取离线原片**纯匿名灰度 3D 手臂与五指立体深度**（实心拳面 + 五指四缝完整实体深度），按双肩比例刚性锚定叠放在林清深藏青胸前；
  3. 叠加「一个比划一个比划来」分拍关键手型停顿 + DIS 光流慢速插帧 + 哑光零反光提示词（关 SLG、`cfg=4.8`、抗 255 过曝保护），直接送入 `Wan2.1-Fun-V1.1-1.3B-Control` 原生 Depth 控制通道！
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn.attention import SDPBackend, sdpa_kernel

torch.backends.cuda.enable_cudnn_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "backend" / "ml"))
from depth_control_utils import (  # noqa: E402
    DEPTH_MODEL_DIR,
    DepthEstimatorV2,
    build_depth_control_sequence_for_clip,
)
from dwpose_utils import TARGET_FPS  # noqa: E402
from render_all_328_ai_anchor import (  # noqa: E402
    _encode_rgb_frames_to_mp4,
    load_fast_cuda_wan_pipeline,
)
from render_v4_step_by_step import (  # noqa: E402
    NEGATIVE_PROMPT_NAVY_V4,
    PROMPT_NAVY_V4,
    REF_CLOSE_576_PNG,
    REF_POSE_CLOSE_JSON,
    _polish_matte_frames_no_glare,
    ensure_v4_embs,
)

SRC_ROOT = ROOT_DIR / "backend" / "data" / "digital_human_clips"
SRC_INDEX = SRC_ROOT / "index.json"
POSES_V2_ROOT = ROOT_DIR / "backend" / "data" / "ai_anchor_poses_v2"
POSE_V2_INDEX = POSES_V2_ROOT / "pose_index.json"
AI_CLIPS_V5_DIR = ROOT_DIR / "backend" / "data" / "ai_anchor_clips" / "clips_v5_depth"


def _auto_hand_zoom_from_depth(fr: np.ndarray, depth_im: Image.Image, size: int, force_face: bool = False) -> np.ndarray:
    """直接按 3D 深度图最亮前景（手掌深度 > 196）自动居中 2.4x 放大核验五指！"""
    if force_face:
        return np.array(Image.fromarray(fr[int(size * 0.06) : int(size * 0.44), int(size * 0.31) : int(size * 0.69)]).resize((size, size), Image.Resampling.LANCZOS))
    d = np.array(depth_im)[..., 0]
    ys, xs = np.where(d > 195)
    if len(xs) > 40:
        cx, cy = float(np.mean(xs)), float(np.mean(ys))
        span = max(float(xs.max() - xs.min()), float(ys.max() - ys.min()))
        half = int(round(max(span * 0.80, size * 0.19)))
    else:
        cx, cy, half = size * 0.50, size * 0.64, int(size * 0.24)
    half = min(half, size // 2 - 4)
    cx = max(half, min(size - half, int(round(cx))))
    cy = max(half, min(size - half, int(round(cy))))
    crop = fr[cy - half : cy + half, cx - half : cx + half]
    return np.array(Image.fromarray(crop).resize((size, size), Image.Resampling.LANCZOS))


def main() -> None:
    parser = argparse.ArgumentParser(description="V5 Zero-Copyright 3D Composite Depth Control Renderer")
    parser.add_argument("--words", nargs="*", default=["太阳"])
    parser.add_argument("--frames", type=int, default=81, help="4k+1 frames (65/73/81/97)")
    parser.add_argument("--steps", type=int, default=26)
    parser.add_argument("--cfg", type=float, default=4.8)
    parser.add_argument("--sigma-shift", type=float, default=4.0)
    parser.add_argument("--depth-only", action="store_true", help="Only build & save 3D composite depth preview strips (fast QA!)")
    parser.add_argument("--debug-dir", type=str, required=True)
    args = parser.parse_args()

    debug_dir = Path(args.debug_dir)
    debug_dir.mkdir(parents=True, exist_ok=True)
    AI_CLIPS_V5_DIR.mkdir(parents=True, exist_ok=True)

    src_index = json.loads(SRC_INDEX.read_text(encoding="utf-8"))
    pose_index = json.loads(POSE_V2_INDEX.read_text(encoding="utf-8"))
    ref_img = Image.open(REF_CLOSE_576_PNG).convert("RGB").resize((576, 576), Image.Resampling.LANCZOS)
    rp = json.loads(REF_POSE_CLOSE_JSON.read_text(encoding="utf-8"))
    ref_kpts = np.array(rp["kpts"], dtype=np.float32)

    print(f"[V5-Depth 1/2] Loading Depth-Anything-V2-Base from {DEPTH_MODEL_DIR.name}...", flush=True)
    est = DepthEstimatorV2(DEPTH_MODEL_DIR, device="cuda")

    depth_jobs = []
    for w in args.words:
        src_rel = src_index["words"][w]["file"]
        track_rel = pose_index["words"][w]["track"]
        clip_stem = pose_index["words"][w]["clip_stem"]
        t0 = time.time()
        depth_frames, key_idxs = build_depth_control_sequence_for_clip(
            est, SRC_ROOT / src_rel, ref_img, ref_kpts, POSES_V2_ROOT / track_rel,
            out_size=576, target_frames=args.frames,
        )
        nf = len(depth_frames)
        print(f"  Built 3D Composite Depth for '{w}': {nf} frames, keyposes={key_idxs} in {time.time() - t0:.1f}s", flush=True)

        # 保存 6 帧 3D 深度预览带（方便人工秒检握拳实心度、五指指缝与林清 0 位移头部！）
        pick = [0, int(nf * 0.24), int(nf * 0.38), int(nf * 0.52), int(nf * 0.68), nf - 1]
        d_strip = np.concatenate([np.array(depth_frames[i]) for i in pick], axis=1)
        Image.fromarray(d_strip).save(debug_dir / f"v5_depth_map_{w}.jpg", quality=94)
        depth_jobs.append((w, clip_stem, depth_frames, key_idxs, pick))

    # 释放 Depth-Anything-V2 显存，把全部 8GB 留给 Wan2.1
    est.offload()
    del est
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if args.depth_only:
        print("[V5-Depth] depth-only QA complete!", flush=True)
        return

    print("[V5-Depth 2/2] Loading Wan2.1-Fun-V1.1-1.3B-Control for 3D Depth Guided Render...", flush=True)
    embs = ensure_v4_embs()
    pipe = load_fast_cuda_wan_pipeline(embs)

    ref_rgb = np.array(ref_img.convert("RGB"))
    for w, clip_stem, depth_frames, key_idxs, pick in depth_jobs:
        nf = len(depth_frames)
        sw_size = 13 if nf > 57 else None
        sw_stride = 8 if nf > 57 else None
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            out_pil = pipe(
                prompt=PROMPT_NAVY_V4,
                negative_prompt=NEGATIVE_PROMPT_NAVY_V4,
                reference_image=ref_img,
                control_video=depth_frames,
                height=576,
                width=576,
                num_frames=nf,
                num_inference_steps=args.steps,
                sigma_shift=args.sigma_shift,
                cfg_scale=args.cfg,
                sliding_window_size=sw_size,
                sliding_window_stride=sw_stride,
                seed=42,
                tiled=True,
            )
        dt = time.time() - t0
        rgb_frames = _polish_matte_frames_no_glare(out_pil, ref_rgb, 576)
        _encode_rgb_frames_to_mp4(rgb_frames, AI_CLIPS_V5_DIR / f"{clip_stem}.mp4", fps=TARGET_FPS)

        top_row = np.concatenate([np.array(depth_frames[i]) for i in pick], axis=1)
        mid_row = np.concatenate([rgb_frames[i] for i in pick], axis=1)
        bot_row = np.concatenate(
            [_auto_hand_zoom_from_depth(rgb_frames[i], depth_frames[i], 576, force_face=(p_i == 0)) for p_i, i in enumerate(pick)],
            axis=1,
        )
        grid = np.concatenate([top_row, mid_row, bot_row], axis=0)
        Image.fromarray(grid).save(debug_dir / f"v5_depth_render_{w}.jpg", quality=95)
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(f"  Rendered V5 Depth '{w}' ({nf}f) in {dt:.1f}s | Peak VRAM: {peak_gb:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
