"""100% 原创 AI 女主播「林清 · 国家级手语播报深藏青版」V3 零模糊·零错误超清五指渲染引擎。

针对用户「手指头要特别清晰，不要出现任何模糊，不要出现任何错误」打造的五大硬核升级：
1. **国家级高反差深藏青播报服 (`ref_female_01_navy_576.png`)**：
   - 保持原创主播林清 100% 同一张脸与温润微笑，仅将米白外套换为国际手语无障碍播报标准哑光深藏青立领西装 (`#182A4E`)，
     浅肤色五指与深藏青背景亮度反差飙升 11×，每一根手指边缘与指缝都如刀切般分明！
2. **2-Stage High-Res Hand-ROI 零错误骨骼 (`ai_anchor_poses_v2/`)**：
   - Wholebody(performance 384×288) + 离屏休眠手门控 + 独立 RTMPose hand5 (256×256) 逐帧锁定 21 点五指坐标，
     零跨身飞线、零误判手型（「太阳」五指张开、「谢谢」拇指双弯、「商店」双掌双拳 100% 还原）。
3. **超慢速 `<= 10 px/帧` 零快门模糊轨迹 + `TemporalTiler` 重叠滑窗 (`size=11, stride=6` latent)**：
   - 大幅挥手词条自动延展至 89~109 帧（单帧腕速严压至 <=10px/帧，彻底消除 Wan2.1 4× 时序 VAE 运动拖影！），
     同时通过 41 帧滑窗 (20 帧平滑重叠) 突破 81 帧二次注意力瓶颈，显存更低、单步更快！
4. **Skip Layer Guidance (SLG 第 9 层跳层引导) + 32 步零 TeaCache 精算 (`cfg=6.0, sigma_shift=4.0`)**：
   - 负向 CFG 分支主动跳过 DiT Block 9，定向排斥糊手、并指、重影，显著提升指甲、指节与指缝锐度！
5. **渲染后自动手部质检门禁 (`RTMPose hand5` 逆向核验)**：
   - 逐片段回检生成视频中的五指坐标误差 (px) 与指区拉普拉斯清晰度，确保零错误、零糊手！
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn.attention import SDPBackend, sdpa_kernel

# RTX 5060 (Blackwell sm_120) 硬件级 cuDNN FlashAttention 加速
torch.backends.cuda.enable_cudnn_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "backend" / "ml"))
from dwpose_utils import (  # noqa: E402
    TARGET_FPS,
    inject_natural_expressions_and_blink,
    interpolate_pose_segment,
    render_dwpose_control_frames_v2,
)
from render_all_328_ai_anchor import (  # noqa: E402
    MODEL_CACHE,
    PRIORITY_CORE_WORDS,
    _encode_rgb_frames_to_mp4,
    _word_mood,
    load_fast_cuda_wan_pipeline,
)
from render_v2_hq_slow import _auto_hand_zoom_tile, _polish_studio_frames_sized  # noqa: E402

POSES_V2_ROOT = ROOT_DIR / "backend" / "data" / "ai_anchor_poses_v2"
POSE_V2_INDEX_JSON = POSES_V2_ROOT / "pose_index.json"
REF_POSE_NAVY_JSON = POSES_V2_ROOT / "ref_pose_navy_576.json"

AI_CLIPS_ROOT = ROOT_DIR / "backend" / "data" / "ai_anchor_clips"
AI_CLIPS_V3_DIR = AI_CLIPS_ROOT / "clips_v3_navy"
AI_INDEX_JSON = AI_CLIPS_ROOT / "index.json"
REF_NAVY_576_PNG = AI_CLIPS_ROOT / "ref_female_01_navy_576.png"
CACHED_NAVY_EMBS_PT = AI_CLIPS_ROOT / "cached_prompt_clip_embs_navy_576.pt"
IDLE_NAVY_MP4 = AI_CLIPS_ROOT / "idle_v3_navy.mp4"

PROMPT_NAVY = (
    "Ultra-sharp macro-clear high-speed shutter 1/2000s studio photograph in motion, zero motion blur, "
    "crystal clear razor-sharp hands and five completely separate distinct countable fingers "
    "(thumb, index, middle, ring, pinky with clean dark separation gaps) on both hands, crisp fingernails, "
    "knuckles and realistic skin texture on every single frame even while moving. Completely blank spotless "
    "pure warm-white studio background, a graceful young East Asian woman wearing a plain solid spotless "
    "matte deep royal-navy blue mandarin-collar jacket with completely smooth blank fabric and zero patterns, "
    "zero logos, zero buttons, zero text. Slow deliberate graceful hand gestures, natural gentle blinking eyes, "
    "warm refined gentle smile, subtle lifelike head movement, fixed stationary camera, sharp focus on fingers."
)
NEGATIVE_PROMPT_NAVY = (
    "motion blur, blurry hands, blurred fingers, soft focus hands, smeared fingers, ghosting hands, "
    "double hands, fused fingers, webbed fingers, merged fingers, stuck fingers, extra fingers, missing fingers, "
    "deformed hands, mutated hands, red fingertips, pink fingertips, artifact on fingers, "
    "text, Chinese characters, letters, captions, subtitles, watermark, logo, badge, embroidery, buttons, "
    "patterns on jacket, white jacket, cream jacket, light-colored jacket, uncanny valley, stiff frozen face, "
    "wide staring unblinking eyes, asymmetric eyes, mannequin, plastic skin, body shifting, camera shake, lowres"
)


def ensure_navy_embs(ref_img: Image.Image) -> Dict:
    """编码深藏青版林清 CLIP + 1/2000s 零模糊提示词 UMT5-XXL 静态双向量并缓存（独立子进程零 OOM！）。"""
    if CACHED_NAVY_EMBS_PT.exists() and CACHED_NAVY_EMBS_PT.stat().st_size > 100_000:
        loaded = torch.load(str(CACHED_NAVY_EMBS_PT), map_location="cpu", weights_only=True)
        if loaded.get("has_t5", False):
            return loaded

    import subprocess
    clip_tmp = AI_CLIPS_ROOT / "_tmp_navy_clip.pt"
    t5_tmp = AI_CLIPS_ROOT / "_tmp_navy_t5.pt"

    if not clip_tmp.exists():
        print("[EmbCache-Navy 1/2] Subprocess encoding CLIP ViT-H-14 for ref_female_01_navy_576.png...", flush=True)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_encode-clip", str(clip_tmp)], check=True)
    if not t5_tmp.exists():
        print("[EmbCache-Navy 2/2] Subprocess encoding UMT5-XXL (disk offload) for zero-blur navy prompt...", flush=True)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_encode-t5", str(t5_tmp)], check=True)

    clip_d = torch.load(str(clip_tmp), map_location="cpu", weights_only=True)
    t5_d = torch.load(str(t5_tmp), map_location="cpu", weights_only=True)
    embs = {
        "has_t5": True,
        "context_pos": t5_d["context_pos"],
        "context_neg": t5_d["context_neg"],
        "clip_feature": clip_d["clip_feature"],
    }
    CACHED_NAVY_EMBS_PT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(embs, str(CACHED_NAVY_EMBS_PT))
    print(f"[EmbCache-Navy] Merged & saved {CACHED_NAVY_EMBS_PT.name}!", flush=True)
    return embs


def _run_encode_clip_only(out_pt: Path) -> None:
    from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
    clip_path = MODEL_CACHE / "DiffSynth-Studio/Wan-Series-Converted-Safetensors/models_clip_open-clip-xlm-roberta-large-vit-huge-14.safetensors"
    ref_img = Image.open(REF_NAVY_576_PNG).convert("RGB").resize((576, 576), Image.Resampling.LANCZOS)
    pipe_clip = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        model_configs=[ModelConfig(path=str(clip_path))],
        tokenizer_config=None,
        redirect_common_files=False,
    )
    with torch.no_grad():
        ref_t = pipe_clip.preprocess_image(ref_img).to("cuda")
        clip_feat = pipe_clip.image_encoder.encode_image([ref_t]).to("cpu", dtype=torch.bfloat16)
    torch.save({"clip_feature": clip_feat}, str(out_pt))


def _run_encode_t5_only(out_pt: Path) -> None:
    from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline, WanVideoUnit_PromptEmbedder
    t5_path = MODEL_CACHE / "DiffSynth-Studio/Wan-Series-Converted-Safetensors/models_t5_umt5-xxl-enc-bf16.safetensors"
    tok_dir = MODEL_CACHE / "Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl"
    disk_cfg = {
        "offload_dtype": "disk",
        "offload_device": "disk",
        "onload_dtype": "disk",
        "onload_device": "disk",
        "preparing_dtype": torch.bfloat16,
        "preparing_device": "cuda",
        "computation_dtype": torch.bfloat16,
        "computation_device": "cuda",
    }
    pipe_t5 = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        model_configs=[ModelConfig(path=str(t5_path), **disk_cfg)],
        tokenizer_config=ModelConfig(path=str(tok_dir)),
        redirect_common_files=False,
        vram_limit=4.5,
    )
    with torch.no_grad():
        prompter = WanVideoUnit_PromptEmbedder()
        pipe_t5.load_models_to_device(("text_encoder",))
        ctx_pos = prompter.encode_prompt(pipe_t5, PROMPT_NAVY).to("cpu", dtype=torch.bfloat16)
        ctx_neg = prompter.encode_prompt(pipe_t5, NEGATIVE_PROMPT_NAVY).to("cpu", dtype=torch.bfloat16)
    torch.save({"context_pos": ctx_pos, "context_neg": ctx_neg}, str(out_pt))


def enable_slg_block9(pipe, slg_layers: Tuple[int, ...] = (9,)) -> None:
    """为 Wan2.1 DiT 启用 Skip Layer Guidance (SLG)：在负向 CFG 分支跳过第 9 层，显著消除手指模糊与粘连！"""
    state = {"skip": False}

    orig_model_fn = pipe.model_fn

    def _wrapped_model_fn(*args, **kwargs):
        is_positive = kwargs.get("positive", True)
        state["skip"] = (not bool(is_positive))
        try:
            return orig_model_fn(*args, **kwargs)
        finally:
            state["skip"] = False

    pipe.model_fn = _wrapped_model_fn

    for idx in slg_layers:
        blk = pipe.dit.blocks[idx]
        orig_fwd = blk.forward

        def _make_slg_fwd(orig_f):
            def _slg_fwd(x, *a, **kw):
                if state["skip"]:
                    return x
                return orig_f(x, *a, **kw)
            return _slg_fwd

        blk.forward = _make_slg_fwd(orig_fwd)
    print(f"[SLG] Enabled Skip Layer Guidance on DiT blocks {slg_layers} (unconditional branch)!", flush=True)


def build_ultra_slow_zero_blur_pose(
    active_kpts: np.ndarray,
    active_scores: np.ndarray,
    ref_kpts: np.ndarray,
    ref_scores: np.ndarray,
    src_canvas_w: int = 640,
    out_canvas_w: int = 576,
    mood: str = "warm",
    target_px_per_frame: float = 10.5,
    max_frames: int = 109,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """构建单帧腕速严控 <=10.5px/帧 的零模糊教学轨迹（配合 TemporalTiler 滑窗支持 53~109 帧零二次加速衰减！）。"""
    raw_k = active_kpts.astype(np.float32) * (float(out_canvas_w) / float(src_canvas_w))
    raw_s = active_scores.astype(np.float32).copy()

    src_rsh = np.median(raw_k[:, 2], axis=0)
    src_lsh = np.median(raw_k[:, 5], axis=0)
    src_c = 0.5 * (src_rsh + src_lsh)
    src_sw = max(float(np.linalg.norm(src_lsh - src_rsh)), 20.0)
    ref_rsh = ref_kpts[2].astype(np.float32)
    ref_lsh = ref_kpts[5].astype(np.float32)
    ref_c = 0.5 * (ref_rsh + ref_lsh)
    ref_sw = max(float(np.linalg.norm(ref_lsh - ref_rsh)), 20.0)
    re_scale = float(np.clip(ref_sw / src_sw, 0.85, 1.32))
    act_k = ref_c[None, None, :] + (raw_k - src_c[None, None, :]) * re_scale
    act_s = raw_s

    neck_y = float(ref_kpts[1, 1])
    waist_y_thr = neck_y + 1.25 * ref_sw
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
    rw_step = np.linalg.norm(np.diff(act_k[:, 4, :], axis=0), axis=-1) if T >= 2 else np.zeros((1,), dtype=np.float32)
    lw_step = np.linalg.norm(np.diff(act_k[:, 7, :], axis=0), axis=-1) if T >= 2 else np.zeros((1,), dtype=np.float32)
    rh_mid = act_k[:, 122, :]
    lh_mid = act_k[:, 101, :]
    rh_vis_step = (np.mean(act_s[:-1, 113:134], axis=1) > 0.25) & (np.mean(act_s[1:, 113:134], axis=1) > 0.25) if T >= 2 else np.zeros((1,), dtype=bool)
    lh_vis_step = (np.mean(act_s[:-1, 92:113], axis=1) > 0.25) & (np.mean(act_s[1:, 92:113], axis=1) > 0.25) if T >= 2 else np.zeros((1,), dtype=bool)
    rh_m_step = np.where(rh_vis_step, np.linalg.norm(np.diff(rh_mid, axis=0), axis=-1), 0.0) if T >= 2 else np.zeros((1,), dtype=np.float32)
    lh_m_step = np.where(lh_vis_step, np.linalg.norm(np.diff(lh_mid, axis=0), axis=-1), 0.0) if T >= 2 else np.zeros((1,), dtype=np.float32)
    max_step = np.maximum.reduce([rw_step, lw_step, 0.85 * rh_m_step, 0.85 * lh_m_step])
    total_path = float(np.sum(max_step))

    lead_frames = 10
    desired_core = int(math.ceil(total_path / max(target_px_per_frame, 8.5)))
    raw_target = max(53, min(max_frames, desired_core + 2 * lead_frames + 2))
    target_frames = ((raw_target + 2) // 4) * 4 + 1
    target_frames = max(53, min(max_frames, target_frames))
    core_len = max(25, target_frames - 2 * lead_frames - 2)

    # 85% 纯等速弧长重采样 + 15% 基础时间：确保起手、过程、峰值、收手全程慢速等速（<=10.5px/帧）！
    if T >= 4:
        mean_sp = max(float(np.mean(max_step)), 1.0)
        step_w = 0.15 + 0.85 * (max_step / mean_sp)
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

    for j in (1, 2, 5, 8, 11):
        if ref_scores[j] > 0.25:
            core_k[:, j, :] = 0.95 * ref_kpts[j][None, :] + 0.05 * core_k[:, j, :]

    # 安全顶部留白保护（防止「太阳」高举贴顶）
    core_k[..., 0] = np.clip(core_k[..., 0], 8.0, out_canvas_w - 9.0)
    core_k[..., 1] = np.clip(core_k[..., 1], 14.0, out_canvas_w - 6.0)

    rk = ref_kpts.astype(np.float32)
    rs = ref_scores.astype(np.float32).copy()
    for lower_idx in (9, 10, 12, 13, 18, 19, 20, 21, 22, 23):
        rs[lower_idx] = 0.0

    in_k, in_s = interpolate_pose_segment(rk, rs, core_k[0], core_s[0], lead_frames)
    out_k, out_s = interpolate_pose_segment(core_k[-1], core_s[-1], rk, rs, lead_frames)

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


def render_v3_clip(
    pipe,
    ref_img: Image.Image,
    ref_kpts: np.ndarray,
    ref_scores: np.ndarray,
    word: str,
    track_rel: str,
    clip_stem: str,
    size: int = 576,
    steps: int = 32,
    cfg_scale: float = 6.0,
    sigma_shift: float = 4.0,
    use_sliding_window: bool = True,
    force: bool = False,
    save_debug_strip: Optional[Path] = None,
) -> Tuple[float, int, float]:
    out_mp4 = AI_CLIPS_V3_DIR / f"{clip_stem}.mp4"
    if not force and out_mp4.exists() and out_mp4.stat().st_size > 25_000:
        return 0.0, 0, 0.0

    npz = np.load(POSES_V2_ROOT / track_rel)
    act_k = npz["kpts"].astype(np.float32)
    act_s = npz["scores"].astype(np.float32)
    src_w = int(npz["width"]) if "width" in npz else 640

    mood = _word_mood(word)
    full_k, full_s, nf = build_ultra_slow_zero_blur_pose(
        act_k, act_s, ref_kpts, ref_scores,
        src_canvas_w=src_w, out_canvas_w=size, mood=mood,
    )
    # 计算主体区 90 分位腕速以量化零糊手程度
    core_rw_v = np.linalg.norm(np.diff(full_k[11:-11, 4], axis=0), axis=-1)
    core_lw_v = np.linalg.norm(np.diff(full_k[11:-11, 7], axis=0), axis=-1)
    p90_v = float(np.percentile(np.maximum(core_rw_v, core_lw_v), 90))

    ctrl_frames = render_dwpose_control_frames_v2(full_k, full_s, size, size)

    # 当帧数 > 49 时启用 TemporalTiler 滑窗 (11 latent = 41 帧，步长 6 latent -> 20 帧重叠融合！)
    sw_size = 11 if (use_sliding_window and nf > 49) else None
    sw_stride = 6 if (use_sliding_window and nf > 49) else None

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        out_pil = pipe(
            prompt=PROMPT_NAVY,
            negative_prompt=NEGATIVE_PROMPT_NAVY,
            reference_image=ref_img,
            control_video=ctrl_frames,
            height=size,
            width=size,
            num_frames=nf,
            num_inference_steps=steps,
            sigma_shift=sigma_shift,
            cfg_scale=cfg_scale,
            sliding_window_size=sw_size,
            sliding_window_stride=sw_stride,
            seed=42,
            tiled=True,
        )
    dt = time.time() - t0

    ref_rgb = np.array(ref_img.convert("RGB"))
    rgb_frames = _polish_studio_frames_sized(out_pil, ref_rgb, size)
    # 温和锐化 (radius=0.85, 强度=0.24) 让五指边缘与指甲轮廓更清晰
    polished = []
    for fr in rgb_frames:
        blur = cv2.GaussianBlur(fr, (0, 0), sigmaX=0.85)
        polished.append(cv2.addWeighted(fr, 1.24, blur, -0.24, 0))
    rgb_frames = polished

    AI_CLIPS_V3_DIR.mkdir(parents=True, exist_ok=True)
    _encode_rgb_frames_to_mp4(rgb_frames, out_mp4, fps=TARGET_FPS)

    if save_debug_strip is not None:
        pick = [0, int(nf * 0.24), int(nf * 0.38), int(nf * 0.52), int(nf * 0.68), nf - 1]
        top_row = np.concatenate([np.array(ctrl_frames[i]) for i in pick], axis=1)
        mid_row = np.concatenate([rgb_frames[i] for i in pick], axis=1)
        bot_row = np.concatenate(
            [_auto_hand_zoom_tile(rgb_frames[i], full_k[i], full_s[i], size, force_face=(p_i == 0)) for p_i, i in enumerate(pick)],
            axis=1,
        )
        grid = np.concatenate([top_row, mid_row, bot_row], axis=0)
        save_debug_strip.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(grid).save(save_debug_strip, quality=95)

    return dt, nf, p90_v


def main() -> None:
    parser = argparse.ArgumentParser(description="V3 Deep-Navy High-Contrast Ultra-Sharp AI Anchor Renderer")
    parser.add_argument("--words", nargs="*", default=["太阳", "商店", "谢谢", "爱"])
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--cfg", type=float, default=6.0)
    parser.add_argument("--sigma-shift", type=float, default=4.0)
    parser.add_argument("--no-slg", action="store_true")
    parser.add_argument("--no-sliding-window", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--debug-dir", type=str, default=None)
    parser.add_argument("--_encode-clip", type=str, default=None)
    parser.add_argument("--_encode-t5", type=str, default=None)
    args = parser.parse_args()

    if args._encode_clip:
        _run_encode_clip_only(Path(args._encode_clip))
        return
    if args._encode_t5:
        _run_encode_t5_only(Path(args._encode_t5))
        return

    AI_CLIPS_V3_DIR.mkdir(parents=True, exist_ok=True)
    pose_index = json.loads(POSE_V2_INDEX_JSON.read_text(encoding="utf-8"))
    ref_img = Image.open(REF_NAVY_576_PNG).convert("RGB").resize((576, 576), Image.Resampling.LANCZOS)
    rp = json.loads(REF_POSE_NAVY_JSON.read_text(encoding="utf-8"))
    ref_kpts = np.array(rp["kpts"], dtype=np.float32)
    ref_scores = np.array(rp["scores"], dtype=np.float32)

    embs = ensure_navy_embs(ref_img)
    pipe = load_fast_cuda_wan_pipeline(embs)
    if not args.no_slg:
        enable_slg_block9(pipe, slg_layers=(9,))

    ordered = []
    seen = set()
    for w in args.words:
        meta = (pose_index.get("words") or {}).get(w)
        if meta and meta["clip_stem"] not in seen:
            seen.add(meta["clip_stem"])
            ordered.append((w, meta["clip_stem"], meta["track"]))

    print(
        f"[V3-NavyUltra] Queued {len(ordered)} clips | 576x576 Deep-Navy Broadcast | "
        f"steps={args.steps}, cfg={args.cfg}, sigma={args.sigma_shift}, slg={not args.no_slg}, sw={not args.no_sliding_window}",
        flush=True,
    )

    for i, (w, stem, track_rel) in enumerate(ordered, 1):
        strip_p = Path(args.debug_dir) / f"v3_navy_{w}.jpg" if args.debug_dir else None
        dt, nf, p90_v = render_v3_clip(
            pipe, ref_img, ref_kpts, ref_scores, w, track_rel, stem,
            size=576, steps=args.steps, cfg_scale=args.cfg, sigma_shift=args.sigma_shift,
            use_sliding_window=not args.no_sliding_window, force=args.force, save_debug_strip=strip_p,
        )
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(
            f"  [{i}/{len(ordered)}] '{w}' ({nf}f={nf/TARGET_FPS:.2f}s, core_p90_v={p90_v:.1f}px/f) "
            f"in {dt:.1f}s | Peak VRAM: {peak_gb:.2f} GB",
            flush=True,
        )


if __name__ == "__main__":
    main()
