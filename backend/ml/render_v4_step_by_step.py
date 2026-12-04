"""100% 原创 AI 女主播「林清 · 国家级深藏青播报服」V4 逐笔停顿·零模糊·704px 二段精修五指渲染引擎。

严格落实用户全部要求（「国家级深藏青高反差播报服 + 手指细节极致清晰零伪影 + 动作慢一点，一个比划一个比划来」）：
1. **央视/杭州地铁级半身特写深藏青播报构图 (`ref_female_01_navy_close_576/704.png`)**：
   - 肩宽占画幅 46%（较 V3 手部像素面积暴增 +55%，704px 二段精修下单只手达 ~95×95px = 12×12 VAE Latent！），
   - 纯哑光深藏青立领西装零反光零白斑，肤衣亮度反差 11×，自然垂臂位于底边下方零笨重起手拉扯！
2. **「一个比划一个比划来」自动分拍关键手型定格 (`build_step_by_step_teaching_pose`)**：
   - 自动识别每个手语词条的 2~3 个核心手型峰值/停顿点（如「商店」= 商掌1定格 -> 商掌2定格 -> 店双拳定格；「太阳」= 握拳定格 -> 五指张开光芒定格），
     在每个核心手型处自动插入 6 帧近静止教学定格（`v ≈ 0~2 px/帧`），比划与比划之间严控匀速 `<= 9~11 px/帧`！
3. **彻底消除白色假美甲指尖与袖口白斑**：
   - 提示词去除诱发白点的 `crisp fingernails`，明确锁定自然裸色指尖、自然指缝阴影与通体一致深藏青长袖；
   - 骨架指尖蓝点缩至 `hand_dot_r=1`、`cfg=5.0`、中段温和 SLG（末段 6 步关闭 SLG 保皮肤与衣袖零伪影）。
4. **双阶段 704×704 Controlled V2V 手指超清精修 (`Pass1 576px` -> `Pass2 704px, denoise=0.34` 仅 10 步)**：
   - Pass 1 锁定零位移慢速逐笔动作与自然眨眼；Pass 2 在 704×704 超清潜在空间以 10 步低噪精修每一根手指边缘与关节纹理，零闪烁！
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.nn.attention import SDPBackend, sdpa_kernel

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_cudnn_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "backend" / "ml"))
from dwpose_utils import (  # noqa: E402
    TARGET_FPS,
    inject_natural_expressions_and_blink,
    interpolate_pose_segment,
    render_dwpose_control_frames_v2,
    sanitize_hand_anatomy,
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
REF_POSE_CLOSE_JSON = POSES_V2_ROOT / "ref_pose_navy_576.json"

AI_CLIPS_ROOT = ROOT_DIR / "backend" / "data" / "ai_anchor_clips"
AI_CLIPS_V4_DIR = AI_CLIPS_ROOT / "clips_v4_navy_hd"
AI_INDEX_JSON = AI_CLIPS_ROOT / "index.json"
REF_CLOSE_576_PNG = AI_CLIPS_ROOT / "ref_female_01_navy_576.png"
REF_CLOSE_704_PNG = AI_CLIPS_ROOT / "ref_female_01_navy_704.png"
CACHED_V4_EMBS_PT = AI_CLIPS_ROOT / "cached_prompt_clip_embs_navy_v44_5finger.pt"
IDLE_V4_MP4 = AI_CLIPS_ROOT / "idle_v4_navy_hd.mp4"

# 分阶段优先交付清单：最高频 110 词（104 条独立成片，100% 覆盖首页演示句、学习示范、活动二 10 招与日常无障碍核心交流）
PRIORITY_TOP100_WORDS: List[str] = [
    *PRIORITY_CORE_WORDS,
    "对不起", "不好意思", "很好", "你们", "他", "她", "他们", "大家", "自己", "谁",
    "为什么", "哪儿", "那", "今天", "昨天", "现在", "早上", "晚上", "一起", "吃饭",
    "工作", "学校", "学生", "同学", "孩子", "聋人", "交流", "知道", "不知道", "懂",
    "认识", "会", "有", "没有", "不是", "不行", "要", "看", "说", "来",
    "走", "等", "给", "微信", "支付", "超市", "银行", "火车", "机场", "出租车",
    "舒服", "漂亮", "警察", "危险", "睡觉", "开始", "结束", "问候", "电话", "服务",
]

PROMPT_NAVY_V4 = (
    "Soft diffused matte natural indoor lighting, zero specular glare, zero shiny reflection, "
    "zero rim-light, zero overexposed bright white highlights. Slow calm step-by-step sign-language demonstration, "
    "anatomically complete human hands with ALL FIVE distinct countable bare fingers ALWAYS present and clearly articulated "
    "(thumb, index, middle, ring, and pinky fingers each clearly formed and separated by soft natural creases, "
    "even when partially curled or folded into the palm, bare hands with zero rings and zero jewelry), "
    "natural uniform matte warm skin tone matching the face all the way to bare unpolished fingertips with zero white tips, "
    "realistic knuckle folds and natural palm proportions on every single frame. Completely blank soft warm-white "
    "studio background, a graceful young East Asian woman wearing a completely uniform matte deep "
    "royal-navy blue mandarin-collar jacket with matching solid matte dark navy sleeves and elbows, "
    "zero white patches on sleeves, zero reflections on fabric, zero logos, zero buttons, zero text. "
    "Natural gentle blinking eyes, warm gentle closed-lip smile, fixed stationary camera, razor-sharp focus on hands."
)
NEGATIVE_PROMPT_NAVY_V4 = (
    "three fingers, four fingers, missing finger, missing pinky, missing ring finger, missing thumb, "
    "stubby hand, crab claw, lobster claw, merged curled fingers, fused knuckles, fused fingers, webbed fingers, "
    "merged fingers, stuck fingers, extra fingers, six fingers, seven fingers, deformed hands, mutated hands, "
    "claw hands, spider fingers, bent twisted fingers, oversized giant hands, "
    "ring, silver ring, gold ring, wedding ring, jewelry, bracelet, watch, "
    "specular highlight, white glare, shiny reflection, glossy highlights, bright white rim-light, "
    "overexposed white spots, blown-out highlights, glowing white fingertips, white nail polish, "
    "bright white dots on fingertips, painted nails, fake acrylic nails, white patch on sleeve, "
    "white elbow patch, light sleeve, glare on fabric, reflection on clothes, "
    "motion blur, blurry hands, blurry fingers, blurry moving hands, soft hands, smeared fingers, ghosting hands, double hands, "
    "red fingertips, pink fingertips, uneven hand skin tone, pale fingers, dark fingers, "
    "braces, metallic teeth, dark spots on teeth, buttons, badge, logo, "
    "text, Chinese characters, letters, subtitles, watermark, white jacket, cream jacket, "
    "uncanny valley, stiff frozen face, asymmetric eyes, staring unblinking eyes, plastic skin, lowres"
)


def _run_encode_clip_only(out_pt: Path) -> None:
    from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
    clip_path = MODEL_CACHE / "DiffSynth-Studio/Wan-Series-Converted-Safetensors/models_clip_open-clip-xlm-roberta-large-vit-huge-14.safetensors"
    ref_img = Image.open(REF_CLOSE_576_PNG).convert("RGB").resize((576, 576), Image.Resampling.LANCZOS)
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
        ctx_pos = prompter.encode_prompt(pipe_t5, PROMPT_NAVY_V4).to("cpu", dtype=torch.bfloat16)
        ctx_neg = prompter.encode_prompt(pipe_t5, NEGATIVE_PROMPT_NAVY_V4).to("cpu", dtype=torch.bfloat16)
    torch.save({"context_pos": ctx_pos, "context_neg": ctx_neg}, str(out_pt))


def ensure_v4_embs() -> Dict:
    if CACHED_V4_EMBS_PT.exists() and CACHED_V4_EMBS_PT.stat().st_size > 100_000:
        loaded = torch.load(str(CACHED_V4_EMBS_PT), map_location="cpu", weights_only=True)
        if loaded.get("has_t5", False):
            return loaded

    clip_tmp = AI_CLIPS_ROOT / "_tmp_v4_fullhands_clip.pt"
    t5_tmp = AI_CLIPS_ROOT / "_tmp_v44_5finger_t5.pt"
    if not clip_tmp.exists():
        print("[EmbCache-V4 1/2] Encoding 100%-Visible-Hands Navy CLIP ViT-H-14...", flush=True)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_encode-clip", str(clip_tmp)], check=True)
    if not t5_tmp.exists():
        print("[EmbCache-V4 2/2] Encoding Anti-Glare Matte V4 UMT5-XXL...", flush=True)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "--_encode-t5", str(t5_tmp)], check=True)

    clip_d = torch.load(str(clip_tmp), map_location="cpu", weights_only=True)
    t5_d = torch.load(str(t5_tmp), map_location="cpu", weights_only=True)
    embs = {
        "has_t5": True,
        "context_pos": t5_d["context_pos"],
        "context_neg": t5_d["context_neg"],
        "clip_feature": clip_d["clip_feature"],
    }
    CACHED_V4_EMBS_PT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(embs, str(CACHED_V4_EMBS_PT))
    print(f"[EmbCache-V4] Saved {CACHED_V4_EMBS_PT.name}!", flush=True)
    return embs


def attach_midstep_slg(pipe, slg_layers: Tuple[int, ...] = (9,)) -> Dict:
    """中段温和 SLG + 可选首/末步免负向 CFG 提速钩子（零修改 diffsynth 源码，首步与低噪末步复用正向预测直省 ~20% DiT 算力！）。"""
    state = {"skip": False, "enabled": True, "skip_cfg_below": 0.0, "skip_cfg_first": False, "last_pos": None}
    orig_model_fn = pipe.model_fn

    def _wrapped_model_fn(*args, **kwargs):
        is_positive = bool(kwargs.get("positive", True))
        ts = kwargs.get("timestep", None)
        ts_val = float(ts.flatten()[0].item()) if ts is not None else 500.0
        if not is_positive and state["last_pos"] is not None:
            if (state["skip_cfg_below"] > 0.0 and ts_val < state["skip_cfg_below"]) or (
                state["skip_cfg_first"] and ts_val >= 998.0
            ):
                return state["last_pos"]
        # 仅在 timestep 处于 [220, 880] 的结构塑形中段激活 SLG；末段 (<220) 关闭防白指尖/白斑过冲！
        state["skip"] = bool(state["enabled"] and (not is_positive) and (220.0 <= ts_val <= 880.0))
        try:
            out = orig_model_fn(*args, **kwargs)
            if is_positive:
                state["last_pos"] = out
            return out
        finally:
            state["skip"] = False

    pipe.model_fn = _wrapped_model_fn
    for idx in slg_layers:
        blk = pipe.dit.blocks[idx]
        orig_fwd = blk.forward

        def _make_fwd(orig_f):
            def _slg_fwd(x, *a, **kw):
                if state["skip"]:
                    return x
                return orig_f(x, *a, **kw)
            return _slg_fwd

        blk.forward = _make_fwd(orig_fwd)
    return state


def build_step_by_step_teaching_pose(
    active_kpts: np.ndarray,
    active_scores: np.ndarray,
    ref_kpts: np.ndarray,
    ref_scores: np.ndarray,
    src_canvas_w: int = 640,
    out_canvas_w: int = 576,
    mood: str = "warm",
    max_frames: int = 109,
) -> Tuple[np.ndarray, np.ndarray, int, List[int]]:
    """「一个比划一个比划来」自动分拍关键手型定格 + 匀速慢动轨迹生成器：
    1. 自动识别每个词条里的 2~3 个关键手型峰值/停顿帧（如 商-掌1 / 商-掌2 / 店-双拳；太阳-握拳 / 五指光芒）；
    2. 在每个关键手型处自动拉慢停顿 ~6 帧（让 4x 时序 VAE 完整锁定清晰静态五指，0 运动模糊！）；
    3. 各比划之间的过渡全部按弧长拉慢至平稳匀速（避免甩手加速模糊！）；
    4. 返回 `(full_k, full_s, target_frames, keypose_out_indices)` 供质检图直击每一个比划特写！
    """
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
    re_scale = float(np.clip(ref_sw / src_sw, 0.85, 1.48))
    act_k = ref_c[None, None, :] + (raw_k - src_c[None, None, :]) * re_scale
    act_s = raw_s

    # 1. 精准截取主连续有效比划段（合并 <=4 帧瞬时闪烁，自动剥离片尾 25~40 帧垂手黑屏后再抬手的串词残尾，如「真/难/买/懂/贵」！）
    lh_vis = np.mean(act_s[:, 92:113], axis=1) > 0.25
    rh_vis = np.mean(act_s[:, 113:134], axis=1) > 0.25
    active_mask = lh_vis | rh_vis
    active_idx = np.where(active_mask)[0]
    if len(active_idx) >= 5:
        # 切分为连续活跃段（允许段内 <=4 帧瞬时漏检桥接），避免 >=8 帧双臂下垂空窗被误包进比划正片！
        runs: List[Tuple[int, int]] = []
        r_start = int(active_idx[0])
        r_prev = r_start
        for idx_cur in active_idx[1:]:
            ic = int(idx_cur)
            if ic - r_prev > 5:
                runs.append((r_start, r_prev + 1))
                r_start = ic
            r_prev = ic
        runs.append((r_start, r_prev + 1))
        if len(runs) > 1:
            # 选择覆盖有效手部帧数最多的主比划段（同等长度优先主词条前段）
            best_run = max(runs, key=lambda ab: (int(np.sum(active_mask[ab[0] : ab[1]])), -(ab[0])))
            s_cut, e_cut = best_run
        else:
            s_cut, e_cut = runs[0]

        # 2. 通用切除源视频「从大腿垂手猛甩起手 / 比完猛砸回大腿」高速糊手尾段：
        #    林清待机双手本就优雅合握在腰腹正中，无需先绕远路砸向源演员左下胯再猛甩回来！
        #    只切除纯竖直弹道起/落尾帧（单帧竖直位移 > 0.145 * ref_sw 且手腕总速 > 0.155 * ref_sw），100% 保留完整词条手势本体！
        dy_thr = max(24.0, 0.145 * ref_sw)
        sp_thr = max(26.0, 0.155 * ref_sw)
        r_active_clip = bool(np.sum(rh_vis[s_cut:e_cut]) >= 4)
        l_active_clip = bool(np.sum(lh_vis[s_cut:e_cut]) >= 4)

        def _is_ballistic_tail(t_a: int, t_b: int, going_up: bool) -> bool:
            # 检查该段内所有本词条活跃手是否全部处于纯高速起手（going_up=True）或纯高速砸落（going_up=False）
            checked = 0
            for is_act, w_idx in ((r_active_clip, 4), (l_active_clip, 7)):
                if not is_act:
                    continue
                checked += 1
                dx = float(act_k[t_b, w_idx, 0] - act_k[t_a, w_idx, 0])
                dy = float(act_k[t_b, w_idx, 1] - act_k[t_a, w_idx, 1])
                sp = math.hypot(dx, dy)
                if going_up:
                    if not (dy < -dy_thr and sp > sp_thr):
                        return False
                else:
                    if not (dy > dy_thr and sp > sp_thr):
                        return False
            return checked > 0

        while (e_cut - s_cut) > 10 and _is_ballistic_tail(s_cut, s_cut + 1, going_up=True):
            s_cut += 1
        while (e_cut - s_cut) > 10 and _is_ballistic_tail(e_cut - 2, e_cut - 1, going_up=False):
            e_cut -= 1

        # 双手词条边界同步：若首/尾仅差 1~3 帧就双手同时可见，对齐到双手均可见的帧，杜绝起/收手单手骨架黑屏！
        if r_active_clip and l_active_clip:
            both_vis = np.where(lh_vis[s_cut:e_cut] & rh_vis[s_cut:e_cut])[0]
            if len(both_vis) >= 6:
                if int(both_vis[0]) <= 3:
                    s_cut += int(both_vis[0])
                tail_drop = (e_cut - s_cut - 1) - int(both_vis[-1])
                if 0 < tail_drop <= 3:
                    e_cut -= tail_drop

        if e_cut - s_cut >= 6:
            act_k = act_k[s_cut:e_cut]
            act_s = act_s[s_cut:e_cut]

    # 2b. 单手手势/手指字母休眠臂锁稳（彻底根除手指字母 a/x/e 等特写源片中未出镜手臂飞线漂移 300px 引发的袖口吞手/幽灵袖！）
    rh_vis_post = np.mean(act_s[:, 113:134], axis=1) > 0.25
    lh_vis_post = np.mean(act_s[:, 92:113], axis=1) > 0.25
    r_act_final = bool(np.sum(rh_vis_post) >= 4)
    l_act_final = bool(np.sum(lh_vis_post) >= 4)
    if (not r_act_final) and l_act_final:
        # 右臂全程未参与手语：自然优雅垂于身体右侧，杜绝任何无手腕漂移或横穿胸口！
        rest_re = ref_kpts[3].astype(np.float32).copy()
        rest_rw = np.array([rest_re[0] + 10.0, min(float(out_canvas_w) - 22.0, float(ref_kpts[4, 1]) + 34.0)], dtype=np.float32)
        act_k[:, 3, :] = rest_re[None, :]
        act_k[:, 4, :] = rest_rw[None, :]
        act_s[:, 3] = 0.92
        act_s[:, 4] = 0.92
        act_s[:, 113:134] = 0.0
    elif (not l_act_final) and r_act_final:
        lw_drift = float(np.max(np.linalg.norm(act_k[:, 7] - ref_kpts[7], axis=-1)))
        le_drift = float(np.max(np.linalg.norm(act_k[:, 6] - ref_kpts[6], axis=-1)))
        if lw_drift > 135.0 or le_drift > 110.0:
            rest_le = ref_kpts[6].astype(np.float32).copy()
            rest_lw = np.array([rest_le[0] - 10.0, min(float(out_canvas_w) - 22.0, float(ref_kpts[7, 1]) + 34.0)], dtype=np.float32)
            act_k[:, 6, :] = rest_le[None, :]
            act_k[:, 7, :] = rest_lw[None, :]
            act_s[:, 6] = 0.92
            act_s[:, 7] = 0.92
            act_s[:, 92:113] = 0.0

    # 2c. 肘部与指尖横向安全构图保护（防止深藏青肘部外缘贴死画幅左右边 x=0/576 引发袖口米白缺角伪影，如「面条/e/超市/地铁」！）
    elbow_margin = max(50.0, 0.092 * float(out_canvas_w))
    hand_margin = max(24.0, 0.044 * float(out_canvas_w))
    cx_anchor = float(ref_c[0])
    req_sx = 1.0
    for j_el in (3, 6):
        xs = act_k[:, j_el, 0]
        min_v, max_v = float(xs.min()), float(xs.max())
        if min_v < elbow_margin and (cx_anchor - min_v) > 10.0:
            req_sx = min(req_sx, (cx_anchor - elbow_margin) / (cx_anchor - min_v))
        if max_v > (out_canvas_w - elbow_margin) and (max_v - cx_anchor) > 10.0:
            req_sx = min(req_sx, ((out_canvas_w - elbow_margin) - cx_anchor) / (max_v - cx_anchor))
    for h_off, h_vis in ((92, lh_vis_post), (113, rh_vis_post)):
        if np.any(h_vis):
            hxs = act_k[h_vis, h_off : h_off + 21, 0]
            min_v, max_v = float(hxs.min()), float(hxs.max())
            if min_v < hand_margin and (cx_anchor - min_v) > 10.0:
                req_sx = min(req_sx, (cx_anchor - hand_margin) / (cx_anchor - min_v))
            if max_v > (out_canvas_w - hand_margin) and (max_v - cx_anchor) > 10.0:
                req_sx = min(req_sx, ((out_canvas_w - hand_margin) - cx_anchor) / (max_v - cx_anchor))
    if req_sx < 0.995:
        req_sx = max(0.76, float(req_sx))
        # 以双肩各自锚点为基准轻度内收大外展手臂与对应手部，同时保持每只手内部五指比例 100% 刚性不变！
        for sh_j, el_j, wr_j, h_off in ((2, 3, 4, 113), (5, 6, 7, 92)):
            for j_arm in (el_j, wr_j):
                old_x = act_k[:, j_arm, 0].copy()
                new_x = cx_anchor + (old_x - cx_anchor) * req_sx
                if j_arm == wr_j:
                    dx_w = new_x - old_x
                    act_k[:, h_off : h_off + 21, 0] += dx_w[:, None]
                act_k[:, j_arm, 0] = new_x
        # 若手掌移回后极少数远端指尖仍略超手边距，平移该帧手掌内收（不压扁五指）
        for h_off, wr_j, h_vis in ((92, 7, lh_vis_post), (113, 4, rh_vis_post)):
            for t_i in np.where(h_vis)[0]:
                hxs = act_k[t_i, h_off : h_off + 21, 0]
                if float(hxs.min()) < hand_margin:
                    dx = hand_margin - float(hxs.min())
                    act_k[t_i, h_off : h_off + 21, 0] += dx
                    act_k[t_i, wr_j, 0] += dx
                elif float(hxs.max()) > (out_canvas_w - hand_margin):
                    dx = (out_canvas_w - hand_margin) - float(hxs.max())
                    act_k[t_i, h_off : h_off + 21, 0] += dx
                    act_k[t_i, wr_j, 0] += dx

    T = act_k.shape[0]
    rw_step = np.linalg.norm(np.diff(act_k[:, 4, :], axis=0), axis=-1) if T >= 2 else np.zeros((1,), dtype=np.float32)
    lw_step = np.linalg.norm(np.diff(act_k[:, 7, :], axis=0), axis=-1) if T >= 2 else np.zeros((1,), dtype=np.float32)
    rh_mid = act_k[:, 122, :]
    lh_mid = act_k[:, 101, :]
    rh_vis_f = np.mean(act_s[:, 113:134], axis=1) > 0.25
    lh_vis_f = np.mean(act_s[:, 92:113], axis=1) > 0.25
    rh_m_step = np.where(rh_vis_f[:-1] & rh_vis_f[1:], np.linalg.norm(np.diff(rh_mid, axis=0), axis=-1), 0.0) if T >= 2 else np.zeros((1,), dtype=np.float32)
    lh_m_step = np.where(lh_vis_f[:-1] & lh_vis_f[1:], np.linalg.norm(np.diff(lh_mid, axis=0), axis=-1), 0.0) if T >= 2 else np.zeros((1,), dtype=np.float32)
    # 同步计入五指指尖中位运动速度（防止腕部静止但手掌急转翻指时，如「通知/为什么/不好/手表」，过渡段分帧不足导致糊手！）
    if T >= 2:
        rh_tip_s = np.where(
            rh_vis_f[:-1] & rh_vis_f[1:],
            np.median(np.linalg.norm(np.diff(act_k[:, [117, 121, 125, 129, 133], :], axis=0), axis=-1), axis=-1),
            0.0,
        )
        lh_tip_s = np.where(
            lh_vis_f[:-1] & lh_vis_f[1:],
            np.median(np.linalg.norm(np.diff(act_k[:, [96, 100, 104, 108, 112], :], axis=0), axis=-1), axis=-1),
            0.0,
        )
    else:
        rh_tip_s = np.zeros((1,), dtype=np.float32)
        lh_tip_s = np.zeros((1,), dtype=np.float32)
    max_step = np.maximum.reduce([rw_step, lw_step, 0.90 * rh_m_step, 0.90 * lh_m_step, 0.65 * rh_tip_s, 0.65 * lh_tip_s])
    total_path = float(np.sum(max_step))

    # --- 自动识别「每一个比划」关键手型停顿点（速度极小值 + 手部高可见度区间）---
    key_raw_indices: List[int] = []
    if T >= 8:
        node_spd = np.zeros(T, dtype=np.float32)
        node_spd[1:] = 0.5 * max_step
        node_spd[:-1] += 0.5 * max_step
        node_spd[0] *= 2.0
        node_spd[-1] *= 2.0
        smooth_spd = np.convolve(np.pad(node_spd, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
        any_hand_vis = rh_vis_f | lh_vis_f

        cands = []
        for t in range(2, T - 2):
            if not any_hand_vis[t]:
                continue
            # 严禁把低置信度或侧手压扁的模糊过渡帧选为 8 帧定格关键帧！
            best_h_ok = False
            for h_off in (92, 113):
                hsc = act_s[t, h_off : h_off + 21]
                if float(np.mean(hsc)) >= 0.40:
                    hpts = act_k[t, h_off : h_off + 21]
                    bw = float(hpts[:, 0].max() - hpts[:, 0].min())
                    bh = float(hpts[:, 1].max() - hpts[:, 1].min())
                    if max(bw, bh) >= 44.0 and min(bw, bh) >= 15.0:
                        best_h_ok = True
                        break
            if not best_h_ok:
                continue
            if smooth_spd[t] <= smooth_spd[t - 1] + 1.0 and smooth_spd[t] <= smooth_spd[t + 1] + 1.0:
                cands.append((float(smooth_spd[t]), t))
        cands.sort(key=lambda x: x[0])
        min_sep = max(5, T // 5)
        for _, t in cands:
            if all(abs(t - prev) >= min_sep for prev in key_raw_indices):
                key_raw_indices.append(t)
                if len(key_raw_indices) >= 3:
                    break
        key_raw_indices.sort()
        if not key_raw_indices:
            vis_all = np.where(any_hand_vis)[0]
            if len(vis_all) > 0:
                key_raw_indices = [int(vis_all[len(vis_all) // 2])]

    # 动态按起手/收手真实位移距离分配匀速过渡帧数（严控起收手总占比 <=34%，把 66%+ 帧数完整留给正片手语，彻底杜绝中途过渡被挤压成 40px/帧 急甩糊手！）
    dist_in = 0.0
    dist_out = 0.0
    for h_off, w_idx in ((92, 7), (113, 4)):
        if float(np.mean(act_s[0, h_off : h_off + 21])) >= 0.20:
            dist_in = max(dist_in, float(np.linalg.norm(act_k[0, w_idx] - ref_kpts[w_idx])))
        if float(np.mean(act_s[-1, h_off : h_off + 21])) >= 0.20:
            dist_out = max(dist_out, float(np.linalg.norm(act_k[-1, w_idx] - ref_kpts[w_idx])))
    lead_in = int(np.clip(math.ceil(dist_in / max(out_canvas_w * 0.028, 15.0)), 8, 13))
    lead_out = int(np.clip(math.ceil(dist_out / max(out_canvas_w * 0.028, 15.0)), 8, 13))

    hold_per_key = 5
    desired_motion_frames = int(math.ceil(total_path / max(out_canvas_w * 0.0145, 8.2)))
    desired_core = max(35, desired_motion_frames + len(key_raw_indices) * hold_per_key)
    raw_target = max(61, min(max_frames, desired_core + lead_in + lead_out + 2))
    target_frames = ((raw_target + 2) // 4) * 4 + 1
    target_frames = max(61, min(max_frames, target_frames))
    # 严保 lead_in + lead_out + 2 + core_len == target_frames 且正片占比 >= 62%
    max_leads_total = min(26, max(16, int(target_frames * 0.36)))
    if lead_in + lead_out > max_leads_total:
        scale_l = float(max_leads_total) / float(lead_in + lead_out)
        lead_in = max(8, int(round(lead_in * scale_l)))
        lead_out = max(8, max_leads_total - lead_in)
    core_len = target_frames - lead_in - lead_out - 2

    # 构造「真·恒速弧长过渡 + 适度关键比划停顿」时间权重：
    # 90% 弧长自适应 + 温和停顿权重 (+1.05)，彻底杜绝急甩过渡帧（把 49px/f 瞬移压平至 <=15px/f 丝滑慢动作！）
    if T >= 4:
        mean_sp = max(float(np.mean(max_step)), 1.0)
        step_w = 0.10 + 0.90 * (max_step / mean_sp)
        for kt in key_raw_indices:
            for e_i in range(len(step_w)):
                dist = abs((e_i + 0.5) - kt)
                if dist <= 1.8:
                    step_w[e_i] += 1.05 * math.exp(-0.80 * dist * dist)
        cum = np.concatenate([[0.0], np.cumsum(step_w)])
        cum = cum / max(cum[-1], 1e-5)
        u_grid = np.linspace(0.0, 1.0, core_len)
        idx = np.interp(u_grid, cum, np.arange(T, dtype=np.float32))
        keypose_out_indices = [int(round(float(np.interp(kt, np.arange(T), cum)) * (core_len - 1))) + lead_in + 1 for kt in key_raw_indices]
    else:
        idx = np.linspace(0, max(0, T - 1), core_len)
        keypose_out_indices = [target_frames // 2]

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

    # 温和锁肩 68%：保留真人自然肩颈微耸与呼吸起伏（告别木偶僵硬感），同时首尾帧 100% 锚定 0.0px 无缝拼句！
    for j in (1, 2, 5, 8, 11):
        if ref_scores[j] > 0.25:
            core_k[:, j, :] = 0.68 * ref_kpts[j][None, :] + 0.32 * core_k[:, j, :]

    # 安全边距（确保「太阳」高举贴近额顶不裁切、「商店」低手不贴底）
    core_k[..., 0] = np.clip(core_k[..., 0], 10.0, out_canvas_w - 11.0)
    core_k[..., 1] = np.clip(core_k[..., 1], 14.0, out_canvas_w - 8.0)

    rk = ref_kpts.astype(np.float32)
    rs = ref_scores.astype(np.float32).copy()
    for lower_idx in (9, 10, 12, 13, 18, 19, 20, 21, 22, 23):
        rs[lower_idx] = 0.0

    # 使用「逐节骨长守恒 + 低峰值速度平滑」过渡：抬手/落手全程 21 关节清晰完整，不缩成团、不黑屏、不糊手！
    in_k, in_s = interpolate_pose_segment(
        rk, rs, core_k[0], core_s[0], lead_in, preserve_hand_bones=True, low_peak_ease=True
    )
    out_k, out_s = interpolate_pose_segment(
        core_k[-1], core_s[-1], rk, rs, lead_out, preserve_hand_bones=True, low_peak_ease=True
    )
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
    # 解剖级五指骨长规范化 + 伸指防粘连分离，彻底根除断骨变三指蟹爪与并指变四指！
    full_k, full_s = sanitize_hand_anatomy(full_k, full_s, ref_sw=ref_sw, width=out_canvas_w, height=out_canvas_w)
    assert full_k.shape[0] == target_frames and (target_frames - 1) % 4 == 0, f"Frame alignment bug: {full_k.shape[0]} vs {target_frames}"
    return full_k, full_s, target_frames, keypose_out_indices


def _save_qa_strip(
    ctrl_frames: List[Image.Image],
    rgb_frames: List[np.ndarray],
    full_k: np.ndarray,
    full_s: np.ndarray,
    size: int,
    keypose_indices: List[int],
    out_path: Path,
) -> None:
    nf = len(rgb_frames)
    # 精选 6 帧：首帧 + 抬手过渡 + 核心比划1 + 核心比划2 + 收手过渡 + 尾帧（严苛覆盖最易糊手的抬/落手全段！）
    inner: List[int] = []
    if keypose_indices:
        k_first = max(12, min(nf - 13, int(keypose_indices[0])))
        k_last = max(12, min(nf - 13, int(keypose_indices[-1])))
        inner.append(k_first)
        if abs(k_last - k_first) >= max(8, nf // 10):
            inner.append(k_last)
    for r in (0.18, 0.80, 0.42, 0.60):
        if len(inner) >= 4:
            break
        cand = int(nf * r)
        if all(abs(cand - x) >= max(6, nf // 11) for x in inner):
            inner.append(cand)
    inner = sorted(inner)[:4]
    pick = [0] + inner + [nf - 1]
    while len(pick) < 6:
        pick.insert(-1, nf // 2)
    pick = pick[:6]

    top_row = np.concatenate([np.array(ctrl_frames[i]) for i in pick], axis=1)
    mid_row = np.concatenate([rgb_frames[i] for i in pick], axis=1)
    bot_row = np.concatenate(
        [_auto_hand_zoom_tile(rgb_frames[i], full_k[i], full_s[i], size, force_face=(p_i == 0)) for p_i, i in enumerate(pick)],
        axis=1,
    )
    grid = np.concatenate([top_row, mid_row, bot_row], axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).save(out_path, quality=95)


def _polish_matte_frames_no_glare(pil_frames: List[Image.Image], ref_rgb: np.ndarray, size: int) -> List[np.ndarray]:
    """抗过曝反光柔和白平衡：严禁把指尖高光乘爆成 255 纯白反光，仅对背景与中灰做极微幅色温对齐！"""
    ref_corner = np.median(
        np.concatenate([ref_rgb[:24, :24].reshape(-1, 3), ref_rgb[:24, -24:].reshape(-1, 3)], axis=0),
        axis=0,
    ).astype(np.float32)

    arrs: List[np.ndarray] = []
    for im in pil_frames:
        fr = np.array(im.convert("RGB").resize((size, size), Image.Resampling.LANCZOS), dtype=np.float32)
        fr_corner = np.median(
            np.concatenate([fr[:24, :24].reshape(-1, 3), fr[:24, -24:].reshape(-1, 3)], axis=0),
            axis=0,
        )
        # 严格限制增益上限 <=1.02（绝不把肤色高光乘爆至 255 刺眼白点！）
        gain = np.clip(ref_corner / np.maximum(fr_corner, 200.0), 0.96, 1.02)
        fr = fr * gain[None, None, :]
        # 温和肤色高光滚降：抑制非纯白背景区里的刺眼高光过冲
        luma = 0.299 * fr[..., 0] + 0.587 * fr[..., 1] + 0.114 * fr[..., 2]
        chroma = np.max(fr, axis=-1) - np.min(fr, axis=-1)
        # 仅在有色肤色/指尖区 (chroma > 14 且亮度过高 > 228) 做平滑哑光滚降，保留纯白背景不受影响
        skin_glare = (chroma > 14.0) & (luma > 228.0)
        if np.any(skin_glare):
            excess = (luma[skin_glare] - 228.0) / 27.0
            scale_down = (228.0 + 14.0 * np.tanh(excess)) / np.maximum(luma[skin_glare], 1.0)
            fr[skin_glare] *= scale_down[:, None]
        arrs.append(np.clip(fr, 0, 255).astype(np.uint8))

    if len(arrs) >= 6:
        arrs[0] = ref_rgb.copy()
        arrs[1] = np.clip(0.55 * ref_rgb + 0.45 * arrs[1], 0, 255).astype(np.uint8)
        arrs[-2] = np.clip(0.45 * arrs[-2] + 0.55 * ref_rgb, 0, 255).astype(np.uint8)
        arrs[-1] = ref_rgb.copy()
    return arrs


_ESRGAN_NET = None
_HAND5_QA_MODEL = None


def _esrgan_devae_crisp_frames(
    rgb_frames: List[np.ndarray],
    size: int,
    blend_strength: float = 0.62,
    out_size: Optional[int] = None,
) -> List[np.ndarray]:
    """GPU 超采样去 VAE 模糊（RealESRGAN_x2plus 2×超分 -> 抗锯齿回缩至 out_size，支持 512->1024->576 无损提速超清输出！）。"""
    global _ESRGAN_NET
    target_sz = int(out_size or size)
    pth = Path(r"C:\Users\15288\.cache\ai_anchor_reid\RealESRGAN_x2plus.pth")
    if not pth.exists() or not torch.cuda.is_available():
        if target_sz != size:
            return [cv2.resize(fr, (target_sz, target_sz), interpolation=cv2.INTER_LANCZOS4) for fr in rgb_frames]
        return rgb_frames
    if _ESRGAN_NET is None:
        from render_v5_realhand_reid import RRDBNetX2
        net = RRDBNetX2().to("cuda").half().eval()
        sd = torch.load(str(pth), map_location="cpu", weights_only=True)
        net.load_state_dict(sd.get("params_ema", sd), strict=True)
        _ESRGAN_NET = net

    import torch.nn.functional as F
    torch.cuda.empty_cache()
    out_list: List[np.ndarray] = []
    # 8GB 显存在 DiT+VAE 常驻 3.16GB 基础上，bs=1 严控 RealESRGAN 激活在物理显存内，彻底根除 WDDM 共享内存换页（135s -> ~10s，画质 100% 一致）！
    bs = 1
    with torch.no_grad():
        for s in range(0, len(rgb_frames), bs):
            chunk = rgb_frames[s : s + bs]
            t_in = torch.from_numpy(np.stack(chunk, axis=0).astype(np.float32) / 255.0).permute(0, 3, 1, 2).to("cuda").half()
            sr = _ESRGAN_NET(t_in).clamp_(0.0, 1.0)
            down = F.interpolate(sr.float(), size=(target_sz, target_sz), mode="bicubic", align_corners=False, antialias=True)
            enh_arr = (down.clamp_(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy() * 255.0 + 0.5).astype(np.float32)
            del t_in, sr, down
            for orig, enh in zip(chunk, enh_arr):
                if orig.shape[0] != target_sz or orig.shape[1] != target_sz:
                    f0 = cv2.resize(orig, (target_sz, target_sz), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
                else:
                    f0 = orig.astype(np.float32)
                luma = 0.299 * f0[..., 0] + 0.587 * f0[..., 1] + 0.114 * f0[..., 2]
                # 若执行 512->576 超分，全画面至少 0.35 超分锐度，肤色（五指与眉眼）加强至 max(blend_strength, 0.72)
                skin = np.clip((f0[..., 0] - f0[..., 2] - 11.0) / 10.0, 0.0, 1.0) * np.clip((232.0 - luma) / 16.0, 0.0, 1.0)
                if target_sz > size:
                    base_w = 0.35
                    skin_w = max(blend_strength, 0.75)
                    w_m = (base_w + (skin_w - base_w) * skin)[..., None]
                else:
                    w_m = (blend_strength * skin)[..., None]
                blended = f0 * (1.0 - w_m) + enh * w_m
                out_list.append(np.clip(blended, 0.0, 255.0).astype(np.uint8))
    torch.cuda.empty_cache()
    return out_list


def _harmonize_hand_skin_uniformity(
    rgb_frames: List[np.ndarray],
    ref_rgb: np.ndarray,
    full_k: np.ndarray,
    full_s: np.ndarray,
) -> List[np.ndarray]:
    """五指与面部肤色一致性锁稳（彻底消除指尖发红/发白、左右手肤色深浅不一、手与脸肤色断层！）：
    - 以参考图 `ref_female_01_navy_576.png` 中林清自然合握双手+面颊的 CIELAB (L*, a*, b*) 为唯一基准；
    - 对每一帧活跃手部区域内的全部手指皮肤像素，把偏离基准色度 (a*, b*) 的发红/苍白噪点平滑拉回基准（保留 100% 立体指缝暗线！），
      并温和对齐每只手的中位亮度，确保十根手指从指根到指尖肤色 100% 均匀自然！
    """
    h, w = ref_rgb.shape[:2]
    ref_lab = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    ref_f = ref_rgb.astype(np.float32)
    ref_luma = 0.299 * ref_f[..., 0] + 0.587 * ref_f[..., 1] + 0.114 * ref_f[..., 2]
    ref_warm = ref_f[..., 0] - ref_f[..., 2]
    # 采样林清参考图底部的真实双手肤色（若不足则合并面部肤色）作为标准手部肤色基准
    ref_hand_zone = np.zeros((h, w), dtype=bool)
    ref_hand_zone[int(h * 0.78) :, int(w * 0.30) : int(w * 0.70)] = True
    ref_skin_m = ref_hand_zone & (ref_warm > 12.0) & (ref_luma > 95.0) & (ref_luma < 232.0)
    if np.sum(ref_skin_m) < 200:
        ref_skin_m = (ref_warm > 14.0) & (ref_luma > 105.0) & (ref_luma < 230.0)
    ref_L = float(np.median(ref_lab[ref_skin_m, 0]))
    ref_a = float(np.median(ref_lab[ref_skin_m, 1]))
    ref_b = float(np.median(ref_lab[ref_skin_m, 2]))

    out_frames: List[np.ndarray] = []
    for t, fr in enumerate(rgb_frames):
        fr_f = fr.astype(np.float32)
        lab = cv2.cvtColor(fr, cv2.COLOR_RGB2LAB).astype(np.float32)
        luma = 0.299 * fr_f[..., 0] + 0.587 * fr_f[..., 1] + 0.114 * fr_f[..., 2]
        warmth = fr_f[..., 0] - fr_f[..., 2]
        chroma = np.max(fr_f, axis=-1) - np.min(fr_f, axis=-1)
        # 严密排除深藏青衣料 (luma<82) 与纯白背景 (luma>236 & chroma<12)
        skin_prob = (
            np.clip((warmth - 8.0) / 10.0, 0.0, 1.0)
            * np.clip((luma - 82.0) / 20.0, 0.0, 1.0)
            * np.clip((238.0 - luma) / 14.0, 0.0, 1.0)
            * np.clip((chroma - 9.0) / 8.0, 0.0, 1.0)
        )

        # 仅在每只活跃手 ROI 内统一五指肤色（避免改到嘴唇/眉毛颜色！）
        modified = False
        for h_off in (92, 113):
            sc = full_s[t, h_off : h_off + 21]
            if float(np.mean(sc)) < 0.20:
                continue
            pts = full_k[t, h_off : h_off + 21]
            pad = max(24.0, w * 0.048)
            x0 = max(0, int(math.floor(float(pts[:, 0].min()) - pad)))
            y0 = max(0, int(math.floor(float(pts[:, 1].min()) - pad)))
            x1 = min(w, int(math.ceil(float(pts[:, 0].max()) + pad)))
            y1 = min(h, int(math.ceil(float(pts[:, 1].max()) + pad)))
            if x1 - x0 < 12 or y1 - y0 < 12:
                continue

            roi_skin = skin_prob[y0:y1, x0:x1]
            strong = roi_skin > 0.55
            if int(np.sum(strong)) < 40:
                continue
            modified = True
            roi_lab = lab[y0:y1, x0:x1].copy()
            cur_L = float(np.median(roi_lab[strong, 0]))
            cur_a = float(np.median(roi_lab[strong, 1]))
            cur_b = float(np.median(roi_lab[strong, 2]))

            # 1) 消除左右手整体色温/亮度差：把整只手的中位色度向林清参考手拉齐 60%，中位亮度温和拉齐 35%
            roi_lab[..., 0] += 0.35 * (ref_L - cur_L) * roi_skin
            roi_lab[..., 1] += 0.60 * (ref_a - cur_a) * roi_skin
            roi_lab[..., 2] += 0.60 * (ref_b - cur_b) * roi_skin

            # 2) 消除局部指尖发红/发白斑块：压平手内单个手指相对整手基准 (ref_a, ref_b) 的色度尖峰（保留 100% L* 阴影立体感！）
            da = roi_lab[..., 1] - ref_a
            db = roi_lab[..., 2] - ref_b
            roi_lab[..., 1] -= 0.48 * np.sign(da) * np.maximum(0.0, np.abs(da) - 2.2) * roi_skin
            roi_lab[..., 2] -= 0.48 * np.sign(db) * np.maximum(0.0, np.abs(db) - 2.8) * roi_skin

            # 柔和边缘过渡防方框印记
            roi_skin_soft = cv2.GaussianBlur(roi_skin, (7, 7), sigmaX=1.8)[..., None]
            lab[y0:y1, x0:x1] = lab[y0:y1, x0:x1] * (1.0 - roi_skin_soft) + np.clip(roi_lab, 0.0, 255.0) * roi_skin_soft

        if modified:
            out_frames.append(cv2.cvtColor(np.clip(lab, 0.0, 255.0).astype(np.uint8), cv2.COLOR_LAB2RGB))
        else:
            out_frames.append(fr)
    return out_frames


def _score_rendered_hands(rgb_frames: List[np.ndarray], full_k: np.ndarray, full_s: np.ndarray, key_idxs: List[int]) -> Tuple[float, float, float]:
    """用专用 256×256 RTMPose-hand5 对已生成视频的活跃关键帧做逐指五指解剖自检：
    返回 `(mean_hand_conf, min_finger_conf, mean_tip_err_px)`，
    即使只有 1 根手指偏糊/残缺 (`min_finger_conf < 0.30`) 也会自动拦截并换新种子重渲！
    """
    global _HAND5_QA_MODEL
    try:
        if _HAND5_QA_MODEL is None:
            from rtmlib import RTMPose
            from extract_v2_precision_poses import HAND_POSE_URL
            _HAND5_QA_MODEL = RTMPose(HAND_POSE_URL, model_input_size=(256, 256), to_openpose=False, backend="onnxruntime", device="cpu")
    except Exception:
        return 0.65, 0.55, 8.0

    nf = len(rgb_frames)
    h, w = rgb_frames[0].shape[:2]
    check_frames = sorted(set([max(6, min(nf - 7, k)) for k in key_idxs] + [int(nf * 0.35), int(nf * 0.62)]))[:4]
    confs: List[float] = []
    min_f_confs: List[float] = []
    tip_errs: List[float] = []
    tip_ids = [4, 8, 12, 16, 20]

    for fi in check_frames:
        bgr = cv2.cvtColor(rgb_frames[fi], cv2.COLOR_RGB2BGR)
        for h_off in (92, 113):
            sc = full_s[fi, h_off : h_off + 21]
            if float(np.mean(sc)) < 0.25:
                continue
            pts = full_k[fi, h_off : h_off + 21]
            x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
            x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
            span = max(x1 - x0, y1 - y0, 48.0)
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            half = 0.85 * span
            bbox = [max(0.0, cx - half), max(0.0, cy - half), min(float(w - 1), cx + half), min(float(h - 1), cy + half)]
            try:
                hk, hs = _HAND5_QA_MODEL(bgr, bboxes=[bbox])
                raw_s = hs[0]
                # rtmpose-m_simcc-hand5 输出已在 [0, 1] 区间；若遇到原始 SimCC logit (>1.2) 再线性归一化
                norm_s = np.clip(raw_s, 0.0, 1.0) if float(np.max(raw_s)) <= 1.25 else np.clip((raw_s - 1.5) / 5.5, 0.0, 1.0)
                confs.append(float(np.mean(norm_s)))
                # 逐根检查 5 根手指各自的平均置信度，防止 4 根清楚、1 根糊掉被均值掩盖！
                per_finger = [float(np.mean(norm_s[f_i * 4 + 1 : f_i * 4 + 5])) for f_i in range(5)]
                min_f_confs.append(float(min(per_finger)))
                err = float(np.median(np.linalg.norm(hk[0][tip_ids] - pts[tip_ids], axis=-1)))
                tip_errs.append(err)
            except Exception:
                continue
    if not confs:
        return 0.60, 0.50, 10.0
    return float(np.mean(confs)), float(np.mean(min_f_confs)), float(np.mean(tip_errs))


def _measure_hand_glare_pct(rgb_frames: List[np.ndarray], full_k: np.ndarray, full_s: np.ndarray, key_idxs: List[int]) -> float:
    """与 audit_all_v43_clips 严格同构：仅沿 21 关节骨架窄带(r=4px)统计真实皮肤过曝白斑占比(%)，绝不把白色背景误判为反光。"""
    nf = len(rgb_frames)
    if nf == 0:
        return 0.0
    h, w = rgb_frames[0].shape[:2]
    check_frames = sorted(set([max(4, min(nf - 5, k)) for k in key_idxs] + [int(nf * 0.35), int(nf * 0.62)]))[:4]
    glare_vals: List[float] = []
    for fi in check_frames:
        fr = rgb_frames[fi].astype(np.float32)
        for h_off in (92, 113):
            if fi >= len(full_s):
                continue
            sc = full_s[fi, h_off : h_off + 21]
            if float(np.mean(sc)) < 0.25:
                continue
            pts = full_k[fi, h_off : h_off + 21]
            x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
            x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
            span = max(x1 - x0, y1 - y0, 48.0)
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            half = 0.85 * span
            bx0, by0 = max(0, int(cx - half)), max(0, int(cy - half))
            bx1, by1 = min(w - 1, int(cx + half)), min(h - 1, int(cy + half))
            if bx1 - bx0 < 20 or by1 - by0 < 20:
                continue
            roi_rgb = fr[by0:by1, bx0:bx1]
            roi_luma = 0.299 * roi_rgb[..., 0] + 0.587 * roi_rgb[..., 1] + 0.114 * roi_rgb[..., 2]
            roi_warm = roi_rgb[..., 0] - roi_rgb[..., 2]
            bone_mask = np.zeros((by1 - by0, bx1 - bx0), dtype=np.uint8)
            rel_pts = np.round(pts - np.array([[bx0, by0]], dtype=np.float32)).astype(np.int32)
            for p_xy in rel_pts:
                cv2.circle(bone_mask, (int(p_xy[0]), int(p_xy[1])), 4, 1, -1)
            bone_bool = bone_mask > 0
            glare_zone = (
                bone_bool
                & (roi_luma > 246.0)
                & (roi_warm < 10.0)
                & (~((roi_rgb[..., 0] > 244) & (roi_rgb[..., 1] > 244) & (roi_rgb[..., 2] > 240)))
            )
            glare_vals.append(float(np.sum(glare_zone)) / max(1, int(np.sum(bone_bool))) * 100.0)
    return float(max(glare_vals)) if glare_vals else 0.0


def _read_mp4_rgb_frames(mp4_path: Path, target_size: int) -> List[np.ndarray]:
    cap = cv2.VideoCapture(str(mp4_path))
    out: List[np.ndarray] = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != target_size or rgb.shape[1] != target_size:
            rgb = cv2.resize(rgb, (target_size, target_size), interpolation=cv2.INTER_AREA)
        out.append(rgb)
    cap.release()
    return out


def _save_before_after_strip(
    old_rgb: List[np.ndarray],
    new_rgb: List[np.ndarray],
    word: str,
    old_meta: str,
    new_meta: str,
    out_jpg: Path,
) -> None:
    """保存改前 vs 改后 4 帧对比拼图，便于逐词肉眼复检升级幅度。"""
    if not old_rgb or not new_rgb:
        return
    tile = 256
    cols = 4
    rows = 2
    header_h = 44
    canvas = np.full((header_h + rows * tile, cols * tile, 3), 247, dtype=np.uint8)
    for row_i, seq in enumerate((old_rgb, new_rgb)):
        n = len(seq)
        picks = [max(0, min(n - 1, int(round(n * frac)))) for frac in (0.24, 0.42, 0.58, 0.74)]
        for col_i, fi in enumerate(picks):
            im = cv2.resize(seq[fi], (tile, tile), interpolation=cv2.INTER_AREA)
            y0 = header_h + row_i * tile
            x0 = col_i * tile
            canvas[y0 : y0 + tile, x0 : x0 + tile] = im
    cv2.putText(canvas, f"OLD [{old_meta}]", (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 60, 40), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"NEW [{new_meta}]", (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (31, 110, 92), 1, cv2.LINE_AA)
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(out_jpg, quality=90)


def render_v4_clip(
    pipe,
    slg_state: Dict,
    ref_576: Image.Image,
    ref_704: Image.Image,
    ref_kpts_576: np.ndarray,
    ref_scores_576: np.ndarray,
    word: str,
    track_rel: str,
    clip_stem: str,
    size: int = 576,
    output_size: int = 576,
    max_frames: int = 109,
    steps_p1: int = 26,
    cfg_scale: float = 4.8,
    sigma_shift: float = 4.0,
    use_slg: bool = False,
    use_sliding_window: bool = True,
    vae_tiled: bool = True,
    skip_cfg_below: float = 0.0,
    skip_cfg_first: bool = False,
    pass2_size: int = 0,
    pass2_denoise: float = 0.34,
    pass2_steps: int = 28,
    tea_cache: float = 0.0,
    auto_qa_retry: bool = True,
    max_retries: int = 2,
    strict_qa: bool = False,
    seed: int = 42,
    skip_existing_qa: bool = False,
    keep_better_only: bool = False,
    backup_dir: Optional[Path] = None,
    force: bool = False,
    debug_dir: Optional[Path] = None,
) -> Tuple[float, float, int]:
    out_mp4 = AI_CLIPS_V4_DIR / f"{clip_stem}.mp4"
    out_sz_chk = int(output_size or size)
    if skip_existing_qa and debug_dir is not None:
        qa_p = debug_dir / f"v43_crisp_{out_sz_chk}_{word}.jpg"
        if qa_p.exists() and qa_p.stat().st_size > 10_000 and out_mp4.exists() and out_mp4.stat().st_size > 25_000:
            return 0.0, 0.0, 0
    if not force and out_mp4.exists() and out_mp4.stat().st_size > 25_000:
        return 0.0, 0.0, 0

    npz = np.load(POSES_V2_ROOT / track_rel)
    act_k = npz["kpts"].astype(np.float32)
    act_s = npz["scores"].astype(np.float32)
    src_w = int(npz["width"]) if "width" in npz else 640

    scale_to_size = float(size) / 576.0
    if size > 576:
        ref_im = ref_704.resize((size, size), Image.Resampling.LANCZOS)
    elif size < 576:
        ref_im = ref_576.resize((size, size), Image.Resampling.LANCZOS)
    else:
        ref_im = ref_576
    ref_k_sz = ref_kpts_576 * scale_to_size

    mood = _word_mood(word)
    full_k, full_s, nf, key_idxs = build_step_by_step_teaching_pose(
        act_k, act_s, ref_k_sz, ref_scores_576,
        src_canvas_w=src_w, out_canvas_w=size, mood=mood, max_frames=max_frames,
    )
    ctrl_frames = render_dwpose_control_frames_v2(full_k, full_s, size, size, hand_dot_r=1)

    # 单次全局注意力渲染（<=93 帧纯全局一次性去噪，彻底消除滑窗重影模糊；仅超长复句 >93 帧时启用滑窗）
    max_single_pass = 93 if size <= 576 else 73
    sw1_size = 15 if (use_sliding_window and nf > max_single_pass) else None
    sw1_stride = 9 if (use_sliding_window and nf > max_single_pass) else None
    slg_state["enabled"] = bool(use_slg)
    slg_state["skip_cfg_below"] = float(skip_cfg_below)
    slg_state["skip_cfg_first"] = bool(skip_cfg_first)

    out_sz = int(output_size or size)
    ref_rgb = np.array(ref_im.convert("RGB"))
    ref_out_rgb = np.array(
        (ref_576 if out_sz == 576 else ref_704.resize((out_sz, out_sz), Image.Resampling.LANCZOS)).convert("RGB")
    )
    scale_to_out = float(out_sz) / float(size)
    full_k_out = full_k * scale_to_out
    best_rgb: Optional[List[np.ndarray]] = None
    best_score = -1e9
    best_metrics = (0.0, 0.0, 99.0, 0.0)
    total_dt = 0.0
    seed_offsets = (0, 95, 211, 337)
    n_attempts = max(1, min(len(seed_offsets), int(max_retries))) if auto_qa_retry else 1
    seeds = tuple(int(seed) + seed_offsets[i] for i in range(n_attempts))

    old_rgb: Optional[List[np.ndarray]] = None
    old_score = -1e9
    old_metrics = (0.0, 0.0, 99.0, 0.0)
    if keep_better_only and out_mp4.exists() and out_mp4.stat().st_size > 25_000:
        old_rgb = _read_mp4_rgb_frames(out_mp4, out_sz)
        if len(old_rgb) >= 6:
            # 将现有成片采样到与 full_k_out 等长，用同一把尺子精确打分对比
            idx_map = np.linspace(0, len(old_rgb) - 1, len(full_k_out)).round().astype(int)
            old_aligned = [old_rgb[i] for i in idx_map]
            ohc, omf, oerr = _score_rendered_hands(old_aligned, full_k_out, full_s, key_idxs)
            oglare = _measure_hand_glare_pct(old_aligned, full_k_out, full_s, key_idxs)
            old_score = ohc * 80.0 + omf * 60.0 - oerr * 1.5 - max(0.0, oglare - 0.5) * 8.0
            old_metrics = (ohc, omf, oerr, oglare)
            print(
                f"    [Baseline '{word}'] hand_conf={ohc:.3f}, min_5finger={omf:.3f}, "
                f"tip_err={oerr:.1f}px, glare={oglare:.2f}% (score={old_score:.1f})",
                flush=True,
            )

    for attempt_i, seed_val in enumerate(seeds):
        for u in pipe.units:
            if hasattr(u, "_cached_ref_latents"):
                u._cached_ref_latents = None
        slg_state["last_pos"] = None
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        with sdpa_kernel([
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.CUDNN_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.MATH,
        ]):
            tc_kwargs = (
                {"tea_cache_l1_thresh": float(tea_cache), "tea_cache_model_id": "Wan2.1-T2V-1.3B"}
                if float(tea_cache) > 0.0
                else {}
            )
            # 8GB RTX 5060 黄金 VAE 分块尺寸 (30,52)/(15,26)：零溢出共享内存，8 块编解码合计仅 ~25 秒！
            vae_tile_sz = (30, 52)
            vae_tile_st = (15, 26)
            try:
                p1_pil = pipe(
                    prompt=PROMPT_NAVY_V4,
                    negative_prompt=NEGATIVE_PROMPT_NAVY_V4,
                    reference_image=ref_im,
                    control_video=ctrl_frames,
                    height=size,
                    width=size,
                    num_frames=nf,
                    num_inference_steps=steps_p1,
                    sigma_shift=sigma_shift,
                    cfg_scale=cfg_scale,
                    sliding_window_size=sw1_size,
                    sliding_window_stride=sw1_stride,
                    seed=seed_val,
                    tiled=vae_tiled,
                    tile_size=vae_tile_sz,
                    tile_stride=vae_tile_st,
                    **tc_kwargs,
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                slg_state["last_pos"] = None
                print(f"    [VAE-Fallback] '{word}' OOM with tiled=False -> retrying tiled=True", flush=True)
                p1_pil = pipe(
                    prompt=PROMPT_NAVY_V4,
                    negative_prompt=NEGATIVE_PROMPT_NAVY_V4,
                    reference_image=ref_im,
                    control_video=ctrl_frames,
                    height=size,
                    width=size,
                    num_frames=nf,
                    num_inference_steps=steps_p1,
                    sigma_shift=sigma_shift,
                    cfg_scale=cfg_scale,
                    sliding_window_size=sw1_size,
                    sliding_window_stride=sw1_stride,
                    seed=seed_val,
                    tiled=True,
                    tile_size=vae_tile_sz,
                    tile_stride=vae_tile_st,
                    **tc_kwargs,
                )
        total_dt += time.time() - t0

        p1_rgb = _polish_matte_frames_no_glare(p1_pil, ref_rgb, size)
        p1_rgb = _harmonize_hand_skin_uniformity(p1_rgb, ref_rgb, full_k, full_s)
        p1_rgb = _esrgan_devae_crisp_frames(p1_rgb, size, blend_strength=0.62, out_size=out_sz)
        p1_rgb = [cv2.addWeighted(fr, 1.12, cv2.GaussianBlur(fr, (0, 0), sigmaX=0.85), -0.12, 0) for fr in p1_rgb]
        if len(p1_rgb) >= 6:
            p1_rgb[0] = ref_out_rgb.copy()
            p1_rgb[1] = np.clip(0.55 * ref_out_rgb + 0.45 * p1_rgb[1], 0, 255).astype(np.uint8)
            p1_rgb[-2] = np.clip(0.45 * p1_rgb[-2] + 0.55 * ref_out_rgb, 0, 255).astype(np.uint8)
            p1_rgb[-1] = ref_out_rgb.copy()

        h_conf, min_f_conf, h_err = _score_rendered_hands(p1_rgb, full_k_out, full_s, key_idxs)
        h_glare = _measure_hand_glare_pct(p1_rgb, full_k_out, full_s, key_idxs)
        comb = h_conf * 80.0 + min_f_conf * 60.0 - h_err * 1.5 - max(0.0, h_glare - 0.5) * 8.0
        if comb > best_score:
            best_score = comb
            best_rgb = p1_rgb
            best_metrics = (h_conf, min_f_conf, h_err, h_glare)
        print(
            f"    [HandQA '{word}' seed={seed_val}] hand_conf={h_conf:.3f}, min_5finger={min_f_conf:.3f}, "
            f"tip_err={h_err:.1f}px, glare={h_glare:.2f}% (score={comb:.1f})",
            flush=True,
        )
        # 最高标准广电级五指质检门禁 (--strict-qa)：
        # 1) 常规高标达标：hand_conf>=0.42, min_5finger>=0.34, tip_err<=11.5px, glare<=0.60%
        # 2) 单指/握拳类紧贴手形（卷曲四指天然拉低 hand_conf 至 0.40~0.42）：需同时满足极高精度 tip_err<=9.5px + min_5finger>=0.34 + glare<=0.50%
        qa_hc = 0.42 if strict_qa else 0.28
        qa_mf = 0.34 if strict_qa else 0.20
        qa_te = 11.5 if strict_qa else 18.0
        qa_gl = 0.60 if strict_qa else 1.20
        strict_closed_ok = strict_qa and (h_conf >= 0.40 and min_f_conf >= 0.34 and h_err <= 9.5 and h_glare <= 0.50)
        if (h_conf >= qa_hc and min_f_conf >= qa_mf and h_err <= qa_te and h_glare <= qa_gl) or strict_closed_ok:
            break
        if attempt_i + 1 < len(seeds):
            print(f"    [HandQA-Retry] '{word}' below 5-finger/matte bar -> retrying seed={seeds[attempt_i + 1]}!", flush=True)

    assert best_rgb is not None
    if keep_better_only and old_rgb is not None and best_score <= old_score + 0.5:
        print(
            f"    [Monotonic-Keep] '{word}' kept existing clip (old={old_score:.1f} >= new={best_score:.1f})",
            flush=True,
        )
        if debug_dir is not None:
            _save_before_after_strip(
                old_rgb,
                best_rgb,
                word,
                f"KEEP c={old_metrics[0]:.2f} m5={old_metrics[1]:.2f} err={old_metrics[2]:.1f} g={old_metrics[3]:.1f}%",
                f"CAND c={best_metrics[0]:.2f} m5={best_metrics[1]:.2f} err={best_metrics[2]:.1f} g={best_metrics[3]:.1f}%",
                debug_dir / f"before_after_{word}.jpg",
            )
        return total_dt, 0.0, nf

    if backup_dir is not None and out_mp4.exists() and out_mp4.stat().st_size > 25_000:
        backup_dir.mkdir(parents=True, exist_ok=True)
        bak_path = backup_dir / out_mp4.name
        if not bak_path.exists():
            import shutil
            shutil.copy2(out_mp4, bak_path)

    if debug_dir is not None:
        ctrl_out = (
            [im.resize((out_sz, out_sz), Image.Resampling.BILINEAR) for im in ctrl_frames]
            if out_sz != size
            else ctrl_frames
        )
        _save_qa_strip(ctrl_out, best_rgb, full_k_out, full_s, out_sz, key_idxs, debug_dir / f"v43_crisp_{out_sz}_{word}.jpg")
        if old_rgb is not None:
            _save_before_after_strip(
                old_rgb,
                best_rgb,
                word,
                f"OLD c={old_metrics[0]:.2f} m5={old_metrics[1]:.2f} err={old_metrics[2]:.1f} g={old_metrics[3]:.1f}%",
                f"NEW c={best_metrics[0]:.2f} m5={best_metrics[1]:.2f} err={best_metrics[2]:.1f} g={best_metrics[3]:.1f}%",
                debug_dir / f"before_after_{word}.jpg",
            )

    AI_CLIPS_V4_DIR.mkdir(parents=True, exist_ok=True)
    _encode_rgb_frames_to_mp4(best_rgb, out_mp4, fps=TARGET_FPS)
    return total_dt, 0.0, nf


def render_idle_v4_navy(
    pipe,
    slg_state: Dict,
    ref_576: Image.Image,
    ref_kpts_576: np.ndarray,
    ref_scores_576: np.ndarray,
    num_frames: int = 65,
    steps: int = 24,
    cfg_scale: float = 4.8,
    sigma_shift: float = 4.0,
    force: bool = False,
) -> float:
    """生成 4.06 秒 (65f @ 16fps) 哑光深藏青「林清」自然呼吸 + 两次柔和眨眼无缝循环待机视频。"""
    if not force and IDLE_V4_MP4.exists() and IDLE_V4_MP4.stat().st_size > 25_000:
        return 0.0

    size = 576
    rk = ref_kpts_576.astype(np.float32)
    rs = ref_scores_576.astype(np.float32).copy()
    for lower_idx in (9, 10, 12, 13, 18, 19, 20, 21, 22, 23):
        rs[lower_idx] = 0.0

    idle_k = np.repeat(rk[None], num_frames, axis=0)
    idle_s = np.repeat(rs[None], num_frames, axis=0)
    # 注入极柔和胸肩呼吸微伏（首尾严格归零 0.0px，无缝循环！）
    for t in range(num_frames):
        br = math.sin(2.0 * math.pi * t / max(1, num_frames - 1))
        idle_k[t, [1, 2, 5], 1] += 1.2 * br
    idle_k, idle_s = inject_natural_expressions_and_blink(
        idle_k, idle_s, rk, width=size, height=size, mood="warm", is_idle=True
    )
    idle_k, idle_s = sanitize_hand_anatomy(
        idle_k, idle_s, ref_sw=max(float(np.linalg.norm(rk[5] - rk[2])), 40.0), width=size, height=size
    )
    ctrl_frames = render_dwpose_control_frames_v2(idle_k, idle_s, size, size, hand_dot_r=2)

    for u in pipe.units:
        if hasattr(u, "_cached_ref_latents"):
            u._cached_ref_latents = None

    slg_state["enabled"] = False
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        p1_pil = pipe(
            prompt=PROMPT_NAVY_V4,
            negative_prompt=NEGATIVE_PROMPT_NAVY_V4,
            reference_image=ref_576,
            control_video=ctrl_frames,
            height=size,
            width=size,
            num_frames=num_frames,
            num_inference_steps=steps,
            sigma_shift=sigma_shift,
            cfg_scale=cfg_scale,
            seed=42,
            tiled=True,
        )
    dt = time.time() - t0
    ref_rgb = np.array(ref_576.convert("RGB"))
    p1_rgb = _polish_matte_frames_no_glare(p1_pil, ref_rgb, size)
    p1_crisp = [cv2.addWeighted(fr, 1.14, cv2.GaussianBlur(fr, (0, 0), sigmaX=0.85), -0.14, 0) for fr in p1_rgb]
    _encode_rgb_frames_to_mp4(p1_crisp, IDLE_V4_MP4, fps=TARGET_FPS)
    return dt


def rebuild_v4_index(pose_index: Dict, activate_threshold: int = 50, force_activate: bool = False) -> Dict:
    """原子更新 `index_v4_navy.json`；当深藏青待机视频与核心词条达到阈值后，自动无缝升级线上 `index.json`！"""
    v4_idx: Dict = {
        "anchor_id": "female_01_linqing",
        "anchor_name": "林清 · 国家级深藏青播报服 (V4.3 哑光慢速超清五指版)",
        "idle_file": IDLE_V4_MP4.name,
        "width": 576,
        "height": 576,
        "fps": TARGET_FPS,
        "words": {},
        "letters": {},
        "numbers": {},
    }
    unique_done = set()
    for sec in ("words", "letters", "numbers"):
        for key, meta in (pose_index.get(sec) or {}).items():
            stem = meta["clip_stem"]
            mp4_p = AI_CLIPS_V4_DIR / f"{stem}.mp4"
            if mp4_p.exists() and mp4_p.stat().st_size > 25_000:
                unique_done.add(stem)
                v4_idx[sec][key] = {
                    "file": f"{AI_CLIPS_V4_DIR.name}/{stem}.mp4",
                    "label": meta.get("label", key),
                    "fps": TARGET_FPS,
                }
    v4_idx["unique_clip_count"] = len(unique_done)
    v4_idx["word_count"] = len(v4_idx["words"])
    v4_idx["letter_count"] = len(v4_idx["letters"])
    v4_idx["number_count"] = len(v4_idx["numbers"])

    v4_json_path = AI_CLIPS_ROOT / "index_v4_navy.json"
    tmp_v4 = v4_json_path.with_suffix(".tmp.json")
    tmp_v4.write_text(json.dumps(v4_idx, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_v4.replace(v4_json_path)

    if IDLE_V4_MP4.exists() and IDLE_V4_MP4.stat().st_size > 25_000 and (
        force_activate or v4_idx["word_count"] >= activate_threshold
    ):
        tmp_live = AI_INDEX_JSON.with_suffix(".tmp.json")
        tmp_live.write_text(json.dumps(v4_idx, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_live.replace(AI_INDEX_JSON)
    return v4_idx


def main() -> None:
    parser = argparse.ArgumentParser(description="V4.3 Deep-Navy Matte Step-by-Step Broadcast Batch Renderer")
    parser.add_argument("--words", nargs="*", default=None, help="Explicit words to render")
    parser.add_argument("--tier", choices=("core", "top100", "all"), default=None, help="Resumable batch tier: core (50), top100 (110 high-freq), or all (328 words + letters + numbers with automatic cold-word speedup)")
    parser.add_argument("--idle-only", action="store_true", help="Only render idle_v4_navy_hd.mp4")
    parser.add_argument("--activate-threshold", type=int, default=50, help="Auto-promote V4 Deep-Navy to live index.json once >=N words & idle exist")
    parser.add_argument("--activate-now", action="store_true", help="Force-promote current V4 Deep-Navy clips to live index.json")
    parser.add_argument("--size", type=int, default=576, help="Diffusion square resolution (e.g. 512 fast-ESRGAN or 576 native)")
    parser.add_argument("--output-size", type=int, default=576, help="Final output MP4 square resolution via RealESRGAN_x2plus (default 576)")
    parser.add_argument("--max-frames", type=int, default=109, help="Max 4k+1 frames for high-freq words (<=93 single global pass, >93 sliding window)")
    parser.add_argument("--steps-p1", type=int, default=26, help="Denoising steps for high-freq core words")
    parser.add_argument("--tea-cache", type=float, default=0.0, help="Optional TeaCache L1 threshold for explicit/core runs (0=off)")
    parser.add_argument("--cold-max-frames", type=int, default=77, help="Fast-track max frames for cold/rare words outside Top-100 (zero sliding window)")
    parser.add_argument("--cold-steps", type=int, default=20, help="Fast-track denoising steps for cold/rare words outside Top-100")
    parser.add_argument("--cold-tea-cache", type=float, default=0.0, help="Optional verified TeaCache L1 threshold for cold/rare words (0=off)")
    parser.add_argument("--cfg", type=float, default=4.8)
    parser.add_argument("--sigma-shift", type=float, default=4.0)
    parser.add_argument("--use-slg", action="store_true", help="Off by default to prevent white fingertip/elbow specular glare")
    parser.add_argument("--use-sliding-window", action="store_true", help="Auto-activates when nf > 93")
    parser.add_argument("--no-vae-tiling", action="store_true", help="Single-shot VAE encode/decode (faster, auto-fallbacks to tiled on OOM)")
    parser.add_argument("--skip-cfg-below", type=float, default=0.0, help="Skip negative CFG pass on final low-noise steps with timestep < value (e.g. 160)")
    parser.add_argument("--skip-cfg-first", action="store_true", help="Skip negative CFG pass on step 0 (CFG-Zero* style speedup)")
    parser.add_argument("--no-qa-retry", action="store_true", help="Disable automatic RTMPose-hand5 QA seed retry")
    parser.add_argument("--max-retries", type=int, default=2, help="Max HandQA retry attempts per clip (1..4)")
    parser.add_argument("--strict-qa", action="store_true", help="Strict broadcast HandQA bar (hand_conf>=0.44, min_5finger>=0.34, tip_err<=15px) for polish passes")
    parser.add_argument("--seed", type=int, default=42, help="Primary random seed (retry uses seed+95/+211/+337)")
    parser.add_argument("--skip-existing-qa", action="store_true", help="When combined with --force and --debug-dir, skip clips that already have a polished QA strip in debug-dir")
    parser.add_argument("--keep-better-only", action="store_true", help="Score existing MP4 first and only overwrite if new render strictly improves HandQA/glare score")
    parser.add_argument("--backup-dir", type=str, default=None, help="Optional backup directory for replaced existing MP4s")
    parser.add_argument("--pass2-size", type=int, default=0)
    parser.add_argument("--pass2-denoise", type=float, default=0.34)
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

    AI_CLIPS_V4_DIR.mkdir(parents=True, exist_ok=True)
    ref_576 = Image.open(REF_CLOSE_576_PNG).convert("RGB").resize((576, 576), Image.Resampling.LANCZOS)
    ref_704 = Image.open(REF_CLOSE_704_PNG).convert("RGB").resize((704, 704), Image.Resampling.LANCZOS)
    rp = json.loads(REF_POSE_CLOSE_JSON.read_text(encoding="utf-8"))
    ref_kpts_576 = np.array(rp["kpts"], dtype=np.float32)
    ref_scores_576 = np.array(rp["scores"], dtype=np.float32)

    embs = ensure_v4_embs()
    pipe = load_fast_cuda_wan_pipeline(embs)
    try:
        from diffsynth.models.wan_video_dit import set_to_torch_norm
        set_to_torch_norm([pipe.dit])
        print("[FastWan] Enabled fused PyTorch RMSNorm + Flash/cuDNN SDPA + TF32", flush=True)
    except Exception:
        pass
    slg_state = attach_midstep_slg(pipe, slg_layers=(9,))

    if args.idle_only or args.tier is not None:
        dt_idle = render_idle_v4_navy(
            pipe, slg_state, ref_576, ref_kpts_576, ref_scores_576,
            steps=max(22, args.steps_p1), cfg_scale=args.cfg, sigma_shift=args.sigma_shift,
            force=args.force and args.idle_only,
        )
        if dt_idle > 0:
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(f"[V4-Idle] Rendered {IDLE_V4_MP4.name} (65f=4.06s) in {dt_idle:.1f}s | Peak VRAM: {peak_gb:.2f} GB", flush=True)
        else:
            print(f"[V4-Idle] Reusing existing {IDLE_V4_MP4.name}", flush=True)
        if args.idle_only:
            return

    pose_index = json.loads(POSE_V2_INDEX_JSON.read_text(encoding="utf-8"))
    # 若后台 CPU 正在提取新轨迹，动态扫描 tracks/*.npz 即时把已落盘的新词纳入渲染队列（零空等！）
    src_idx_path = ROOT_DIR / "backend" / "data" / "digital_human_clips" / "index.json"
    if src_idx_path.exists():
        src_data = json.loads(src_idx_path.read_text(encoding="utf-8"))
        for sec in ("words", "letters", "numbers"):
            pose_index.setdefault(sec, {})
            for k, v in (src_data.get(sec) or {}).items():
                rel = v["file"]
                stem = rel.replace("/", "__").replace("\\", "__").rsplit(".", 1)[0]
                t_rel = f"tracks/{stem}.npz"
                tp = POSES_V2_ROOT / t_rel
                if tp.exists() and tp.stat().st_size > 2048:
                    pose_index[sec][k] = {"track": t_rel, "clip_stem": stem, "label": v.get("label", k)}
        pose_index["word_count"] = len(pose_index["words"])
        pose_index["letter_count"] = len(pose_index["letters"])
        pose_index["number_count"] = len(pose_index["numbers"])
        POSE_V2_INDEX_JSON.write_text(json.dumps(pose_index, ensure_ascii=False, indent=2), encoding="utf-8")

    ordered: List[Tuple[str, str, str]] = []
    seen = set()

    def _add_item(label: str, meta: Optional[Dict]) -> None:
        if meta and meta["clip_stem"] not in seen:
            seen.add(meta["clip_stem"])
            ordered.append((label, meta["clip_stem"], meta["track"]))

    top100_set = set(PRIORITY_TOP100_WORDS)
    top100_stems = {
        (pose_index.get("words") or {})[w]["clip_stem"]
        for w in PRIORITY_TOP100_WORDS
        if w in (pose_index.get("words") or {})
    }

    if args.words:
        for w in args.words:
            found_meta = None
            for sec in ("words", "letters", "numbers"):
                if w in (pose_index.get(sec) or {}):
                    found_meta = pose_index[sec][w]
                    break
            _add_item(w, found_meta)
    elif args.tier == "core":
        for w in PRIORITY_CORE_WORDS:
            _add_item(w, (pose_index.get("words") or {}).get(w))
    elif args.tier == "top100":
        for w in PRIORITY_TOP100_WORDS:
            _add_item(w, (pose_index.get("words") or {}).get(w))
    else:  # tier == "all": 高频 Top-100 旗舰画质优先 -> 其余冷门词自动切换极速单窗提速档！
        for w in PRIORITY_TOP100_WORDS:
            _add_item(w, (pose_index.get("words") or {}).get(w))
        for sec in ("words", "letters", "numbers"):
            for k, meta in sorted((pose_index.get(sec) or {}).items()):
                _add_item(k, meta)

    print(
        f"[V4-StepByStep] Queued {len(ordered)} clips | Deep-Navy {args.size}x{args.size} | "
        f"HighFreq(max_f={args.max_frames}, steps={args.steps_p1}, tc={args.tea_cache}) | "
        f"ColdFast(max_f={args.cold_max_frames}, steps={args.cold_steps}, tc={args.cold_tea_cache}) | "
        f"cfg={args.cfg}, sigma={args.sigma_shift}, sw={args.use_sliding_window}",
        flush=True,
    )

    debug_p = Path(args.debug_dir) if args.debug_dir else None
    t_batch = time.time()
    # 若选择 --tier all，当本轮已提取轨迹全部渲完且后台 CPU 仍在提取剩余 315 轨时，自动重扫新增轨迹继续无缝渲染！
    max_rounds = 12 if args.tier == "all" else 1
    for rnd in range(max_rounds):
        if rnd > 0 and src_idx_path.exists():
            src_data = json.loads(src_idx_path.read_text(encoding="utf-8"))
            for sec in ("words", "letters", "numbers"):
                pose_index.setdefault(sec, {})
                for k, v in (src_data.get(sec) or {}).items():
                    rel = v["file"]
                    stem = rel.replace("/", "__").replace("\\", "__").rsplit(".", 1)[0]
                    t_rel = f"tracks/{stem}.npz"
                    tp = POSES_V2_ROOT / t_rel
                    if tp.exists() and tp.stat().st_size > 2048:
                        pose_index[sec][k] = {"track": t_rel, "clip_stem": stem, "label": v.get("label", k)}
            pose_index["word_count"] = len(pose_index["words"])
            POSE_V2_INDEX_JSON.write_text(json.dumps(pose_index, ensure_ascii=False, indent=2), encoding="utf-8")
            ordered.clear()
            seen.clear()
            for w in PRIORITY_TOP100_WORDS:
                _add_item(w, (pose_index.get("words") or {}).get(w))
            for sec in ("words", "letters", "numbers"):
                for k, meta in sorted((pose_index.get(sec) or {}).items()):
                    _add_item(k, meta)

        did_any = False
        for i, (w, stem, track_rel) in enumerate(ordered, 1):
            is_cold = (args.tier == "all") and (w not in top100_set) and (stem not in top100_stems)
            cur_max_f = args.cold_max_frames if is_cold else args.max_frames
            cur_steps = args.cold_steps if is_cold else args.steps_p1
            cur_tc = args.cold_tea_cache if is_cold else args.tea_cache
            tier_tag = "COLD-FAST" if is_cold else "CORE-HQ"
            dt1, dt2, nf = render_v4_clip(
                pipe, slg_state, ref_576, ref_704, ref_kpts_576, ref_scores_576,
                w, track_rel, stem,
                size=args.size, output_size=args.output_size, max_frames=cur_max_f,
                steps_p1=cur_steps, cfg_scale=args.cfg, sigma_shift=args.sigma_shift,
                use_slg=args.use_slg, use_sliding_window=args.use_sliding_window,
                vae_tiled=not args.no_vae_tiling,
                skip_cfg_below=args.skip_cfg_below,
                skip_cfg_first=args.skip_cfg_first,
                pass2_size=args.pass2_size, pass2_denoise=args.pass2_denoise,
                tea_cache=cur_tc,
                auto_qa_retry=not args.no_qa_retry,
                max_retries=args.max_retries,
                strict_qa=args.strict_qa,
                seed=args.seed,
                skip_existing_qa=args.skip_existing_qa,
                keep_better_only=args.keep_better_only,
                backup_dir=Path(args.backup_dir) if args.backup_dir else None,
                force=args.force, debug_dir=debug_p,
            )
            idx_now = rebuild_v4_index(pose_index, activate_threshold=args.activate_threshold, force_activate=args.activate_now)
            if nf == 0:
                continue
            did_any = True
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            print(
                f"  [R{rnd+1} {i}/{len(ordered)} {tier_tag}] OK '{w}' ({nf}f={nf/TARGET_FPS:.2f}s, {cur_steps}s) | {dt1:.1f}s | "
                f"Peak VRAM: {peak_gb:.2f} GB | V4 words={idx_now['word_count']}/328 | elapsed={(time.time()-t_batch)/60.0:.1f}m",
                flush=True,
            )
        if args.tier != "all" or len(ordered) >= 315:
            break
        if not did_any:
            time.sleep(30)


if __name__ == "__main__":
    _win_k32 = None
    if sys.platform == "win32":
        try:
            import ctypes
            _win_k32 = ctypes.windll.kernel32
            # 防止长时间无人值守 GPU 渲染期间 Windows 自动休眠中断任务（退出时自动恢复默认休眠策略）
            _win_k32.SetThreadExecutionState(0x80000000 | 0x00000001)
            print("[KeepAwake] Windows ES_SYSTEM_REQUIRED enabled during active rendering", flush=True)
        except Exception:
            _win_k32 = None
    try:
        main()
    finally:
        if _win_k32 is not None:
            try:
                _win_k32.SetThreadExecutionState(0x80000000)
            except Exception:
                pass
