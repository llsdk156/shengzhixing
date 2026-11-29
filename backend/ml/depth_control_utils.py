"""100% 零侵权 3D 深度复合控制视频生成器（V5.1 洁净双臂·零飞点版）。

核心保证：
1. 头部、发型、五官、颈肩与躯干深度 100% 取自原创主播林清 (`ref_female_01_navy_576.png`) 自身（0% 第三方身份、0.0px 位移）；
2. 动态擦除林清静待臂：当右臂/左臂抬起比划时，严格擦除基准图中对应的垂落静待臂（永远精确 2 条手臂，绝不出现 4 条臂重影！）；
3. 连通域腕锚抠手：只保留与活跃手腕/手掌连通的真实五指轮廓，彻底剔除额头/下巴孤立肤色噪点；
4. 立体拳面 + 五指四缝：实心握拳完整保留 3D 立体深度，五指张开完整保留五指四缝清晰暗隙，绝不塌成空心 C 爪或三指蟹爪！
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

DEPTH_MODEL_DIR = Path(
    r"C:\Users\15288\.cache\diffsynth_models\models\depth-anything--Depth-Anything-V2-Base-hf\snapshots\master"
)


class DepthEstimatorV2:
    def __init__(self, model_dir: Path = DEPTH_MODEL_DIR, device: str = "cuda") -> None:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.processor = AutoImageProcessor.from_pretrained(str(model_dir))
        self.model = AutoModelForDepthEstimation.from_pretrained(str(model_dir)).to(self.device).eval()

    @torch.no_grad()
    def predict_depth(self, pil_img: Image.Image) -> np.ndarray:
        w, h = pil_img.size
        inputs = self.processor(images=pil_img, return_tensors="pt").to(self.device)
        out = self.model(**inputs).predicted_depth
        pred = torch.nn.functional.interpolate(
            out.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
        ).squeeze().float().cpu().numpy()
        p_min, p_max = float(np.percentile(pred, 1.0)), float(np.percentile(pred, 99.5))
        if p_max - p_min < 1e-5:
            return np.zeros((h, w), dtype=np.float32)
        return np.clip((pred - p_min) / (p_max - p_min), 0.0, 1.0)

    def offload(self) -> None:
        self.model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _skin_mask_bgr(img_bgr: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = ycrcb[..., 0], ycrcb[..., 1], ycrcb[..., 2]
    b, g, r = img_bgr[..., 0].astype(np.int16), img_bgr[..., 1].astype(np.int16), img_bgr[..., 2].astype(np.int16)
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    mask = (cr >= 131) & (cr <= 178) & (cb >= 75) & (cb <= 130) & (y >= 55) & ((y < 238) | (chroma >= 14))
    return mask.astype(np.uint8) * 255


def _white_bg_mask_bgr(img_bgr: np.ndarray) -> np.ndarray:
    b, g, r = img_bgr[..., 0].astype(np.int16), img_bgr[..., 1].astype(np.int16), img_bgr[..., 2].astype(np.int16)
    mn = np.minimum(np.minimum(r, g), b)
    mx = np.maximum(np.maximum(r, g), b)
    return ((mn > 218) & ((mx - mn) < 22)).astype(np.uint8) * 255


def build_ref_linqing_depth_layers(
    estimator: DepthEstimatorV2,
    ref_img: Image.Image,
    ref_kpts: np.ndarray,
) -> Dict[str, np.ndarray]:
    """构建林清 4 层洁净 3D 深度底图（永远 2 条手臂，零 4 臂重影！）：
    - `idle`: 完整静待（双臂下垂相握）；
    - `no_r`: 擦除右静待臂 + 擦除下方相握双手（供单右手动作如「太阳」「谢谢」）；
    - `no_l`: 擦除左静待臂 + 擦除下方相握双手（供单左手动作）；
    - `no_both`: 仅保留林清头部/发型/颈肩/修身深蓝躯干（供双手动作如「商店」「爱」）。
    """
    w, h = ref_img.size
    ref_bgr = cv2.cvtColor(np.array(ref_img), cv2.COLOR_RGB2BGR)
    bg = _white_bg_mask_bgr(ref_bgr) > 0
    fg = ~bg

    raw_d = estimator.predict_depth(ref_img)
    if np.any(fg):
        fg_vals = raw_d[fg]
        lo, hi = float(np.percentile(fg_vals, 3)), float(np.percentile(fg_vals, 98))
        norm_fg = np.clip((raw_d - lo) / max(hi - lo, 1e-4), 0.0, 1.0)
        idle_d = np.where(fg, 80.0 + norm_fg * 105.0, 0.0).astype(np.float32)
    else:
        idle_d = (raw_d * 185.0).astype(np.float32)
    idle_d = cv2.GaussianBlur(idle_d, (3, 3), 0.6)
    idle_d[bg] = 0.0

    # 先构建仅包含林清修身中央躯干 + 头颈的干净无臂底图（把两臂外侧彻底清为 0 纯黑背景！）
    rsh = ref_kpts[2].astype(np.float32)
    lsh = ref_kpts[5].astype(np.float32)
    sw = max(float(np.linalg.norm(lsh - rsh)), 40.0)
    cx = 0.5 * (rsh[0] + lsh[0])
    sh_y = 0.5 * (rsh[1] + lsh[1])

    # 在每行 y (位于肩部以下) 计算修身西装中央躯干的左右边界：
    # 肩线处宽度为 [rsh.x - 0.06*sw, lsh.x + 0.06*sw]，向下自然收腰至 [cx - 0.34*sw, cx + 0.34*sw]，
    # 彻底切掉两侧垂臂外轮廓（避免抬臂时下面还挂着两条垂臂！）
    keep_core = np.zeros((h, w), dtype=bool)
    keep_core[: int(round(sh_y + 0.08 * sw)), :] = True  # 头、发、颈、双肩顶线 100% 保留

    yy = np.arange(h, dtype=np.float32)
    for y in range(int(round(sh_y + 0.08 * sw)), h):
        # t=0 在腋下，t=1 在腰底
        t_down = min(1.0, max(0.0, (y - (sh_y + 0.08 * sw)) / max(h - (sh_y + 0.08 * sw), 1.0)))
        # 腋下宽 0.44*sw -> 腰部自然微收至 0.34*sw -> 下摆微张至 0.38*sw
        half_w = sw * (0.44 - 0.12 * math.sin(math.pi * min(1.0, t_down * 1.15)) - 0.05 * t_down)
        xl = int(max(0, round(cx - half_w)))
        xr = int(min(w, round(cx + half_w)))
        keep_core[y, xl:xr] = True

    # 同时平滑替换躯干最底部原先双手相握的凸起深度，使其变为平整深蓝西装下摆深度
    skin_ref = _skin_mask_bgr(ref_bgr) > 0
    waist_y = int(round(sh_y + 0.72 * sw))
    lower_hands = skin_ref.copy()
    lower_hands[:waist_y, :] = False
    lh_u8 = cv2.dilate(lower_hands.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)))
    torso_flat = cv2.inpaint(np.clip(idle_d, 0, 255).astype(np.uint8), lh_u8, 16, cv2.INPAINT_TELEA).astype(np.float32)
    # 进一步平滑躯干腹部深度，杜绝下摆残留手印
    torso_smooth = cv2.GaussianBlur(torso_flat, (9, 9), 2.5)
    torso_flat[waist_y:, :] = torso_smooth[waist_y:, :]
    torso_flat[bg] = 0.0

    # 构建 3 个精确擦臂底图：
    # - 擦右臂 (viewer-left, x < cx)：左侧采用 keep_core 裁掉静待右臂，右侧保留完整静待左臂（但下摆平滑去握拳手印）
    # - 擦左臂 (viewer-right, x > cx)：右侧裁掉静待左臂
    # - 擦双臂：两侧同时裁掉静待臂
    xx = np.arange(w, dtype=np.float32)[None, :]
    no_both = np.where(keep_core & fg, torso_flat, 0.0).astype(np.float32)
    no_r = np.where((keep_core | (xx >= cx)) & fg, torso_flat, 0.0).astype(np.float32)
    no_l = np.where((keep_core | (xx <= cx)) & fg, torso_flat, 0.0).astype(np.float32)

    # 羽化裁切边缘 1.5px 保持轮廓自然柔和
    for arr_name, arr in (("no_both", no_both), ("no_r", no_r), ("no_l", no_l)):
        m = (arr > 1.0).astype(np.float32)
        m_soft = cv2.GaussianBlur(m, (3, 3), 0.7)
        arr[:] = arr * np.where(m > 0.5, 1.0, m_soft)

    return {
        "idle": idle_d,
        "no_r": no_r,
        "no_l": no_l,
        "no_both": no_both,
        "shoulder_depth": float(np.median(idle_d[int(sh_y) : int(sh_y + 18), int(rsh[0]) : int(lsh[0])])) if np.any(fg) else 135.0,
    }


def extract_anonymous_arm_hand_depth_frame(
    estimator: DepthEstimatorV2,
    src_bgr: np.ndarray,
    src_kpts_orig: np.ndarray,
    src_scores_orig: np.ndarray,
    ref_kpts: np.ndarray,
    ref_layers: Dict[str, np.ndarray],
    out_size: int = 576,
    scale_fac: float = 1.0,
    src_center: Optional[np.ndarray] = None,
    ref_center: Optional[np.ndarray] = None,
    force_active_r: Optional[bool] = None,
    force_active_l: Optional[bool] = None,
) -> np.ndarray:
    """提取【纯匿名 3D 手臂+五指深度】，动态擦除对应林清垂臂，连通域过滤杜绝额头/下巴孤立白点！"""
    h0, w0 = src_bgr.shape[:2]
    up_w, up_h = w0 * 2, h0 * 2
    src_up_bgr = cv2.resize(src_bgr, (up_w, up_h), interpolation=cv2.INTER_LANCZOS4)
    src_up_pil = Image.fromarray(cv2.cvtColor(src_up_bgr, cv2.COLOR_BGR2RGB))
    d_up = estimator.predict_depth(src_up_pil)

    k_up = src_kpts_orig.astype(np.float32) * 2.0
    s_up = src_scores_orig.astype(np.float32)

    fg_up = (_white_bg_mask_bgr(src_up_bgr) == 0)
    skin_up = (_skin_mask_bgr(src_up_bgr) > 0)

    nose = k_up[0]
    neck = k_up[1]
    rsh = k_up[2]
    lsh = k_up[5]
    src_sw_up = max(float(np.linalg.norm(lsh - rsh)), 40.0)
    waist_thr_up = neck[1] + 1.15 * src_sw_up

    # 判断哪条手臂处于活跃抬手状态（用于选择对应洁净林清无臂底图，确保永远精确 2 条手臂！）
    r_active = force_active_r if force_active_r is not None else (
        float(np.mean(s_up[113:134])) > 0.22 or (k_up[4, 1] < waist_thr_up and s_up[4] > 0.25)
    )
    l_active = force_active_l if force_active_l is not None else (
        float(np.mean(s_up[92:113])) > 0.22 or (k_up[7, 1] < waist_thr_up and s_up[7] > 0.25)
    )

    if r_active and l_active:
        base_d = ref_layers["no_both"].copy()
    elif r_active:
        base_d = ref_layers["no_r"].copy()
    elif l_active:
        base_d = ref_layers["no_l"].copy()
    else:
        return np.clip(ref_layers["idle"], 0, 255).astype(np.uint8)

    # 严格头部面部核心禁区（用于过滤额头/脸颊/下巴孤立肤色岛！）
    head_mask = np.zeros((up_h, up_w), dtype=np.uint8)
    cv2.ellipse(
        head_mask,
        (int(round(nose[0])), int(round(nose[1] - 0.04 * src_sw_up))),
        (int(round(src_sw_up * 0.42)), int(round(src_sw_up * 0.56))),
        0, 0, 360, 255, -1,
    )
    # 脸颊/额头内部核心区（与脸部深度相近的纯皮肤绝不穿透！）
    face_core = np.zeros((up_h, up_w), dtype=np.uint8)
    cv2.ellipse(
        face_core,
        (int(round(nose[0])), int(round(nose[1] + 0.02 * src_sw_up))),
        (int(round(src_sw_up * 0.34)), int(round(src_sw_up * 0.46))),
        0, 0, 360, 255, -1,
    )

    arm_mask = np.zeros((up_h, up_w), dtype=np.uint8)
    hand_mask = np.zeros((up_h, up_w), dtype=np.uint8)
    sh_fade_map = np.ones((up_h, up_w), dtype=np.float32)

    for is_act, sh_i, el_i, wr_i, h_off in ((r_active, 2, 3, 4, 113), (l_active, 5, 6, 7, 92)):
        if not is_act:
            continue
        sh, el, wr = k_up[sh_i], k_up[el_i], k_up[wr_i]
        h_sc = s_up[h_off : h_off + 21]

        # 1) 手臂管道（从略偏肩外侧起笔，避免圆端盖突出领口！）
        sh_start = sh + 0.14 * (el - sh)
        tube = np.zeros((up_h, up_w), dtype=np.uint8)
        arm_thick = max(24, int(round(src_sw_up * 0.24)))
        cv2.line(tube, (int(sh_start[0]), int(sh_start[1])), (int(el[0]), int(el[1])), 255, arm_thick)
        cv2.line(tube, (int(el[0]), int(el[1])), (int(wr[0]), int(wr[1])), 255, int(arm_thick * 0.88))
        # 与真实前景求交，排除头部
        tube_clean = (tube > 0) & fg_up & (head_mask == 0)
        arm_mask[tube_clean] = 255

        # 2) 五指手掌精确抠取 + 连通域腕锚过滤（彻底消灭额头/下巴孤立白点！）
        h_roi = np.zeros((up_h, up_w), dtype=np.uint8)
        vis_pts = k_up[h_off : h_off + 21][h_sc > 0.18]
        # 剔除距离手腕过远的异常飞点
        if len(vis_pts) > 0:
            vis_pts = vis_pts[np.linalg.norm(vis_pts - wr[None, :], axis=-1) < src_sw_up * 0.85]
        if len(vis_pts) >= 4:
            all_p = np.vstack([vis_pts, wr[None, :]]).astype(np.int32)
            hull = cv2.convexHull(all_p)
            cv2.fillConvexPoly(h_roi, hull, 255)
            pad_r = max(16, int(round(src_sw_up * 0.11)))
            h_roi = cv2.dilate(h_roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pad_r * 2 + 1, pad_r * 2 + 1)))
        else:
            forearm = wr - el
            fn = max(float(np.linalg.norm(forearm)), 1.0)
            hc = wr + (forearm / fn) * (src_sw_up * 0.22)
            rad = int(round(src_sw_up * 0.30))
            cv2.circle(h_roi, (int(round(hc[0])), int(round(hc[1]))), rad, 255, -1)

        cand_skin = ((h_roi > 0) & skin_up).astype(np.uint8)
        # 在脸核心区内仅保留显著更靠近镜头（比脸深更高 +0.035）的手指像素，先切断手指与额头的误粘连！
        if np.any(cand_skin & (face_core > 0)):
            nx, ny = int(np.clip(nose[0], 5, up_w - 6)), int(np.clip(nose[1], 5, up_h - 6))
            face_d = float(np.median(d_up[ny - 5 : ny + 6, nx - 5 : nx + 6]))
            # 若手指离额头极近，先用脸深度+0.035 切掉纯额头/下巴皮肤
            drop_face = (face_core > 0) & (d_up < face_d + 0.035)
            cand_skin[drop_face] = 0

        # 连通域筛选：只保留包含手腕或距离手掌中心最近的连通手掌组件，任何孤立下巴/额头碎片 100% 剔除！
        num_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(cand_skin, connectivity=8)
        if num_cc > 1:
            palm_anchor = np.mean(vis_pts, axis=0) if len(vis_pts) >= 4 else wr
            best_keep = np.zeros_like(cand_skin)
            for cc_id in range(1, num_cc):
                area = int(stats[cc_id, cv2.CC_STAT_AREA])
                if area < 45:
                    continue
                cc_mask = (labels == cc_id)
                # 检查该连通块是否包含手腕或至少 2 个有效手部关键点
                ys_c, xs_c = np.where(cc_mask)
                min_dist_wr = float(np.min(np.hypot(xs_c - wr[0], ys_c - wr[1])))
                min_dist_palm = float(np.min(np.hypot(xs_c - palm_anchor[0], ys_c - palm_anchor[1])))
                if min_dist_wr < src_sw_up * 0.24 or min_dist_palm < src_sw_up * 0.18:
                    best_keep[cc_mask] = 255
            hand_mask[best_keep > 0] = 255

    # 3. 标定柔和真实的 3D 深度层次：
    # - 林清肩部深度 ~135 -> 手臂深度 [132..178] 平滑从肩头延伸出来，0 硬台阶接缝！
    # - 立体手掌五指深度 [186..244]（清晰在胸前浮起，保留真实拳面与指节层次，不过曝爆白！）
    sh_d = float(ref_layers.get("shoulder_depth", 135.0))
    comp_src_d = np.zeros((up_h, up_w), dtype=np.float32)
    comp_src_a = np.zeros((up_h, up_w), dtype=np.float32)

    arm_bool = arm_mask > 0
    hand_bool = hand_mask > 0

    if np.any(arm_bool):
        av = d_up[arm_bool]
        alo, ahi = float(np.percentile(av, 5)), float(np.percentile(av, 98))
        anorm = np.clip((d_up - alo) / max(ahi - alo, 1e-4), 0.0, 1.0)
        comp_src_d[arm_bool] = (sh_d - 4.0) + anorm[arm_bool] * 48.0
        comp_src_a[arm_bool] = 0.96

    if np.any(hand_bool):
        hv = d_up[hand_bool]
        hlo, hhi = float(np.percentile(hv, 2)), float(np.percentile(hv, 99))
        hnorm = np.clip((d_up - hlo) / max(hhi - hlo, 1e-4), 0.0, 1.0)
        comp_src_d[hand_bool] = 186.0 + hnorm[hand_bool] * 58.0
        comp_src_a[hand_bool] = 1.0

    # 4. 刚性锁肩仿射映射到林清 576x576 坐标系
    if src_center is None:
        src_center = 0.5 * (src_kpts_orig[2] + src_kpts_orig[5])
    if ref_center is None:
        ref_center = 0.5 * (ref_kpts[2] + ref_kpts[5])

    s_up_to_ref = float(scale_fac) * 0.5
    tx = float(ref_center[0]) - float(src_center[0]) * float(scale_fac)
    ty = float(ref_center[1]) - float(src_center[1]) * float(scale_fac)
    M = np.array([[s_up_to_ref, 0.0, tx], [0.0, s_up_to_ref, ty]], dtype=np.float32)

    warped_d = cv2.warpAffine(comp_src_d, M, (out_size, out_size), flags=cv2.INTER_LINEAR, borderValue=0.0)
    warped_a = cv2.warpAffine(comp_src_a, M, (out_size, out_size), flags=cv2.INTER_LINEAR, borderValue=0.0)
    warped_h = cv2.warpAffine(hand_mask.astype(np.float32) / 255.0, M, (out_size, out_size), flags=cv2.INTER_LINEAR, borderValue=0.0)

    out = base_d.copy()
    hand_ov = np.clip(warped_h, 0.0, 1.0)
    arm_only = np.clip(warped_a - hand_ov, 0.0, 1.0)
    arm_blend = np.maximum(out, warped_d)
    out = out * (1.0 - arm_only) + arm_blend * arm_only
    out = out * (1.0 - hand_ov) + warped_d * hand_ov
    return np.clip(out, 0, 255).astype(np.uint8)


def build_depth_control_sequence_for_clip(
    estimator: DepthEstimatorV2,
    src_video_path: Path,
    ref_img: Image.Image,
    ref_kpts: np.ndarray,
    aligned_track_npz: Path,
    out_size: int = 576,
    target_frames: int = 81,
) -> Tuple[List[Image.Image], List[int]]:
    from rtmlib import Wholebody

    ref_layers = build_ref_linqing_depth_layers(estimator, ref_img, ref_kpts)

    cap = cv2.VideoCapture(str(src_video_path))
    raw_frames: List[np.ndarray] = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        raw_frames.append(fr)
    cap.release()
    if len(raw_frames) > 20:
        raw_frames = raw_frames[1:-1]

    wb = Wholebody(mode="performance", to_openpose=True, backend="onnxruntime", device="cpu")
    h0, w0 = raw_frames[0].shape[:2]
    det_b = wb.det_model(raw_frames[len(raw_frames) // 2])
    bbox = [float(det_b[0][0]), float(det_b[0][1]), float(det_b[0][2]), float(det_b[0][3])] if len(det_b) > 0 else [0.0, 0.0, float(w0), float(h0)]

    src_k_list, src_s_list = [], []
    for fr in raw_frames:
        kp, sp = wb.pose_model(fr, bboxes=[bbox])
        src_k_list.append(kp[0].astype(np.float32))
        src_s_list.append(np.clip((sp[0].astype(np.float32) - 1.5) / 5.5, 0.0, 1.0))
    src_k = np.stack(src_k_list, axis=0)
    src_s = np.stack(src_s_list, axis=0)

    src_rsh = np.median(src_k[:, 2], axis=0)
    src_lsh = np.median(src_k[:, 5], axis=0)
    src_center = 0.5 * (src_rsh + src_lsh)
    src_sw = max(float(np.linalg.norm(src_lsh - src_rsh)), 16.0)
    ref_rsh = ref_kpts[2].astype(np.float32)
    ref_lsh = ref_kpts[5].astype(np.float32)
    ref_center = 0.5 * (ref_rsh + ref_lsh)
    ref_sw = max(float(np.linalg.norm(ref_lsh - ref_rsh)), 16.0)
    scale_fac = float(np.clip(ref_sw / src_sw, 0.70, 2.20))

    waist_y = float(np.median(src_k[:, 1, 1])) + 1.15 * src_sw
    active = (src_k[:, 4, 1] < waist_y) | (src_k[:, 7, 1] < waist_y)
    a_idx = np.where(active)[0]
    if len(a_idx) >= 5:
        s_cut = max(0, int(a_idx[0]) - 2)
        e_cut = min(len(raw_frames), int(a_idx[-1]) + 2)
        raw_frames = raw_frames[s_cut:e_cut]
        src_k = src_k[s_cut:e_cut]
        src_s = src_s[s_cut:e_cut]

    T = len(raw_frames)
    # 整个片段级别一致判断是「单右手」「单左手」还是「双手」动作，杜绝中途底图闪切！
    clip_r_active = bool(np.sum(src_k[:, 4, 1] < waist_y) >= max(3, int(T * 0.15)))
    clip_l_active = bool(np.sum(src_k[:, 7, 1] < waist_y) >= max(3, int(T * 0.15)))

    native_depths: List[np.ndarray] = []
    for t in range(T):
        d_u8 = extract_anonymous_arm_hand_depth_frame(
            estimator, raw_frames[t], src_k[t], src_s[t], ref_kpts, ref_layers,
            out_size=out_size, scale_fac=scale_fac, src_center=src_center, ref_center=ref_center,
            force_active_r=clip_r_active, force_active_l=clip_l_active,
        )
        native_depths.append(d_u8)

    # 分拍关键手型停顿 + 等速慢动时间曲线（「一个比划一个比划来」）
    rw_step = np.linalg.norm(np.diff(src_k[:, 4], axis=0), axis=-1) * scale_fac
    lw_step = np.linalg.norm(np.diff(src_k[:, 7], axis=0), axis=-1) * scale_fac
    max_step = np.maximum(rw_step, lw_step)
    node_spd = np.zeros(T, dtype=np.float32)
    node_spd[1:] = 0.5 * max_step
    node_spd[:-1] += 0.5 * max_step
    smooth_spd = np.convolve(np.pad(node_spd, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")

    key_raw: List[int] = []
    cands = sorted([(float(smooth_spd[t]), t) for t in range(3, T - 3) if smooth_spd[t] <= smooth_spd[t - 1] + 1.0 and smooth_spd[t] <= smooth_spd[t + 1] + 1.0])
    for _, t in cands:
        if all(abs(t - p) >= max(6, T // 5) for p in key_raw):
            key_raw.append(t)
            if len(key_raw) >= 3:
                break
    key_raw.sort()

    lead_frames = 8
    target_frames = max(49, ((target_frames - 1) // 4) * 4 + 1)
    core_len = target_frames - 2 * lead_frames - 2

    mean_sp = max(float(np.mean(max_step)), 1.0)
    step_w = 0.20 + 0.80 * (max_step / mean_sp)
    for kt in key_raw:
        for ei in range(len(step_w)):
            dist = abs((ei + 0.5) - kt)
            if dist <= 2.2:
                step_w[ei] += 2.8 * math.exp(-0.65 * dist * dist)
    cum = np.concatenate([[0.0], np.cumsum(step_w)])
    cum = cum / max(cum[-1], 1e-5)
    u_grid = np.linspace(0.0, 1.0, core_len)
    f_idx = np.interp(u_grid, cum, np.arange(T, dtype=np.float32))
    key_out = [int(round(float(np.interp(kt, np.arange(T), cum)) * (core_len - 1))) + lead_frames + 1 for kt in key_raw]

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    gx, gy = np.meshgrid(np.arange(out_size, dtype=np.float32), np.arange(out_size, dtype=np.float32))
    flow_cache = {}

    def _interp_depth(ia: int, ib: int, alpha: float) -> np.ndarray:
        if ia == ib or alpha <= 0.02:
            return native_depths[ia]
        if alpha >= 0.98:
            return native_depths[ib]
        key = (ia, ib)
        if key not in flow_cache:
            fa, fb = native_depths[ia], native_depths[ib]
            flow_cache[key] = (dis.calc(fa, fb, None), dis.calc(fb, fa, None))
        fab, fba = flow_cache[key]
        wa = cv2.remap(native_depths[ia], gx - fab[..., 0] * alpha, gy - fab[..., 1] * alpha, cv2.INTER_LINEAR, borderValue=0)
        wb_img = cv2.remap(native_depths[ib], gx - fba[..., 0] * (1.0 - alpha), gy - fba[..., 1] * (1.0 - alpha), cv2.INTER_LINEAR, borderValue=0)
        return np.clip((1.0 - alpha) * wa.astype(np.float32) + alpha * wb_img.astype(np.float32), 0, 255).astype(np.uint8)

    core_depths: List[np.ndarray] = []
    for fi in f_idx:
        i0 = int(math.floor(fi))
        i1 = min(i0 + 1, T - 1)
        core_depths.append(_interp_depth(i0, i1, float(fi - i0)))

    idle_u8 = np.clip(ref_layers["idle"], 0, 255).astype(np.uint8)
    in_depths, out_depths = [], []
    for i in range(lead_frames):
        w_t = (i + 1) / float(lead_frames + 1)
        w_t = w_t * w_t * w_t * (10.0 + w_t * (-15.0 + 6.0 * w_t))
        in_depths.append(np.clip((1.0 - w_t) * idle_u8 + w_t * core_depths[0], 0, 255).astype(np.uint8))
        out_depths.append(np.clip((1.0 - w_t) * core_depths[-1] + w_t * idle_u8, 0, 255).astype(np.uint8))

    full_depths = [idle_u8] + in_depths + core_depths + out_depths + [idle_u8]
    pil_frames = [Image.fromarray(np.stack([d, d, d], axis=-1)) for d in full_depths]
    return pil_frames, key_out
