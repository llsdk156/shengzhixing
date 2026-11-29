"""全库 328 词 V4.3 深藏青手语成片逐词清晰度与五指解剖全量质检器 (`audit_all_v43_clips.py`)。

逐一核验每一条已生成的深藏青播报成片（CPU 独立运行，不占用 GPU 显存）：
1. **逐指五指完整性与准确率 (`RTMPose-hand5 256×256`)**：核验每只活跃手 5 根手指各自置信度 (`min_5finger` & 最差单帧 `worst_finger`) 与 5 指尖对齐误差 (`tip_err_px`)；
2. **零糊手锐度检测（手部 ROI 局部梯度清晰度 `hand_sharpness`）**：精准揪出动作偏快导致的模糊手帧；
3. **肤色一致性、指尖斑块均匀度与零反光核验**：
   - `skin_delta_ab`: 手部与参考人像标准肤色 CIELAB 色差；
   - `skin_std_ab`: 手掌/手指内部肤色均匀度离散值（抓指尖发红、发白斑驳或左右手色差）；
   - `max_glare_pct`: 手部高光过曝占比（`luma > 242`）；
4. **首尾无缝锚定核验（`border_mae` / `end_mae` 漂移检查）**；
5. **输出结构化质检总表 (`v43_audit_report.json`) + 可选分页高清目检图集 (`--make-sheets-dir`)**，每条动作含 4 个核心比划帧 + 2× 手部特写放大图，支持 100% 逐词肉眼复核。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "backend" / "ml"))

from extract_v2_precision_poses import HAND_POSE_URL  # noqa: E402
from render_v4_step_by_step import (  # noqa: E402
    AI_CLIPS_ROOT,
    AI_CLIPS_V4_DIR,
    POSE_V2_INDEX_JSON,
    POSES_V2_ROOT,
    REF_CLOSE_576_PNG,
    REF_POSE_CLOSE_JSON,
    build_step_by_step_teaching_pose,
)
from render_all_328_ai_anchor import _word_mood  # noqa: E402


def _load_cjk_font(size: int = 20):
    candidates = [
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
    ]
    for c in candidates:
        if Path(c).exists():
            try:
                return ImageFont.truetype(c, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _measure_ref_skin_lab(ref_rgb: np.ndarray) -> Tuple[float, float, float]:
    h, w = ref_rgb.shape[:2]
    ref_lab = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    rf = ref_rgb.astype(np.float32)
    luma = 0.299 * rf[..., 0] + 0.587 * rf[..., 1] + 0.114 * rf[..., 2]
    warm = rf[..., 0] - rf[..., 2]
    zone = np.zeros((h, w), dtype=bool)
    zone[int(h * 0.78) :, int(w * 0.30) : int(w * 0.70)] = True
    m = zone & (warm > 12.0) & (luma > 95.0) & (luma < 232.0)
    if int(np.sum(m)) < 150:
        m = (warm > 14.0) & (luma > 105.0) & (luma < 230.0)
    return float(np.median(ref_lab[m, 0])), float(np.median(ref_lab[m, 1])), float(np.median(ref_lab[m, 2]))


def _crop_best_hand_tile(rgb: np.ndarray, full_k_f: np.ndarray, full_s_f: np.ndarray, out_sz: int = 192) -> np.ndarray:
    h, w = rgb.shape[:2]
    boxes = []
    for h_off in (92, 113):
        sc = full_s_f[h_off : h_off + 21]
        if float(np.mean(sc)) >= 0.25:
            pts = full_k_f[h_off : h_off + 21]
            # 偏向抬升在画幅上中部的活跃手
            lift = float(h - np.median(pts[:, 1]))
            boxes.append((lift, pts))
    if not boxes:
        cx, cy, half = w // 2, int(h * 0.65), int(w * 0.24)
    else:
        # 若双手均活跃且靠近，框住双手；否则特写最高活跃手
        boxes.sort(key=lambda item: item[0], reverse=True)
        if len(boxes) == 2:
            p0, p1 = boxes[0][1], boxes[1][1]
            dist = float(np.linalg.norm(np.mean(p0, axis=0) - np.mean(p1, axis=0)))
            pts = np.concatenate([p0, p1], axis=0) if dist < w * 0.36 else p0
        else:
            pts = boxes[0][1]
        x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
        cx, cy = int(0.5 * (x0 + x1)), int(0.5 * (y0 + y1))
        half = int(max(x1 - x0, y1 - y0, 68.0) * 0.72)

    bx0 = max(0, min(w - 2 * half, cx - half))
    by0 = max(0, min(h - 2 * half, cy - half))
    bx1 = min(w, bx0 + 2 * half)
    by1 = min(h, by0 + 2 * half)
    crop = rgb[max(0, by0) : max(1, by1), max(0, bx0) : max(1, bx1)]
    if crop.size == 0:
        crop = rgb
    return cv2.resize(crop, (out_sz, out_sz), interpolation=cv2.INTER_CUBIC)


def audit_single_clip(
    hand5_model,
    mp4_path: Path,
    track_path: Path,
    ref_rgb: np.ndarray,
    ref_kpts: np.ndarray,
    ref_scores: np.ndarray,
    ref_skin_lab: Tuple[float, float, float],
    word: str,
    max_frames_hint: int = 109,
    want_thumbs: bool = False,
) -> Tuple[Dict, Optional[List[np.ndarray]]]:
    cap = cv2.VideoCapture(str(mp4_path))
    frames: List[np.ndarray] = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()

    nf = len(frames)
    if nf < 25:
        return (
            {"word": word, "file": mp4_path.name, "passed": False, "reasons": ["too_short"], "frames": nf},
            None,
        )

    h, w = frames[0].shape[:2]
    npz = np.load(track_path)
    act_k = npz["kpts"].astype(np.float32)
    act_s = npz["scores"].astype(np.float32)
    src_w = int(npz["width"]) if "width" in npz else 640

    # 与实际成片帧数 nf 完全一致地重建目标骨骼（同时精准适配高频 109f 与冷门提速 77f 档！）
    full_k, full_s, _, key_idxs = build_step_by_step_teaching_pose(
        act_k, act_s, ref_kpts, ref_scores,
        src_canvas_w=src_w, out_canvas_w=w, mood=_word_mood(word), max_frames=max(61, nf),
    )
    if full_k.shape[0] != nf:
        idx_map = np.linspace(0, full_k.shape[0] - 1, nf).round().astype(int)
        full_k = full_k[idx_map]
        full_s = full_s[idx_map]

    picks = sorted(set([max(6, min(nf - 7, int(k))) for k in key_idxs] + [int(nf * 0.25), int(nf * 0.45), int(nf * 0.65), int(nf * 0.78)]))[:6]
    tip_ids = [4, 8, 12, 16, 20]
    hand_confs: List[float] = []
    min_5f_list: List[float] = []
    tip_errs: List[float] = []
    sharpness_list: List[float] = []
    skin_dab_list: List[float] = []
    skin_std_list: List[float] = []
    glare_pcts: List[float] = []

    for fi in picks:
        rgb = frames[fi]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        frame_hand_labs: List[Tuple[float, float]] = []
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
            bx0, by0 = max(0, int(cx - half)), max(0, int(cy - half))
            bx1, by1 = min(w - 1, int(cx + half)), min(h - 1, int(cy + half))
            if bx1 - bx0 < 20 or by1 - by0 < 20:
                continue

            # 1) RTMPose-hand5 逐指检测
            hk, hs = hand5_model(bgr, bboxes=[[float(bx0), float(by0), float(bx1), float(by1)]])
            raw_s = hs[0]
            norm_s = np.clip(raw_s, 0.0, 1.0) if float(np.max(raw_s)) <= 1.25 else np.clip((raw_s - 1.5) / 5.5, 0.0, 1.0)
            hand_confs.append(float(np.mean(norm_s)))
            per_f = [float(np.mean(norm_s[i * 4 + 1 : i * 4 + 5])) for i in range(5)]
            min_5f_list.append(float(min(per_f)))
            tip_errs.append(float(np.median(np.linalg.norm(hk[0][tip_ids] - pts[tip_ids], axis=-1))))

            # 2) 手部区域清晰度（Laplacian 梯度方差，越高越清晰不糊）
            roi_g = gray[by0:by1, bx0:bx1]
            sharpness_list.append(float(cv2.Laplacian(roi_g, cv2.CV_64F).var()))

            # 3) 肤色一致性、手内斑块均匀度与高光白斑过曝检测
            roi_rgb = rgb[by0:by1, bx0:bx1].astype(np.float32)
            roi_luma = 0.299 * roi_rgb[..., 0] + 0.587 * roi_rgb[..., 1] + 0.114 * roi_rgb[..., 2]
            roi_warm = roi_rgb[..., 0] - roi_rgb[..., 2]
            skin_m = (roi_warm > 10.0) & (roi_luma > 88.0) & (roi_luma < 238.0)
            if int(np.sum(skin_m)) >= 30:
                roi_lab = lab[by0:by1, bx0:bx1]
                med_a = float(np.median(roi_lab[skin_m, 1]))
                med_b = float(np.median(roi_lab[skin_m, 2]))
                frame_hand_labs.append((med_a, med_b))
                da = abs(med_a - ref_skin_lab[1])
                db = abs(med_b - ref_skin_lab[2])
                skin_dab_list.append(math.hypot(da, db))
                # 手部内部肤色离散度（抓发红/发白斑驳手指）
                std_a = float(np.std(roi_lab[skin_m, 1]))
                std_b = float(np.std(roi_lab[skin_m, 2]))
                skin_std_list.append(math.hypot(std_a, std_b))
                # 仅沿 21 关节骨架窄带（半径 4px）统计真实皮肤表面过曝白斑，避免把五指张开指缝里的纯白演播室背景误判为反光！
                bone_mask = np.zeros((by1 - by0, bx1 - bx0), dtype=np.uint8)
                rel_pts = np.round(pts - np.array([[bx0, by0]], dtype=np.float32)).astype(np.int32)
                for p_xy in rel_pts:
                    cv2.circle(bone_mask, (int(p_xy[0]), int(p_xy[1])), 4, 1, -1)
                bone_bool = bone_mask > 0
                glare_zone = bone_bool & (roi_luma > 246.0) & (roi_warm < 10.0) & (~((roi_rgb[..., 0] > 244) & (roi_rgb[..., 1] > 244) & (roi_rgb[..., 2] > 240)))
                denom = max(1, int(np.sum(bone_bool)))
                glare_pcts.append(float(np.sum(glare_zone)) / denom * 100.0)

        # 双手同时出现时检查左右手彼此肤色差
        if len(frame_hand_labs) == 2:
            lr_diff = math.hypot(frame_hand_labs[0][0] - frame_hand_labs[1][0], frame_hand_labs[0][1] - frame_hand_labs[1][1])
            skin_dab_list.append(lr_diff)

    # 4) 首尾 0.0px 锚定漂移检查
    border_mae = float(np.mean(np.abs(frames[0].astype(np.float32) - ref_rgb.astype(np.float32))))
    end_mae = float(np.mean(np.abs(frames[-1].astype(np.float32) - ref_rgb.astype(np.float32))))

    mean_conf = float(np.mean(hand_confs)) if hand_confs else 0.0
    min_5f = float(np.mean(min_5f_list)) if min_5f_list else 0.0
    worst_5f = float(np.min(min_5f_list)) if min_5f_list else 0.0
    mean_err = float(np.mean(tip_errs)) if tip_errs else 99.0
    mean_sharp = float(np.mean(sharpness_list)) if sharpness_list else 0.0
    mean_dab = float(np.mean(skin_dab_list)) if skin_dab_list else 0.0
    mean_skin_std = float(np.mean(skin_std_list)) if skin_std_list else 0.0
    max_glare = float(np.max(glare_pcts)) if glare_pcts else 0.0

    reasons: List[str] = []
    if mean_conf < 0.42:
        reasons.append(f"low_hand_conf({mean_conf:.2f})")
    if min_5f < 0.30:
        reasons.append(f"weak_finger({min_5f:.2f})")
    if worst_5f < 0.18:
        reasons.append(f"worst_frame_finger({worst_5f:.2f})")
    if mean_err > 18.0:
        reasons.append(f"tip_mismatch({mean_err:.1f}px)")
    if mean_sharp < 90.0:
        reasons.append(f"soft_hand({mean_sharp:.0f})")
    if mean_dab > 6.5:
        reasons.append(f"skin_tone_drift({mean_dab:.1f})")
    if mean_skin_std > 9.5:
        reasons.append(f"skin_blotch({mean_skin_std:.1f})")
    if max_glare > 4.0:
        reasons.append(f"white_glare({max_glare:.1f}%)")
    if max(border_mae, end_mae) > 4.5:
        reasons.append(f"boundary_drift({max(border_mae, end_mae):.1f})")

    thumbs: Optional[List[np.ndarray]] = None
    if want_thumbs:
        # 4 个全画幅关键帧 + 2 个最具代表性的 2× 手部特写
        k_show = sorted(set([max(5, min(nf - 6, int(k))) for k in key_idxs]))
        if len(k_show) < 4:
            for frac in (0.22, 0.42, 0.62, 0.78):
                idx = max(5, min(nf - 6, int(nf * frac)))
                if idx not in k_show:
                    k_show.append(idx)
            k_show = sorted(k_show)[:4]
        else:
            k_show = [k_show[int(round(i * (len(k_show) - 1) / 3))] for i in range(4)]
        thumbs = [cv2.resize(frames[fi], (192, 192), interpolation=cv2.INTER_AREA) for fi in k_show]
        thumbs.append(_crop_best_hand_tile(frames[k_show[1]], full_k[k_show[1]], full_s[k_show[1]], out_sz=192))
        thumbs.append(_crop_best_hand_tile(frames[k_show[2]], full_k[k_show[2]], full_s[k_show[2]], out_sz=192))

    report_row = {
        "word": word,
        "file": mp4_path.name,
        "mtime": int(mp4_path.stat().st_mtime),
        "frames": nf,
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "hand_conf": round(mean_conf, 3),
        "min_5finger": round(min_5f, 3),
        "worst_finger": round(worst_5f, 3),
        "tip_err_px": round(mean_err, 2),
        "hand_sharpness": round(mean_sharp, 1),
        "skin_delta_ab": round(mean_dab, 2),
        "skin_std_ab": round(mean_skin_std, 2),
        "max_glare_pct": round(max_glare, 2),
        "boundary_mae": round(max(border_mae, end_mae), 2),
    }
    return report_row, thumbs


def _write_contact_sheets(rows_with_thumbs: List[Tuple[Dict, List[np.ndarray]]], out_dir: Path, per_sheet: int = 10) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    font_title = _load_cjk_font(22)
    font_meta = _load_cjk_font(15)
    written: List[Path] = []
    tile_sz = 192
    label_w = 260
    row_h = tile_sz + 10
    sheet_w = label_w + tile_sz * 6 + 12

    for page_i in range(0, len(rows_with_thumbs), per_sheet):
        chunk = rows_with_thumbs[page_i : page_i + per_sheet]
        sheet_h = 44 + len(chunk) * row_h
        canvas = Image.new("RGB", (sheet_w, sheet_h), (245, 247, 250))
        draw = ImageDraw.Draw(canvas)
        page_num = page_i // per_sheet + 1
        total_pages = (len(rows_with_thumbs) + per_sheet - 1) // per_sheet
        draw.rectangle([0, 0, sheet_w, 40], fill=(24, 42, 78))
        draw.text(
            (14, 9),
            f"V4.3 深藏青手语逐词目检总表  Page {page_num}/{total_pages}  |  4关键帧 + 2×手部特写",
            fill=(255, 255, 255),
            font=font_title,
        )

        for r_idx, (row, thumbs) in enumerate(chunk):
            y = 44 + r_idx * row_h
            passed = row["passed"]
            bg_col = (232, 246, 236) if passed else (254, 234, 234)
            badge_col = (22, 130, 62) if passed else (200, 32, 32)
            draw.rectangle([4, y + 2, label_w - 6, y + tile_sz + 2], fill=bg_col, outline=badge_col, width=2)
            draw.text((14, y + 10), f"{page_i + r_idx + 1}. {row['word']}", fill=(18, 24, 38), font=font_title)
            draw.text((14, y + 42), "PASS" if passed else "FAIL - RERENDER", fill=badge_col, font=font_meta)
            lines = [
                f"5指均值: {row['hand_conf']:.2f} | 弱指: {row['min_5finger']:.2f}",
                f"最差帧指: {row['worst_finger']:.2f} | 误差: {row['tip_err_px']:.1f}px",
                f"清晰锐度: {row['hand_sharpness']:.0f} | 帧数: {row['frames']}f",
                f"肤色差Δ: {row['skin_delta_ab']:.1f} | 均匀: {row['skin_std_ab']:.1f}",
                f"高光白斑: {row['max_glare_pct']:.1f}% | 衔接: {row['boundary_mae']:.1f}",
            ]
            for li, ln in enumerate(lines):
                draw.text((14, y + 66 + li * 21), ln, fill=(45, 55, 72), font=font_meta)
            if not passed:
                draw.text((14, y + 171), ",".join(row["reasons"])[:28], fill=(185, 20, 20), font=font_meta)

            for ti, img_arr in enumerate(thumbs[:6]):
                canvas.paste(Image.fromarray(img_arr), (label_w + ti * tile_sz, y + 2))

        out_p = out_dir / f"v43_audit_sheet_{page_num:02d}.jpg"
        canvas.save(str(out_p), quality=92)
        written.append(out_p)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit all rendered V4.3 Deep-Navy sign clips for 5-finger clarity & uniform skin")
    parser.add_argument("--out-report", type=str, default=str(AI_CLIPS_ROOT / "v43_audit_report.json"))
    parser.add_argument("--make-sheets-dir", type=str, default=None, help="Optional dir to save paginated visual QA contact sheets")
    parser.add_argument("--words", nargs="*", default=None, help="Optional subset of words/labels to audit")
    args = parser.parse_args()

    from rtmlib import RTMPose
    hand5 = RTMPose(HAND_POSE_URL, model_input_size=(256, 256), to_openpose=False, backend="onnxruntime", device="cpu")

    ref_rgb = np.array(Image.open(REF_CLOSE_576_PNG).convert("RGB").resize((576, 576), Image.Resampling.LANCZOS))
    rp = json.loads(REF_POSE_CLOSE_JSON.read_text(encoding="utf-8"))
    ref_kpts = np.array(rp["kpts"], dtype=np.float32)
    ref_scores = np.array(rp["scores"], dtype=np.float32)
    ref_skin_lab = _measure_ref_skin_lab(ref_rgb)

    pose_index = json.loads(POSE_V2_INDEX_JSON.read_text(encoding="utf-8"))
    word_filter = set(args.words) if args.words else None
    want_thumbs = bool(args.make_sheets_dir)
    seen = set()
    results: List[Dict] = []
    rows_with_thumbs: List[Tuple[Dict, List[np.ndarray]]] = []
    t0 = time.time()

    for sec in ("words", "letters", "numbers"):
        for label, meta in sorted((pose_index.get(sec) or {}).items()):
            if word_filter is not None and label not in word_filter:
                continue
            stem = meta["clip_stem"]
            if stem in seen:
                continue
            mp4_p = AI_CLIPS_V4_DIR / f"{stem}.mp4"
            track_p = POSES_V2_ROOT / meta["track"]
            if not (mp4_p.exists() and mp4_p.stat().st_size > 25_000 and track_p.exists()):
                continue
            seen.add(stem)
            r, thumbs = audit_single_clip(
                hand5, mp4_p, track_p, ref_rgb, ref_kpts, ref_scores, ref_skin_lab, label, want_thumbs=want_thumbs
            )
            results.append(r)
            if thumbs is not None:
                rows_with_thumbs.append((r, thumbs))
            status_tag = "PASS" if r["passed"] else f"RERENDER({','.join(r['reasons'])})"
            print(
                f"  [{len(results):3d}] {label:8s} | {status_tag:38s} | "
                f"conf={r['hand_conf']:.2f} min5={r['min_5finger']:.2f} w5={r['worst_finger']:.2f} "
                f"err={r['tip_err_px']:4.1f}px sharp={r['hand_sharpness']:5.0f} "
                f"dAB={r['skin_delta_ab']:4.1f} std={r['skin_std_ab']:3.1f} glr={r['max_glare_pct']:.1f}%",
                flush=True,
            )

    sheets: List[str] = []
    if args.make_sheets_dir and rows_with_thumbs:
        # 把 FAIL 的排到最前方便一眼聚焦，其次按词序排列
        rows_with_thumbs.sort(key=lambda item: (item[0]["passed"], item[0]["word"]))
        written = _write_contact_sheets(rows_with_thumbs, Path(args.make_sheets_dir), per_sheet=10)
        sheets = [str(p) for p in written]
        print(f"[Audit-V4.3] Saved {len(sheets)} visual contact sheet(s) -> {args.make_sheets_dir}", flush=True)

    passed = [r for r in results if r["passed"]]
    failed = [r for r in results if not r["passed"]]
    summary = {
        "audited_clips": len(results),
        "passed_clips": len(passed),
        "needs_rerender_clips": len(failed),
        "needs_rerender_words": [r["word"] for r in failed],
        "visual_sheets": sheets,
        "elapsed_sec": round(time.time() - t0, 1),
        "results": results,
    }
    out_p = Path(args.out_report)
    out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Audit-V4.3] DONE: {len(passed)}/{len(results)} PASSED, {len(failed)} flagged for rerender -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
