"""V2 高精度新增词条 134 点双手骨骼提取器 (`extract_expansion_v2_poses.py`)。

基于 100% 经肉眼目检核验的 56 个权威《国家通用手语》新增词条 (`expansion_55_manifest.json`)：
1. 自动将任意横屏 (16:9) / 竖屏 (9:16) / 4:3 真人示范帧平滑裁为居中 640×640 正方画幅；
2. 复用 2-Stage `Wholebody(mode='performance', to_openpose=True)` + `RTMPose-hand5 (256×256)` 逐帧精确提取 134 点；
3. 复用 `align_and_lock_pose_sequence_v2` 锚定至深藏青「林清」标准双肩与头颈坐标，零飞线、零跳变；
4. 落盘 `backend/data/ai_anchor_poses_v2/tracks/exp2__w_*.npz` 并安全增量写入 `pose_index.json`（保留备份）。
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "backend" / "ml"))
from dwpose_utils import align_and_lock_pose_sequence_v2  # noqa: E402
from extract_v2_precision_poses import (  # noqa: E402
    HAND_POSE_URL,
    POSE_CANVAS_H,
    POSE_CANVAS_W,
    POSE_V2_INDEX_JSON,
    POSES_V2_ROOT,
    REF_POSE_640_JSON,
    TRACKS_V2_DIR,
    extract_precision_frame,
)

EXP_DIR = ROOT_DIR / "backend" / "data" / "raw_csl_sources" / "expansion_v2"
MANIFEST_PATH = Path(r"C:\Users\15288\.gemini\antigravity\brain\d4e396be-cdb7-4144-8516-474f022ffd3d\scratch\expansion_55_manifest.json")

_W_WB = None
_W_HAND = None
_W_REF_K = None
_W_REF_S = None


def _init_w(ref_k_list, ref_s_list):
    global _W_WB, _W_HAND, _W_REF_K, _W_REF_S
    os.environ["OMP_NUM_THREADS"] = "1"
    from rtmlib import RTMPose, Wholebody
    _W_WB = Wholebody(mode="performance", to_openpose=True, backend="onnxruntime", device="cpu")
    _W_HAND = RTMPose(HAND_POSE_URL, model_input_size=(256, 256), to_openpose=False, backend="onnxruntime", device="cpu")
    _W_REF_K = np.array(ref_k_list, dtype=np.float32)
    _W_REF_S = np.array(ref_s_list, dtype=np.float32)


def _letterbox_square_640(bgr: np.ndarray, video_name: str) -> np.ndarray:
    """将横屏/竖屏真人教学帧干净居中缩放至 640×640，特殊多区域画面先切出人物半身区。"""
    h, w = bgr.shape[:2]
    # 葛玉红《大家学手语》左侧 58% 是真人老师、右侧 42% 是蓝色文字卡 -> 仅保留左侧老师主体避免干扰！
    if video_name.startswith("ge_p"):
        bgr = bgr[:, : int(w * 0.62)]
        h, w = bgr.shape[:2]
    # 竖屏 9:16 截取上半身 75% 避免下半身冗余
    if h > w * 1.25:
        y1 = min(h, int(w * 1.15))
        bgr = bgr[:y1, :]
        h, w = bgr.shape[:2]
    # 等比填充至 640×640 暖灰底（不拉伸人体比例）
    sc = min(float(POSE_CANVAS_W) / w, float(POSE_CANVAS_H) / h)
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((POSE_CANVAS_H, POSE_CANVAS_W, 3), 245, dtype=np.uint8)
    ox = (POSE_CANVAS_W - nw) // 2
    oy = (POSE_CANVAS_H - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def _extract_one_item(item: Dict) -> Tuple[str, str, bool, int, str]:
    word = item["word"]
    stem = item["clip_stem"]
    out_npz = TRACKS_V2_DIR / f"{stem}.npz"
    if out_npz.exists() and out_npz.stat().st_size > 2048:
        d = np.load(out_npz)
        return word, stem, True, int(d["kpts"].shape[0]), "cached"

    vpath = EXP_DIR / item["video"]
    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        return word, stem, False, 0, "open_failed"
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    f0 = max(0, int(round(float(item["start_sec"]) * src_fps)))
    f1 = max(f0 + 10, int(round(float(item["end_sec"]) * src_fps)))
    # 均匀采样约 16~20fps（~50-75 帧）保持高流畅同时控提取速度
    step = max(1, int(round(src_fps / 18.0)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)

    frames: List[np.ndarray] = []
    fi = f0
    while fi <= f1:
        ok, bgr = cap.read()
        if not ok:
            break
        if (fi - f0) % step == 0:
            frames.append(_letterbox_square_640(bgr, item["video"]))
        fi += 1
    cap.release()

    if len(frames) < 10:
        return word, stem, False, len(frames), "too_short"

    # 先对中帧测主体人物 bbox（全段复用单人紧密框，提速 2× 且杜绝背景路人干扰）
    mid = frames[len(frames) // 2]
    kp_m, sp_m = _W_WB(mid)
    person_bbox = None
    if len(kp_m) > 0:
        best_i = int(np.argmax([float(np.mean(s)) for s in sp_m]))
        k0 = kp_m[best_i]
        s0 = sp_m[best_i]
        vis = k0[s0 > 1.8]
        if len(vis) >= 10:
            x0, y0 = max(0.0, float(vis[:, 0].min()) - 48.0), max(0.0, float(vis[:, 1].min()) - 48.0)
            x1, y1 = min(float(POSE_CANVAS_W - 1), float(vis[:, 0].max()) + 48.0), min(float(POSE_CANVAS_H - 1), float(vis[:, 1].max()) + 48.0)
            if x1 - x0 > 80 and y1 - y0 > 80:
                person_bbox = [x0, y0, x1, y1]

    kpts_list, scores_list = [], []
    for fr in frames:
        k, s = extract_precision_frame(_W_WB, _W_HAND, fr, person_bbox=person_bbox)
        kpts_list.append(k)
        scores_list.append(s)

    raw_k = np.stack(kpts_list, axis=0)
    raw_s = np.stack(scores_list, axis=0)

    # 校验确实提取到了有效活跃手部
    r_vis = float(np.mean(raw_s[:, 113:134] > 0.25))
    l_vis = float(np.mean(raw_s[:, 92:113] > 0.25))
    if max(r_vis, l_vis) < 0.08:
        return word, stem, False, len(frames), f"low_hand_vis({r_vis:.2f},{l_vis:.2f})"

    aligned_k, aligned_s = align_and_lock_pose_sequence_v2(
        raw_k, raw_s, _W_REF_K, _W_REF_S, canvas_w=POSE_CANVAS_W, canvas_h=POSE_CANVAS_H
    )
    TRACKS_V2_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        kpts=aligned_k.astype(np.float16),
        scores=aligned_s.astype(np.float16),
        width=np.int32(POSE_CANVAS_W),
        height=np.int32(POSE_CANVAS_H),
        src_fps=np.float32(src_fps / step),
        fps=np.int32(16),
    )
    return word, stem, True, int(aligned_k.shape[0]), f"ok(r={r_vis:.2f},l={l_vis:.2f})"


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ref_d = json.loads(REF_POSE_640_JSON.read_text(encoding="utf-8"))
    ref_k_list = ref_d["kpts"]
    ref_s_list = ref_d["scores"]

    # 备份原始 pose_index.json
    bak = POSES_V2_ROOT / "pose_index.before_exp2.bak.json"
    if not bak.exists():
        shutil.copy2(POSE_V2_INDEX_JSON, bak)
    pose_idx = json.loads(POSE_V2_INDEX_JSON.read_text(encoding="utf-8"))

    t0 = time.time()
    ok_items = []
    fail_items = []
    # 留出充足 CPU 给同时运行的 GPU 渲染线程 -> 仅用 3 个 CPU worker 零争抢！
    with ProcessPoolExecutor(max_workers=3, initializer=_init_w, initargs=(ref_k_list, ref_s_list)) as ex:
        futs = {ex.submit(_extract_one_item, it): it for it in manifest}
        for i, fut in enumerate(as_completed(futs), 1):
            it = futs[fut]
            try:
                word, stem, ok, nf, msg = fut.result()
            except Exception as exc:
                word, stem, ok, nf, msg = it["word"], it["clip_stem"], False, 0, f"exc:{exc}"
            if ok:
                ok_items.append(word)
                pose_idx["words"][word] = {
                    "track": f"tracks/{stem}.npz",
                    "clip_stem": stem,
                    "label": word,
                }
            else:
                fail_items.append((word, msg))
            print(f"  [{i:2d}/{len(manifest)}] {'OK  ' if ok else 'FAIL'} {word:5s} ({nf:2d}f) | {msg}", flush=True)

    pose_idx["word_count"] = len(pose_idx["words"])
    tmp = POSE_V2_INDEX_JSON.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(pose_idx, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(POSE_V2_INDEX_JSON)
    print(f"\n=== EXPANSION POSE EXTRACTION DONE in {time.time()-t0:.1f}s | OK={len(ok_items)}/{len(manifest)} | FAIL={fail_items} ===", flush=True)


if __name__ == "__main__":
    main()
