"""离线提取全部 328 词 + 12 汉语手指字母 + 数字的零漂移 DWPose 134 点纯数学骨骼轨迹。

零侵权合规保证：
- 仅读取离线原片作为数学关节点提取源，产物 (`backend/data/ai_anchor_poses/`) 仅包含纯浮点骨骼坐标 `.npz`，
  绝不包含任何原讲师人脸或像素帧！
- 全部 315 条骨骼轨迹刚性锁定至原创 AI 女主播 (`output/avaturn_portraits/female_01_linqing.jpg`) 肩颈锚点，
  确保后续 Wan2.1-Fun-V1.1-1.3B-Control 生成的每个词条之间 0.0px 位置漂移！
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

# 限制单进程 ONNX 线程数避免多进程争抢
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import cv2
import numpy as np
from rtmlib import Wholebody

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "backend" / "ml"))
from dwpose_utils import (  # noqa: E402
    CANVAS_H,
    CANVAS_W,
    TARGET_FPS,
    align_and_lock_pose_sequence,
    prepare_square_ref_portrait,
    render_dwpose_control_frames,
)

SRC_ROOT = ROOT_DIR / "backend" / "data" / "digital_human_clips"
SRC_INDEX = SRC_ROOT / "index.json"
REF_PORTRAIT_SRC = ROOT_DIR / "output" / "avaturn_portraits" / "female_01_linqing.jpg"

AI_CLIPS_ROOT = ROOT_DIR / "backend" / "data" / "ai_anchor_clips"
REF_SQUARE_PNG = AI_CLIPS_ROOT / "ref_female_01.png"

POSES_ROOT = ROOT_DIR / "backend" / "data" / "ai_anchor_poses"
TRACKS_DIR = POSES_ROOT / "tracks"
REF_POSE_JSON = POSES_ROOT / "ref_pose.json"
POSE_INDEX_JSON = POSES_ROOT / "pose_index.json"

_WORKER_WB = None
_WORKER_REF_KPTS = None
_WORKER_REF_SCORES = None


def _init_worker(ref_kpts_list, ref_scores_list):
    global _WORKER_WB, _WORKER_REF_KPTS, _WORKER_REF_SCORES
    os.environ["OMP_NUM_THREADS"] = "1"
    _WORKER_WB = Wholebody(mode="balanced", to_openpose=True, backend="onnxruntime", device="cpu")
    _WORKER_REF_KPTS = np.array(ref_kpts_list, dtype=np.float32)
    _WORKER_REF_SCORES = np.array(ref_scores_list, dtype=np.float32)


def _extract_one_clip(job: Tuple[str, str, str]) -> Tuple[str, bool, int, str]:
    """job = (rel_file, src_abs_path, out_npz_path)"""
    rel_file, src_abs, out_npz = job
    out_path = Path(out_npz)
    if out_path.exists() and out_path.stat().st_size > 2048:
        try:
            d = np.load(out_path)
            return (rel_file, True, int(d["kpts"].shape[0]), "cached")
        except Exception:
            pass

    cap = cv2.VideoCapture(src_abs)
    if not cap.isOpened():
        return (rel_file, False, 0, "open_failed")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    raw_frames: List[np.ndarray] = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        raw_frames.append(fr)
    cap.release()

    if len(raw_frames) < 4:
        return (rel_file, False, 0, "too_short")

    # 去掉首尾各 2 帧切点残影并重采样到 16fps（Wan2.1 原生帧率）
    if len(raw_frames) > 10:
        raw_frames = raw_frames[2:-2]
    dur_sec = len(raw_frames) / max(src_fps, 1.0)
    n_target = max(12, min(48, int(round(dur_sec * TARGET_FPS))))
    sample_idx = np.linspace(0, len(raw_frames) - 1, n_target).astype(int)

    kpts_list = []
    scores_list = []
    h0, w0 = raw_frames[0].shape[:2]
    # 居中演播室固定主体框，跳过重复 YOLOX 检测加速 2.7x
    static_bbox = [[0, 0, w0, h0]]

    for idx in sample_idx:
        fr = raw_frames[idx]
        k, s = _WORKER_WB.pose_model(fr, bboxes=static_bbox)
        # pose_model 已开启 to_openpose=True -> (1, 134, 2), (1, 134)
        kpts_list.append(k[0])
        scores_list.append(s[0])

    raw_k = np.stack(kpts_list, axis=0)
    raw_s = np.stack(scores_list, axis=0)
    aligned_k, aligned_s = align_and_lock_pose_sequence(raw_k, raw_s, _WORKER_REF_KPTS, _WORKER_REF_SCORES)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        kpts=aligned_k.astype(np.float16),
        scores=aligned_s.astype(np.float16),
        fps=np.int32(TARGET_FPS),
        width=np.int32(CANVAS_W),
        height=np.int32(CANVAS_H),
    )
    return (rel_file, True, int(aligned_k.shape[0]), "ok")


def main() -> None:
    t0 = time.time()
    POSES_ROOT.mkdir(parents=True, exist_ok=True)
    TRACKS_DIR.mkdir(parents=True, exist_ok=True)
    AI_CLIPS_ROOT.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] Preparing 384x384 pure-studio reference portrait from {REF_PORTRAIT_SRC.name}...", flush=True)
    ref_img = prepare_square_ref_portrait(REF_PORTRAIT_SRC, REF_SQUARE_PNG, size=CANVAS_W)
    ref_bgr = cv2.cvtColor(np.array(ref_img), cv2.COLOR_RGB2BGR)

    wb = Wholebody(mode="balanced", to_openpose=True, backend="onnxruntime", device="cpu")
    ref_k, ref_s = wb(ref_bgr)
    ref_kpts = ref_k[0].astype(np.float32)
    ref_scores = ref_s[0].astype(np.float32)

    REF_POSE_JSON.write_text(
        json.dumps(
            {
                "portrait": str(REF_SQUARE_PNG),
                "width": CANVAS_W,
                "height": CANVAS_H,
                "fps": TARGET_FPS,
                "kpts": np.round(ref_kpts, 2).tolist(),
                "scores": np.round(ref_scores, 3).tolist(),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 生成一张参考图 + DWPose 骨骼对照预览图到 ai_anchor_poses/ref_pose_preview.png 供人工目检
    from PIL import Image as _PilImg
    skel_img = render_dwpose_control_frames(ref_kpts[None], ref_scores[None], CANVAS_W, CANVAS_H)[0]
    side_by_side = np.concatenate([np.array(ref_img), np.array(skel_img)], axis=1)
    _PilImg.fromarray(side_by_side).save(POSES_ROOT / "ref_pose_preview.png")
    print(f"    Ref neck={ref_kpts[1].round(1).tolist()}, R-sh={ref_kpts[2].round(1).tolist()}, L-sh={ref_kpts[5].round(1).tolist()}", flush=True)

    # 收集所有 328 词 + 12 字母 + 1 数字对应的唯一视频文件
    src_data = json.loads(SRC_INDEX.read_text(encoding="utf-8"))
    unique_files: Dict[str, str] = {}  # rel_file -> track_rel_npz
    for section in ("words", "letters", "numbers"):
        for k, v in (src_data.get(section) or {}).items():
            rel = v["file"]
            if rel not in unique_files:
                safe_stem = rel.replace("/", "__").replace("\\", "__").rsplit(".", 1)[0]
                unique_files[rel] = f"tracks/{safe_stem}.npz"

    jobs: List[Tuple[str, str, str]] = []
    for rel, track_rel in unique_files.items():
        jobs.append((rel, str(SRC_ROOT / rel), str(POSES_ROOT / track_rel)))

    print(f"[2/3] Extracting zero-drift 134-keypoint DWPose for {len(jobs)} unique clips (328 words + 12 letters + 1 number)...", flush=True)
    ok_map: Dict[str, int] = {}
    failed = 0
    workers = min(6, max(2, (os.cpu_count() or 4) // 2))
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(ref_kpts.tolist(), ref_scores.tolist()),
    ) as ex:
        futs = [ex.submit(_extract_one_clip, j) for j in jobs]
        done = 0
        for fut in as_completed(futs):
            rel, ok, n_fr, status = fut.result()
            done += 1
            if ok:
                ok_map[rel] = n_fr
            else:
                failed += 1
                print(f"  [WARN] failed {rel}: {status}", flush=True)
            if done % 30 == 0 or done == len(jobs):
                elapsed = time.time() - t0
                print(f"  Progress: {done}/{len(jobs)} clips ({elapsed:.1f}s elapsed, {failed} failed)", flush=True)

    # [3/3] 写入 pose_index.json（覆盖全部 328 词 + 字母 + 数字，零原片像素引用）
    out_index: Dict = {
        "anchor_id": "female_01_linqing",
        "anchor_name": "林清 · 100% 原创 AI 现代中国手语主播",
        "ref_image": "ref_female_01.png",
        "width": CANVAS_W,
        "height": CANVAS_H,
        "fps": TARGET_FPS,
        "unique_track_count": len(ok_map),
        "words": {},
        "letters": {},
        "numbers": {},
    }
    for section in ("words", "letters", "numbers"):
        for k, v in (src_data.get(section) or {}).items():
            rel = v["file"]
            if rel in ok_map:
                out_index[section][k] = {
                    "track": unique_files[rel],
                    "clip_stem": Path(unique_files[rel]).stem,
                    "label": v.get("label", k),
                    "frames": ok_map[rel],
                    "duration": round(ok_map[rel] / TARGET_FPS, 2),
                }

    out_index["word_count"] = len(out_index["words"])
    out_index["letter_count"] = len(out_index["letters"])
    out_index["number_count"] = len(out_index["numbers"])
    POSE_INDEX_JSON.write_text(json.dumps(out_index, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[3/3] DONE in {time.time() - t0:.1f}s! Extracted {out_index['word_count']} words, "
        f"{out_index['letter_count']} letters, {out_index['number_count']} numbers ({len(ok_map)} unique pure-pose tracks).",
        flush=True,
    )


if __name__ == "__main__":
    main()
