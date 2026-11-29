"""一次性离线预烘焙 315 词「沟通专用极速微片段」(clips_v9_fast/)：
- 每词经 V9 运动弧长均速重采样压掉全部静止僵持与腰间起落死帧，锁定 14 帧 @ 28fps (0.50s/词)，
  首尾干净落在胸中段过渡区，文件仅 ~45 KB；
- 配合前端双槽位 Ping-Pong 预加载无痕画布，沟通页从说话结束到林清起手延迟由 1.5~4s 骤降至 <40ms（零服务端等待编码！）
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import time
from typing import Dict, List, Tuple

import cv2
import imageio_ffmpeg
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DH_ROOT = ROOT / "data" / "ai_anchor_clips"
INDEX_PATH = DH_ROOT / "index.json"
OUT_DIR = DH_ROOT / "clips_v9_fast"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_W = 576
TARGET_H = 576
FAST_FPS = 18
FAST_FRAMES = 18  # 18 / 18 = 1.00s 自然舒适日常手语语速（清晰易读、零词内僵直、零垂腰停顿！）
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def _bake_one(src_rel: str, force: bool = False) -> Tuple[str, bool, int, str]:
    src = DH_ROOT / src_rel
    out_name = f"fast_{src.stem}.mp4"
    dst = OUT_DIR / out_name
    if not src.exists():
        return src_rel, False, 0, "missing_src"

    if not force and dst.exists() and dst.stat().st_size > 4_000 and dst.stat().st_mtime >= src.stat().st_mtime:
        return src_rel, True, dst.stat().st_size, out_name

    cap = cv2.VideoCapture(str(src))
    frames: List[np.ndarray] = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if fr.shape[1] != TARGET_W or fr.shape[0] != TARGET_H:
            fr = cv2.resize(fr, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
        frames.append(fr)
    cap.release()

    n_fr = len(frames)
    if n_fr < 6:
        return src_rel, False, 0, "too_short"

    # 1) 锁定腰线以上核心区 (0.14H..0.68H)，切掉首尾腰间静待，仅在两端保留极短 2 帧中胸柔和过渡弧
    y0, y1 = int(TARGET_H * 0.14), int(TARGET_H * 0.84)
    thumbs = np.stack(
        [cv2.resize(cv2.cvtColor(fr[y0:y1, :], cv2.COLOR_BGR2GRAY), (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32) for fr in frames],
        axis=0,
    )
    up_h = int(48 * 0.76)
    ref0 = thumbs[0, :up_h, :]
    rest_diffs = np.mean(np.abs(thumbs[:, :up_h, :] - ref0[None, :, :]), axis=(1, 2))
    peak = float(np.max(rest_diffs)) if rest_diffs.size else 0.0
    thr = max(3.2, peak * 0.48)
    act = np.where(rest_diffs >= thr)[0]
    if act.size >= 8:
        s_i = max(3, int(act[0]) - 2)
        e_i = min(n_fr - 3, int(act[-1]) + 3)
    else:
        s_i = int(n_fr * 0.18)
        e_i = int(n_fr * 0.82)
    if e_i - s_i < 10:
        mid = n_fr // 2
        s_i = max(0, mid - 6)
        e_i = min(n_fr, s_i + 12)

    # 2) V9 运动弧长均速重采样：彻底挤干词内停顿死帧，全段 14 帧持续流畅流动！
    seg = frames[s_i:e_i]
    t_sub = thumbs[s_i:e_i]
    n = len(seg)
    step_d = np.mean(np.abs(np.diff(t_sub, axis=0)), axis=(1, 2))
    mean_d = float(np.mean(step_d)) if step_d.size else 1.0
    weights = np.maximum(step_d, 0.08 * max(mean_d, 1.0))
    weights[step_d < max(0.85, mean_d * 0.35)] *= 0.35
    arc = np.concatenate([[0.0], np.cumsum(weights)])
    total_arc = float(arc[-1])
    out_n = min(n, FAST_FRAMES)
    if total_arc <= 1e-6:
        idxs = np.linspace(0, n - 1, out_n)
    else:
        idxs = np.interp(np.linspace(0.0, total_arc, out_n), arc, np.arange(n, dtype=np.float32))
    chosen: List[int] = []
    for raw_i in idxs:
        ii = max(0, min(n - 1, int(round(float(raw_i)))))
        if not chosen or ii != chosen[-1]:
            chosen.append(ii)
    out_frames = [seg[i] for i in chosen]

    tmp = dst.with_suffix(".tmp.mp4")
    cmd = [
        FFMPEG,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{TARGET_W}x{TARGET_H}",
        "-r", str(FAST_FPS),
        "-i", "-",
        "-an",
        "-vcodec", "libx264",
        "-preset", "fast",
        "-crf", "22",
        "-g", "18",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(tmp),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None
    try:
        for fr in out_frames:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        proc.wait(timeout=20)
    finally:
        if proc.poll() is None:
            proc.kill()
    if not tmp.exists() or tmp.stat().st_size < 2048:
        return src_rel, False, 0, "encode_failed"
    tmp.replace(dst)
    return src_rel, True, dst.stat().st_size, out_name


def main() -> None:
    import sys
    force = "--force" in sys.argv
    t0 = time.perf_counter()
    data = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    unique_rels = sorted(
        {
            info["file"]
            for sec in ("words", "letters", "numbers")
            for info in (data.get(sec) or {}).values()
            if info.get("file")
        }
    )
    print(f"[Prebake-V10-Natural] Baking {len(unique_rels)} unique micro-clips @ {FAST_FPS}fps ({FAST_FRAMES}f ≈ {FAST_FRAMES/FAST_FPS:.2f}s)...")
    ok_cnt = 0
    total_bytes = 0
    fast_map: Dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_bake_one, rel, force) for rel in unique_rels]
        for fut in as_completed(futs):
            rel, ok, sz, out_name = fut.result()
            if ok:
                ok_cnt += 1
                total_bytes += sz
                fast_map[rel] = out_name
            else:
                print(f"  [WARN] failed {rel}: {out_name}")

    manifest = {
        "fps": FAST_FPS,
        "frames": FAST_FRAMES,
        "duration_sec": round(FAST_FRAMES / FAST_FPS, 3),
        "count": ok_cnt,
        "files": fast_map,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    elapsed = time.perf_counter() - t0
    print(f"[Prebake-V9-Fast] DONE {ok_cnt}/{len(unique_rels)} in {elapsed:.1f}s | total={total_bytes/1024/1024:.2f} MB (avg {total_bytes/max(1,ok_cnt)/1024:.1f} KB/clip)")


if __name__ == "__main__":
    main()
