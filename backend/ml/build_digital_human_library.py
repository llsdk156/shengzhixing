"""Ultra-Fast 200x Real-Human 2D Sign Language Digital Human Vocabulary Library Builder (V3).

Uses direct `ocr.text_recognizer` (~15ms per card!) on the tight dark-ink bounding box inside the
Fudan pure-white word card diamond, extracting 250+ isolated pure-white studio real-human clips
from the EXACT SAME graceful Chinese female professor across all 10 Fudan episodes + A-Z + 0-10
in under 1 minute!
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import imageio_ffmpeg
import numpy as np
from rapidocr_onnxruntime import RapidOCR

RAW_DIR = Path(r"c:\Users\15288\Desktop\项目\声之形\backend\data\raw_csl_sources")
OUT_ROOT = Path(r"c:\Users\15288\Desktop\项目\声之形\backend\data\digital_human_clips")
CLIPS_DIR = OUT_ROOT / "clips"
LETTERS_DIR = OUT_ROOT / "letters"
NUMBERS_DIR = OUT_ROOT / "numbers"
for _d in (OUT_ROOT, CLIPS_DIR, LETTERS_DIR, NUMBERS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

TARGET_W = 360
TARGET_H = 360
TARGET_FPS = 25
STUDIO_BG_BGR = np.array([246, 249, 250], dtype=np.uint8)  # #FAF9F6
FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()


def clean_white_studio_crop_fudan(frame: np.ndarray) -> np.ndarray:
    """Crop the right-side graceful Chinese female anchor cleanly into 360x360 pure #FAF9F6 studio frame."""
    h, w = frame.shape[:2]
    x0 = int(w * 0.425)
    x1 = int(w * 0.915)
    y0 = int(h * 0.055)
    y1 = h
    crop = frame[y0:y1, x0:x1]

    ch0, cw0 = crop.shape[:2]
    scale = min(TARGET_W / cw0, (TARGET_H - 8) / ch0)
    nw, nh = max(1, int(round(cw0 * scale))), max(1, int(round(ch0 * scale)))
    small = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    bg_cand = ((hsv[..., 2] >= 194) & (hsv[..., 1] <= 38)).astype(np.uint8) * 255
    _, labels = cv2.connectedComponents(bg_cand, connectivity=8)
    border_labels = set(np.unique(labels[0, :]).tolist())
    border_labels.update(np.unique(labels[:, 0]).tolist())
    border_labels.update(np.unique(labels[:, -1]).tolist())
    border_labels.discard(0)

    bg_mask = np.isin(labels, list(border_labels)).astype(np.float32)
    # 仅清除右上极远角淡灰水印（x > 75%, y < 14%, 低饱和度 S < 26），绝不触碰人脸额头/太阳穴！
    corner_clear = np.zeros((nh, nw), dtype=np.float32)
    tr_y, tr_x = int(nh * 0.14), int(nw * 0.75)
    corner_clear[:tr_y, tr_x:] = (
        (hsv[:tr_y, tr_x:, 2] > 168) & (hsv[:tr_y, tr_x:, 1] < 26)
    ).astype(np.float32)
    bl_y, bl_x = int(nh * 0.80), int(nw * 0.22)
    corner_clear[bl_y:, :bl_x] = (
        (hsv[bl_y:, :bl_x, 2] > 178) & (hsv[bl_y:, :bl_x, 1] < 26)
    ).astype(np.float32)
    bg_alpha = cv2.GaussianBlur(np.maximum(bg_mask, corner_clear), (5, 5), 1.1)[..., None]

    blended = (small.astype(np.float32) * (1.0 - bg_alpha) + STUDIO_BG_BGR.astype(np.float32) * bg_alpha).astype(np.uint8)
    canvas = np.full((TARGET_H, TARGET_W, 3), STUDIO_BG_BGR, dtype=np.uint8)
    ox = (TARGET_W - nw) // 2
    oy = TARGET_H - nh
    canvas[oy : oy + nh, ox : ox + nw] = blended
    # 擦除左边缘词卡极小蓝灰连接点（绝不碰暖肤色与黑色衣物）
    patch = canvas[125:185, 0:66]
    b, g, r = patch[..., 0], patch[..., 1], patch[..., 2]
    patch[(b >= r - 6) & (patch.mean(axis=-1) > 105)] = STUDIO_BG_BGR
    return canvas


def encode_mp4(frames: List[np.ndarray], out_path: Path, fps: int = TARGET_FPS) -> bool:
    if len(frames) < 6:
        return False
    tmp = out_path.with_suffix(".tmp.mp4")
    cmd = [
        FFMPEG_EXE,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{TARGET_W}x{TARGET_H}",
        "-r", str(fps),
        "-i", "-",
        "-an",
        "-vcodec", "libx264",
        "-preset", "ultrafast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(tmp),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None
    try:
        for fr in frames:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
    if tmp.exists() and tmp.stat().st_size > 1024:
        tmp.replace(out_path)
        return True
    return False


def _read_fudan_frame_fast(ocr: RapidOCR, frame: np.ndarray) -> Tuple[str, str]:
    """~18ms direct recognition of section header + diamond word card."""
    h, w = frame.shape[:2]
    sec_box = frame[int(h * 0.07) : int(h * 0.16), int(w * 0.10) : int(w * 0.25)]
    rsec, _ = ocr.text_recognizer([sec_box])
    sec_txt = rsec[0][0].strip() if (rsec and float(rsec[0][1]) > 0.45) else ""
    if any(k in sec_txt for k in ("句型", "对话", "单人", "练习")):
        return (sec_txt, "")

    # Tight inner diamond white box where black SimHei word text appears
    box = frame[int(h * 0.47) : int(h * 0.65), int(w * 0.16) : int(w * 0.40)]
    gray = cv2.cvtColor(box, cv2.COLOR_BGR2GRAY)
    # Exclude diamond corner borders by masking ONLY dark black text pixels (gray < 145) in inner band
    bh, bw = gray.shape
    inner_mask = np.zeros_like(gray, dtype=bool)
    inner_mask[int(bh * 0.15) : int(bh * 0.85), int(bw * 0.10) : int(bw * 0.90)] = True
    ys, xs = np.where((gray < 145) & inner_mask)
    if len(xs) < 12:
        return (sec_txt, "")
    x0, x1 = max(0, int(xs.min()) - 8), min(bw, int(xs.max()) + 8)
    y0, y1 = max(0, int(ys.min()) - 6), min(bh, int(ys.max()) + 6)
    if (x1 - x0) < 10 or (y1 - y0) < 10:
        return (sec_txt, "")
    tight = box[y0:y1, x0:x1]
    res, _ = ocr.text_recognizer([tight])
    if not res or float(res[0][1]) < 0.42:
        return (sec_txt, "")
    raw = str(res[0][0]).strip()
    cleaned = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9/、，,]", "", raw)
    return (sec_txt, cleaned)


def _split_synonyms(raw_card: str) -> List[str]:
    if not raw_card or len(raw_card) > 16:
        return []
    if any(skip in raw_card for skip in ("词汇", "句型", "对话", "中国手语", "复旦", "学习")):
        if raw_card != "学习":
            return []
    tokens = re.split(r"[/、，,]+", raw_card)
    out = []
    for t in tokens:
        t = t.strip()
        if t and len(t) <= 6 and not (len(t) >= 3 and t.startswith("第") and "课" in t):
            out.append(t)
    return out


def extract_fudan_episode(ocr: RapidOCR, video_path: Path, words_index: Dict[str, dict], idle_saved: List[bool]) -> int:
    t_start = time.time()
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[SCAN] {video_path.name} ({total_frames / fps:.1f}s @ {fps:.1f}fps)", flush=True)

    # Sequential single-pass scan at ~2.5 fps (step=10 frames) -> ~450 samples * 18ms, gated by pixel diff -> <2s scan!
    step = max(1, int(round(fps * 0.40)))
    max_scan_frame = min(total_frames - 5, int(fps * 230))
    prev_inner = None
    last_word = ""
    non_vocab_streak = 0
    samples: List[Tuple[int, str]] = []
    rec_calls = 0

    fidx = 0
    while fidx < max_scan_frame:
        if not cap.grab():
            break
        if fidx >= int(fps * 5.0) and (fidx % step == 0):
            ok, frame = cap.retrieve()
            if not ok:
                break
            h, w = frame.shape[:2]
            inner = cv2.cvtColor(frame[int(h * 0.50) : int(h * 0.62), int(w * 0.19) : int(w * 0.37)], cv2.COLOR_BGR2GRAY)
            inner_sm = cv2.resize(inner, (64, 32))
            changed = True
            if prev_inner is not None:
                diff = float(np.mean(np.abs(inner_sm.astype(np.float32) - prev_inner.astype(np.float32))))
                if diff < 3.0:
                    changed = False
            if changed:
                prev_inner = inner_sm
                sec_txt, word_txt = _read_fudan_frame_fast(ocr, frame)
                rec_calls += 1
                if any(k in sec_txt for k in ("句型", "对话", "单人", "练习")):
                    non_vocab_streak += 1
                    last_word = ""
                    if non_vocab_streak >= 2:
                        break
                else:
                    non_vocab_streak = 0
                    last_word = word_txt
            if last_word:
                samples.append((fidx, last_word))
        fidx += 1

    # Merge contiguous detections of identical word card
    segments: List[Tuple[str, int, int]] = []
    max_gap = int(fps * 1.2)
    for fi, lbl in samples:
        if segments and segments[-1][0] == lbl and (fi - segments[-1][2]) <= max_gap:
            segments[-1] = (lbl, segments[-1][1], fi)
        else:
            segments.append((lbl, fi, fi))

    extracted = 0
    ep_words: List[str] = []
    for lbl, f0, f1 in segments:
        if (f1 - f0) < int(fps * 0.45):
            continue
        syns = _split_synonyms(lbl)
        if not syns:
            continue
        s_frame = max(0, f0 - int(fps * 0.12))
        e_frame = min(total_frames - 2, f1 + int(fps * 0.45))
        if (e_frame - s_frame) > int(fps * 2.8):
            e_frame = s_frame + int(fps * 2.4)

        clip_hash = hashlib.md5(f"{video_path.stem}_{lbl}_{s_frame}".encode("utf-8")).hexdigest()[:10]
        rel_file = f"clips/w_{clip_hash}.mp4"
        out_path = OUT_ROOT / rel_file

        cap.set(cv2.CAP_PROP_POS_FRAMES, s_frame)
        frames: List[np.ndarray] = []
        for _ in range(e_frame - s_frame):
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(clean_white_studio_crop_fudan(fr))

        if len(frames) < 10:
            continue

        if not idle_saved[0] and len(frames) >= 18:
            rest = frames[:16]
            idle_loop = rest + rest[-2:0:-1] + rest + rest[-2:0:-1]
            if encode_mp4(idle_loop, OUT_ROOT / "idle.mp4", fps=TARGET_FPS):
                idle_saved[0] = True
                print(f"  [IDLE] Generated seamless studio idle.mp4 ({len(idle_loop)}f)", flush=True)

        if encode_mp4(frames, out_path, fps=TARGET_FPS):
            extracted += 1
            for syn in syns:
                if syn not in words_index:
                    words_index[syn] = {
                        "file": rel_file,
                        "label": lbl,
                        "duration": round(len(frames) / TARGET_FPS, 2),
                        "source": video_path.stem,
                    }
                    ep_words.append(syn)
    cap.release()
    dt = time.time() - t_start
    print(f"  -> {video_path.name}: {extracted} clips in {dt:.1f}s ({rec_calls} rec calls) | words={ep_words[:14]}...", flush=True)
    return extracted


def extract_symbol_video_fast(
    ocr: RapidOCR,
    video_path: Path,
    out_subdir: Path,
    rel_prefix: str,
    target_tokens: List[str],
    target_index: Dict[str, dict],
) -> int:
    """Fast extraction for A-Z fingerspelling & 0-10 numbers using pixel-diff gating + tight center/top OCR."""
    if not video_path.exists():
        return 0
    t0 = time.time()
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[SCAN] Symbol video {video_path.name} ({total_frames / fps:.1f}s)", flush=True)

    # For clean 110s A-Z / numbers videos, sample at 1.5s intervals (only ~75 calls!) with full small-image OCR
    step = max(1, int(round(fps * 0.70)))
    token_set = {t.lower() for t in target_tokens}
    samples: List[Tuple[int, str]] = []
    fidx = 0
    while fidx < total_frames - 2:
        if not cap.grab():
            break
        if fidx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            # Fast rec on top-banner & bottom-subtitle strip where single letter/number captions appear
            h, w = frame.shape[:2]
            strips = [
                frame[int(h * 0.04) : int(h * 0.24), int(w * 0.10) : int(w * 0.90)],
                frame[int(h * 0.72) : int(h * 0.96), int(w * 0.15) : int(w * 0.85)],
                frame[int(h * 0.25) : int(h * 0.45), int(w * 0.05) : int(w * 0.40)],
            ]
            recs, _ = ocr.text_recognizer(strips)
            found = ""
            for txt, sc in (recs or []):
                if float(sc) < 0.45:
                    continue
                low = str(txt).strip().lower()
                m = re.search(r"(?:^|[^a-z0-9])(10|[a-z0-9])(?:$|[^a-z0-9])", low)
                if m and m.group(1) in token_set:
                    found = m.group(1)
                    break
            if found:
                samples.append((fidx, found))
        fidx += 1

    segs: Dict[str, Tuple[int, int]] = {}
    cur_tok, cur_s, cur_e = "", 0, 0
    max_gap = int(fps * 1.5)
    for fi, tok in samples:
        if tok == cur_tok and fi - cur_e <= max_gap:
            cur_e = fi
        else:
            if cur_tok and cur_tok not in segs:
                segs[cur_tok] = (cur_s, max(cur_e, cur_s + int(fps * 0.9)))
            cur_tok, cur_s, cur_e = tok, fi, fi
    if cur_tok and cur_tok not in segs:
        segs[cur_tok] = (cur_s, max(cur_e, cur_s + int(fps * 0.9)))

    def _fit_square(fr: np.ndarray) -> np.ndarray:
        fh, fw = fr.shape[:2]
        side = min(fw, fh)
        x0 = (fw - side) // 2
        y0 = max(0, (fh - side) // 2)
        return cv2.resize(fr[y0 : y0 + side, x0 : x0 + side], (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)

    count = 0
    for tok, (f0, f1) in sorted(segs.items()):
        s_f = max(0, f0 - int(fps * 0.10))
        e_f = min(total_frames - 2, min(f1 + int(fps * 0.30), s_f + int(fps * 1.4)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, s_f)
        frames: List[np.ndarray] = []
        for _ in range(e_f - s_f):
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(_fit_square(fr))
        if len(frames) < 8:
            continue
        if encode_mp4(frames, out_subdir / f"{tok}.mp4", fps=TARGET_FPS):
            target_index[tok] = {
                "file": f"{rel_prefix}/{tok}.mp4",
                "label": tok.upper(),
                "duration": round(len(frames) / TARGET_FPS, 2),
                "source": video_path.stem,
            }
            count += 1
    cap.release()
    print(f"  -> {video_path.name}: extracted {count}/{len(target_tokens)} in {time.time()-t0:.1f}s ({sorted(target_index.keys())})", flush=True)
    return count


def save_index(words_index: Dict, letters_index: Dict, numbers_index: Dict) -> None:
    index_data = {
        "anchor_name": "复旦大学《中国手语教程》纯白实拍真人手语主播",
        "width": TARGET_W,
        "height": TARGET_H,
        "fps": TARGET_FPS,
        "word_count": len(words_index),
        "letter_count": len(letters_index),
        "number_count": len(numbers_index),
        "words": words_index,
        "letters": letters_index,
        "numbers": numbers_index,
    }
    (OUT_ROOT / "index.json").write_text(json.dumps(index_data, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    t_all = time.time()
    ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    words_index: Dict[str, dict] = {}
    letters_index: Dict[str, dict] = {}
    numbers_index: Dict[str, dict] = {}
    idle_saved = [(OUT_ROOT / "idle.mp4").exists()]

    fudan_files = sorted(RAW_DIR.glob("fudan_p*.mp4"))
    print(f"Building 2D Real-Human Digital Human Library from {len(fudan_files)} Fudan studio episodes...", flush=True)
    total_clips = 0
    for vf in fudan_files:
        total_clips += extract_fudan_episode(ocr, vf, words_index, idle_saved)
        save_index(words_index, letters_index, numbers_index)

    extract_symbol_video_fast(
        ocr, RAW_DIR / "extra_pinyin_az.mp4", LETTERS_DIR, "letters",
        [chr(c) for c in range(ord("a"), ord("z") + 1)], letters_index,
    )
    extract_symbol_video_fast(
        ocr, RAW_DIR / "extra_numbers_0_10.mp4", NUMBERS_DIR, "numbers",
        [str(i) for i in range(11)], numbers_index,
    )
    save_index(words_index, letters_index, numbers_index)
    print(
        f"\n=== 2D REAL-HUMAN DIGITAL HUMAN LIBRARY COMPLETE in {time.time()-t_all:.1f}s ===\n"
        f"  Unique Chinese words : {len(words_index)} (from {total_clips} pure-white studio clips)\n"
        f"  Pinyin A-Z letters   : {len(letters_index)}\n"
        f"  Numbers 0-10         : {len(numbers_index)}\n"
        f"  Idle studio loop     : {(OUT_ROOT / 'idle.mp4').exists()}\n",
        flush=True,
    )


if __name__ == "__main__":
    main()
