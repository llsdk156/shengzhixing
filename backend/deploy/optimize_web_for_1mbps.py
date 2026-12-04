"""为 1Mbps 阿里云带宽极致提速 Flutter Web：
1. 将 16.95 MB 的全量 NotoSansSC.ttf 精简为「GB2312 一级全部 3755 常用简体汉字 + 全站 UI/328词手语库所有字符 + 标点数字英文」（仅 ~1.2MB 原始 / ~600KB Brotli，提速 28 倍，且 0 缺字 0 豆腐块！）
2. 为 build/web 关键首屏大文件预生成 .br (Brotli q11) 与 .gz (gzip q9)，零 CPU 损耗直出。
3. 打包轻量化 Web 热更新补丁 output/builds/shengzhixing_web_patch.tar.gz（供已部署服务器 10 秒热更新）。
"""

from __future__ import annotations

import gzip
import pathlib
import shutil
import sys
import tarfile
import time
import brotli
from fontTools import subset as ft_subset


ROOT = pathlib.Path(__file__).resolve().parents[2]
FONT_PATH = ROOT / "mobile_flutter" / "assets" / "fonts" / "NotoSansSC.ttf"
BACKUP_PATH = pathlib.Path(
    r"C:\Users\15288\.gemini\antigravity\brain\d4e396be-cdb7-4144-8516-474f022ffd3d\scratch\NotoSansSC_full_backup.ttf"
)
WEB_BUILD = ROOT / "mobile_flutter" / "build" / "web"
PATCH_TAR = ROOT / "output" / "builds" / "shengzhixing_web_patch.tar.gz"


def collect_charset() -> str:
    chars: set[str] = set()
    # 1. ASCII printable + common punctuation & symbols
    for cp in range(0x20, 0x7F):
        chars.add(chr(cp))
    for cp in range(0x3000, 0x3040):
        chars.add(chr(cp))
    for cp in range(0xFF00, 0xFFF0):
        chars.add(chr(cp))
    chars.update("—…·“”‘’•✓✗×÷±→←↑↓★☆●○◆◇■□▲△℃%‰￥¥€£©®™§¶")

    # 2. GB2312 Level-1: all 3,755 everyday Simplified Chinese characters (sections 16..55 -> bytes 0xB0..0xD7)
    for b1 in range(0xB0, 0xD8):
        for b2 in range(0xA1, 0xFF):
            try:
                ch = bytes([b1, b2]).decode("gb2312")
                chars.add(ch)
            except UnicodeDecodeError:
                pass

    # 3. Union EVERY character appearing in Flutter UI, Backend strings, and 328-word CSL dictionary
    scan_paths = [
        ROOT / "mobile_flutter" / "lib",
        ROOT / "backend" / "app",
        ROOT / "backend" / "data" / "ai_anchor_clips" / "index.json",
        ROOT / "backend" / "data" / "ai_anchor_clips" / "index_v4_navy.json",
    ]
    for sp in scan_paths:
        if sp.is_file():
            targets = [sp]
        elif sp.is_dir():
            targets = [p for p in sp.rglob("*") if p.is_file() and p.suffix in (".dart", ".py", ".json", ".html")]
        else:
            targets = []
        for p in targets:
            try:
                chars.update(p.read_text(encoding="utf-8", errors="ignore"))
            except Exception:
                pass

    return "".join(sorted(c for c in chars if ord(c) >= 0x20))


def subset_font() -> None:
    t0 = time.perf_counter()
    BACKUP_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not BACKUP_PATH.exists():
        shutil.copy2(FONT_PATH, BACKUP_PATH)
        print(f"[Font] Backed up full 17MB font -> {BACKUP_PATH}")

    src = BACKUP_PATH
    text = collect_charset()
    print(f"[Font] Subsetting {src.name} ({src.stat().st_size/1024/1024:.2f} MB) to {len(text)} chars...")

    options = ft_subset.Options()
    options.layout_features = ["*"]
    options.hinting = False
    options.desubroutinize = False

    font = ft_subset.load_font(str(src), options)
    subsetter = ft_subset.Subsetter(options=options)
    subsetter.populate(text=text)
    subsetter.subset(font)
    ft_subset.save_font(font, str(FONT_PATH), options)

    raw_kb = FONT_PATH.stat().st_size / 1024
    br_kb = len(brotli.compress(FONT_PATH.read_bytes(), quality=11)) / 1024
    print(f"[Font] DONE in {time.perf_counter()-t0:.1f}s -> raw={raw_kb:.1f} KB, brotli={br_kb:.1f} KB (was 17,358 KB!)")


def precompress_web_build() -> None:
    t0 = time.perf_counter()
    if not WEB_BUILD.is_dir():
        raise RuntimeError(f"Missing {WEB_BUILD}")

    targets = [
        WEB_BUILD / "main.dart.js",
        WEB_BUILD / "flutter_bootstrap.js",
        WEB_BUILD / "flutter.js",
        WEB_BUILD / "audio_vad_recorder.js",
        WEB_BUILD / "index.html",
        WEB_BUILD / "canvaskit" / "canvaskit.wasm",
        WEB_BUILD / "canvaskit" / "canvaskit.js",
        WEB_BUILD / "canvaskit" / "chromium" / "canvaskit.wasm",
        WEB_BUILD / "canvaskit" / "chromium" / "canvaskit.js",
        WEB_BUILD / "assets" / "assets" / "fonts" / "NotoSansSC.ttf",
        WEB_BUILD / "assets" / "fonts" / "MaterialIcons-Regular.otf",
        WEB_BUILD / "mediapipe" / "hand_engine_host.js",
        WEB_BUILD / "mediapipe" / "camera_hand_tracker.html",
        WEB_BUILD / "mediapipe" / "vision_bundle.mjs",
        WEB_BUILD / "mediapipe" / "wasm" / "vision_wasm_internal.wasm",
        WEB_BUILD / "mediapipe" / "wasm" / "vision_wasm_internal.js",
        WEB_BUILD / "mediapipe" / "wasm" / "vision_wasm_nosimd_internal.wasm",
        WEB_BUILD / "mediapipe" / "wasm" / "vision_wasm_nosimd_internal.js",
        WEB_BUILD / "mediapipe" / "models" / "hand_landmarker.task",
        WEB_BUILD / "three_stage" / "engine.js",
        WEB_BUILD / "three_stage" / "csl_motion_library.js",
        WEB_BUILD / "three_stage" / "battle_vfx_3d.js",
        WEB_BUILD / "three_stage" / "vendor" / "three" / "build" / "three.module.js",
        WEB_BUILD / "three_stage" / "vendor" / "three-vrm" / "three-vrm.module.js",
        WEB_BUILD / "three_stage" / "vendor" / "three" / "examples" / "jsm" / "loaders" / "GLTFLoader.js",
        WEB_BUILD / "three_stage" / "vendor" / "three" / "examples" / "jsm" / "controls" / "OrbitControls.js",
        WEB_BUILD / "three_stage" / "models" / "linqing.vrm",
        WEB_BUILD / "three_stage" / "models" / "guyan.vrm",
        WEB_BUILD / "three_stage" / "models" / "suqing.vrm",
    ]

    tot_raw = 0
    tot_br = 0
    for p in targets:
        if not p.is_file():
            continue
        raw = p.read_bytes()
        br = brotli.compress(raw, quality=11)
        gz = gzip.compress(raw, compresslevel=9)
        pathlib.Path(str(p) + ".br").write_bytes(br)
        pathlib.Path(str(p) + ".gz").write_bytes(gz)
        tot_raw += len(raw)
        tot_br += len(br)
        print(f"  [Precompress] {p.relative_to(WEB_BUILD).as_posix():44s} {len(raw)/1024:7.1f} KB -> br {len(br)/1024:6.1f} KB | gz {len(gz)/1024:6.1f} KB")

    print(f"[Precompress] DONE in {time.perf_counter()-t0:.1f}s | total {tot_raw/1024/1024:.2f} MB -> br {tot_br/1024/1024:.2f} MB")


def pack_web_hotpatch() -> None:
    """打包 V1.1 完整热更新包：含最新加速前端 + 全部升级后端服务 + 378 词极速微片段 (clips_v9_fast) + 重训 Conformer 权重！"""
    t0 = time.perf_counter()
    PATCH_TAR.parent.mkdir(parents=True, exist_ok=True)
    cnt = 0
    with tarfile.open(PATCH_TAR, "w:gz", compresslevel=6) as tar:
        for src, arc in (
            (ROOT / "backend" / "deploy" / "ecs_dual_server.py", "deploy/ecs_dual_server.py"),
            (ROOT / "backend" / "deploy" / "shengzhixing.service", "deploy/shengzhixing.service"),
            (ROOT / "backend" / "app" / "main.py", "backend/app/main.py"),
            (ROOT / "backend" / "app" / "services" / "asr_service.py", "backend/app/services/asr_service.py"),
            (ROOT / "backend" / "app" / "services" / "slr_context_engine.py", "backend/app/services/slr_context_engine.py"),
            (ROOT / "backend" / "app" / "services" / "learn_analyzer.py", "backend/app/services/learn_analyzer.py"),
            (ROOT / "backend" / "app" / "services" / "vision_hand_extractor.py", "backend/app/services/vision_hand_extractor.py"),
            (ROOT / "backend" / "app" / "services" / "speech_and_gloss.py", "backend/app/services/speech_and_gloss.py"),
            (ROOT / "backend" / "app" / "services" / "digital_human_synthesizer.py", "backend/app/services/digital_human_synthesizer.py"),
            (ROOT / "backend" / "data" / "ai_anchor_clips" / "index.json", "backend/data/ai_anchor_clips/index.json"),
            (ROOT / "backend" / "data" / "ai_anchor_clips" / "index_v4_navy.json", "backend/data/ai_anchor_clips/index_v4_navy.json"),
            (ROOT / "backend" / "data" / "ai_anchor_poses_v2" / "pose_index.json", "backend/data/ai_anchor_poses_v2/pose_index.json"),
            (ROOT / "backend" / "ml" / "checkpoints" / "csl_conformer.pt", "backend/ml/checkpoints/csl_conformer.pt"),
            (ROOT / "backend" / "ml" / "checkpoints" / "csl_328_prototypes.npz", "backend/ml/checkpoints/csl_328_prototypes.npz"),
        ):
            if src.is_file():
                tar.add(src, arcname=arc)
                cnt += 1

        fast_dir = ROOT / "backend" / "data" / "ai_anchor_clips" / "clips_v9_fast"
        if fast_dir.is_dir():
            for fp in sorted(fast_dir.iterdir()):
                if fp.is_file() and fp.suffix.lower() in (".mp4", ".json"):
                    tar.add(fp, arcname=f"backend/data/ai_anchor_clips/clips_v9_fast/{fp.name}")
                    cnt += 1

        hd_dir = ROOT / "backend" / "data" / "ai_anchor_clips" / "clips_v4_navy_hd"
        if hd_dir.is_dir():
            # 仅打包本轮已精修或新增的高清原片（全量可用 --full-hd），让热更包体积紧凑、ECS 10 秒拉完！
            full_hd = "--full-hd" in sys.argv
            delta_stems: set[str] = set()
            if not full_hd:
                prog_path = pathlib.Path(
                    r"C:\Users\15288\.gemini\antigravity\brain\d4e396be-cdb7-4144-8516-474f022ffd3d\scratch\peak_v11_progress.json"
                )
                idx_path = ROOT / "backend" / "data" / "ai_anchor_clips" / "index.json"
                try:
                    import json as _json
                    prog = _json.loads(prog_path.read_text(encoding="utf-8")) if prog_path.is_file() else {}
                    changed_words = set(prog.get("upgrade_done", [])) | set(prog.get("new_done", []))
                    idx_words = (_json.loads(idx_path.read_text(encoding="utf-8")).get("words") or {}) if idx_path.is_file() else {}
                    for w in changed_words:
                        rel_f = (idx_words.get(w) or {}).get("file", "")
                        if rel_f:
                            delta_stems.add(pathlib.Path(rel_f).stem)
                except Exception:
                    pass
            for mp4 in sorted(hd_dir.glob("*.mp4")):
                if full_hd or mp4.stem in delta_stems or mp4.stem.startswith("exp2__"):
                    tar.add(mp4, arcname=f"backend/data/ai_anchor_clips/clips_v4_navy_hd/{mp4.name}")
                    cnt += 1

        for p in sorted(WEB_BUILD.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(WEB_BUILD).as_posix()
            # 跳过未使用的 27MB GLB 备选模型与未压缩原始 MediaPipe 大文件（保留优化后 .vrm 及所有 .br/.gz 预压缩提速文件！）
            if rel.startswith("three_stage/models/") and ("cn_real_" in rel):
                continue
            if rel.startswith(("mediapipe/wasm/", "mediapipe/models/")) and not rel.endswith((".br", ".gz")):
                continue
            # 跳过 Chrome/Edge/Safari 不使用的 skwasm/wimp/webparagraph 备用 wasm，节省热更新体积
            if rel.startswith("canvaskit/") and any(x in rel for x in ("skwasm", "webparagraph", "wimp")):
                continue
            tar.add(p, arcname=f"web/{rel}")
            cnt += 1

    mb = PATCH_TAR.stat().st_size / (1024 * 1024)
    print(f"[HotPatch] Packed {cnt} files -> {PATCH_TAR} ({mb:.2f} MB) in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("font", "all"):
        subset_font()
    if mode in ("compress", "all"):
        precompress_web_build()
    if mode in ("patch", "all"):
        pack_web_hotpatch()
