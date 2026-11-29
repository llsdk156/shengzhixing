"""将「声之形」打包为 ~350MB 纯净阿里云 ECS 生产发布包（output/builds/shengzhixing_ecs_bundle.tar.gz）。
自动排除 5.4GB CUDA .venv、2.2GB Android build、1.8GB Unity Library 与旧版废弃视频，仅含线上真实必需资产。
"""

from __future__ import annotations

import io
import pathlib
import tarfile
import time


ROOT = pathlib.Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
WEB_BUILD = ROOT / "mobile_flutter" / "build" / "web"
OUT_DIR = ROOT / "output" / "builds"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_TAR = OUT_DIR / "shengzhixing_ecs_bundle.tar.gz"


def _add_file_lf_safe(tar: tarfile.TarFile, src: pathlib.Path, arcname: str) -> None:
    if src.suffix in (".sh", ".service", ".conf", ".txt"):
        raw = src.read_bytes().replace(b"\r\n", b"\n")
        info = tar.gettarinfo(str(src), arcname=arcname)
        info.size = len(raw)
        if src.suffix == ".sh":
            info.mode = 0o755
        tar.addfile(info, io.BytesIO(raw))
    else:
        tar.add(src, arcname=arcname)


def _add_path(tar: tarfile.TarFile, src: pathlib.Path, arc_prefix: str) -> int:
    if not src.exists():
        print(f"  [SKIP missing] {src}")
        return 0
    cnt = 0
    if src.is_file():
        _add_file_lf_safe(tar, src, arc_prefix)
        return 1
    for p in sorted(src.rglob("*")):
        if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo", ".tmp"):
            continue
        if p.is_file():
            rel = p.relative_to(src).as_posix()
            _add_file_lf_safe(tar, p, f"{arc_prefix}/{rel}")
            cnt += 1
    return cnt


def main() -> None:
    t0 = time.perf_counter()
    if not WEB_BUILD.exists():
        raise RuntimeError("请先执行 flutter build web --release 生成 mobile_flutter/build/web")

    print(f"[Pack-ECS] Packing lean production bundle -> {OUT_TAR}")
    total_files = 0
    with tarfile.open(OUT_TAR, "w:gz", compresslevel=5) as tar:
        # 1. 后端源码与部署脚本
        total_files += _add_path(tar, BACKEND / "app", "backend/app")
        total_files += _add_path(tar, BACKEND / "deploy", "deploy")
        # 2. 328 词双手动态手语识别模型权重
        total_files += _add_path(tar, BACKEND / "ml" / "checkpoints", "backend/ml/checkpoints")
        # 3. 线上真实使用的原创 AI 手语资产（315 词高清 + 315 词 28fps 秒播微片段 + 待机 + 底图 + 索引）
        dh = BACKEND / "data" / "ai_anchor_clips"
        for fname in ("index.json", "index_v4_navy.json", "idle_v4_navy_hd.mp4", "ref_female_01_navy_576.png"):
            total_files += _add_path(tar, dh / fname, f"backend/data/ai_anchor_clips/{fname}")
        total_files += _add_path(tar, dh / "clips_v4_navy_hd", "backend/data/ai_anchor_clips/clips_v4_navy_hd")
        total_files += _add_path(tar, dh / "clips_v9_fast", "backend/data/ai_anchor_clips/clips_v9_fast")
        total_files += _add_path(tar, BACKEND / "data" / "ai_anchor_poses" / "pose_index.json", "backend/data/ai_anchor_poses/pose_index.json")
        # 4. 已编译好的 Flutter Web 前端成品（含离线 MediaPipe 42 点追踪 + 3D VRM 场景 + VAD 收音）
        total_files += _add_path(tar, WEB_BUILD, "web")

    mb = OUT_TAR.stat().st_size / (1024 * 1024)
    print(f"[Pack-ECS] DONE! {total_files} files | {mb:.1f} MB | elapsed={time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
