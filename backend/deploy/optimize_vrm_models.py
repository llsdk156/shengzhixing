"""将 mobile_flutter/web/three_stage/models/*.vrm 的超大内嵌 2048px PNG 纹理无损感压至 512px 精简纹理，
并压缩天台背景大图，让 27MB (4分钟) 3D 战斗模型在 1Mbps 带宽下直降 ~9 倍，实现手机端快速进入 3D 舞台！
自动先备份原版高清 VRM 至 scratch/vrm_originals_backup/（绝不丢原始资产）。
"""

from __future__ import annotations

import io
import json
import pathlib
import shutil
import struct
import time
from PIL import Image


ROOT = pathlib.Path(__file__).resolve().parents[2]
THREE_DIR = ROOT / "mobile_flutter" / "web" / "three_stage"
MODELS_DIR = THREE_DIR / "models"
BG_PATH = THREE_DIR / "textures" / "cn_modern_rooftop_bg.jpg"
BACKUP_DIR = pathlib.Path(
    r"C:\Users\15288\.gemini\antigravity\brain\d4e396be-cdb7-4144-8516-474f022ffd3d\scratch\vrm_originals_backup"
)


def _pad4(b: bytes, pad_byte: bytes = b"\x00") -> bytes:
    rem = len(b) % 4
    return b if rem == 0 else b + pad_byte * (4 - rem)


def optimize_glb_textures(src_path: pathlib.Path, dst_path: pathlib.Path, max_dim: int = 512) -> None:
    raw = src_path.read_bytes()
    magic, version, total_len = struct.unpack("<4sII", raw[:12])
    assert magic == b"glTF" and version == 2, f"Not GLB v2: {src_path}"

    jlen, jtype = struct.unpack("<I4s", raw[12:20])
    assert jtype == b"JSON"
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))

    bin_off = 20 + jlen
    blen, btype = struct.unpack("<I4s", raw[bin_off : bin_off + 8])
    assert btype == b"BIN\x00"
    bin_data = raw[bin_off + 8 : bin_off + 8 + blen]

    bvs = gltf.get("bufferViews", [])
    imgs = gltf.get("images", [])
    img_bv_map = {im["bufferView"]: idx for idx, im in enumerate(imgs) if "bufferView" in im}

    # 重建干净 BIN chunk：所有非图片 bufferView 原样保真拷贝，图片 bufferView 缩至 <=max_dim 并高效编码
    new_chunks: list[bytes] = []
    cur_offset = 0
    for bv_idx, bv in enumerate(bvs):
        off = bv.get("byteOffset", 0)
        length = bv["byteLength"]
        chunk = bin_data[off : off + length]

        if bv_idx in img_bv_map:
            im_meta = imgs[img_bv_map[bv_idx]]
            try:
                pil_img = Image.open(io.BytesIO(chunk))
                w, h = pil_img.size
                if max(w, h) > max_dim:
                    scale = max_dim / float(max(w, h))
                    nw = max(16, int(round(w * scale)))
                    nh = max(16, int(round(h * scale)))
                    pil_img = pil_img.resize((nw, nh), Image.Resampling.LANCZOS)

                has_alpha = pil_img.mode in ("RGBA", "LA") or (
                    pil_img.mode == "P" and "transparency" in pil_img.info
                )
                if has_alpha:
                    rgba = pil_img.convert("RGBA")
                    alpha_min = rgba.getchannel("A").getextrema()[0]
                    has_alpha = alpha_min < 250

                out_buf = io.BytesIO()
                if has_alpha:
                    # 带透明通道（头发/睫毛）：保留完整 Alpha，使用高效调色板 PNG 或压缩 PNG
                    rgba.save(out_buf, format="PNG", optimize=True, compress_level=9)
                    im_meta["mimeType"] = "image/png"
                else:
                    # 不透明贴图（服装/皮肤/法线）：高质量 JPEG q80，体积直降 10~20 倍！
                    pil_img.convert("RGB").save(out_buf, format="JPEG", quality=80, optimize=True)
                    im_meta["mimeType"] = "image/jpeg"
                compressed = out_buf.getvalue()
                if len(compressed) < len(chunk):
                    chunk = compressed
            except Exception as exc:
                print(f"  [WARN] img {bv_idx} keep original: {exc}")

        bv["byteOffset"] = cur_offset
        bv["byteLength"] = len(chunk)
        padded = _pad4(chunk, b"\x00")
        new_chunks.append(padded)
        cur_offset += len(padded)

    new_bin = b"".join(new_chunks)
    if gltf.get("buffers"):
        gltf["buffers"][0]["byteLength"] = len(new_bin)

    new_json = _pad4(json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8"), b" ")
    final_len = 12 + 8 + len(new_json) + 8 + len(new_bin)
    header = struct.pack("<4sII", b"glTF", 2, final_len)
    j_hdr = struct.pack("<I4s", len(new_json), b"JSON")
    b_hdr = struct.pack("<I4s", len(new_bin), b"BIN\x00")
    dst_path.write_bytes(header + j_hdr + new_json + b_hdr + new_bin)


def main() -> None:
    t0 = time.perf_counter()
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)

    for fn in ("linqing.vrm", "guyan.vrm", "suqing.vrm"):
        dst = MODELS_DIR / fn
        if not dst.exists():
            continue
        bak = BACKUP_DIR / fn
        if not bak.exists():
            shutil.copy2(dst, bak)
        before_mb = bak.stat().st_size / 1048576
        optimize_glb_textures(bak, dst, max_dim=512)
        after_mb = dst.stat().st_size / 1048576
        print(f"[VRM] {fn:14s}: {before_mb:5.2f} MB -> {after_mb:5.2f} MB (saved {100*(1-after_mb/before_mb):.0f}%)")

    if BG_PATH.exists():
        bg_bak = BACKUP_DIR / BG_PATH.name
        if not bg_bak.exists():
            shutil.copy2(BG_PATH, bg_bak)
        img = Image.open(bg_bak).convert("RGB")
        if img.width > 1280:
            nh = int(round(img.height * (1280.0 / img.width)))
            img = img.resize((1280, nh), Image.Resampling.LANCZOS)
        img.save(BG_PATH, format="JPEG", quality=80, optimize=True, progressive=True)
        print(f"[BG ] {BG_PATH.name}: {bg_bak.stat().st_size/1024:.1f} KB -> {BG_PATH.stat().st_size/1024:.1f} KB")

    print(f"[VRM-Opt] DONE in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
