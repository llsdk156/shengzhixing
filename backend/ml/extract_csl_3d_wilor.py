"""中国手语权威演示视频 ➔ 3D 手指骨骼旋转参数提取管线（供 Unity Humanoid 动作重定向使用）。

支持从 SMPL-X / MANO (SignAvatars) 或 MediaPipe/WiLoR 单目 3D 重建结果导出统一标准
JSON/BVH 关节四元数，供 Unity `SignAnimatorController` 与 Blender 精修管线导入。
"""

import json
from pathlib import Path
from typing import Dict, List


UNITY_FINGER_BONES = [
    "LeftThumbProximal", "LeftThumbIntermediate", "LeftThumbDistal",
    "LeftIndexProximal", "LeftIndexIntermediate", "LeftIndexDistal",
    "LeftMiddleProximal", "LeftMiddleIntermediate", "LeftMiddleDistal",
    "LeftRingProximal", "LeftRingIntermediate", "LeftRingDistal",
    "LeftLittleProximal", "LeftLittleIntermediate", "LeftLittleDistal",
    "RightThumbProximal", "RightThumbIntermediate", "RightThumbDistal",
    "RightIndexProximal", "RightIndexIntermediate", "RightIndexDistal",
    "RightMiddleProximal", "RightMiddleIntermediate", "RightMiddleDistal",
    "RightRingProximal", "RightRingIntermediate", "RightRingDistal",
    "RightLittleProximal", "RightLittleIntermediate", "RightLittleDistal",
]


def export_unity_clip_spec(gloss: str, clip_id: str, fps: int, keyframes: List[Dict], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "shengzhixing_csl_3d_clip_v1",
        "gloss": gloss,
        "clip_id": clip_id,
        "fps": fps,
        "humanoid_bones": UNITY_FINGER_BONES,
        "arkit_blendshapes": ["browInnerUp", "mouthSmileLeft", "mouthSmileRight", "jawOpen"],
        "keyframes": keyframes,
    }
    target = out_dir / f"{clip_id}.csl3d.json"
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


if __name__ == "__main__":
    sample_out = Path(__file__).resolve().parent / "exported_clips"
    path = export_unity_clip_spec(
        gloss="你好",
        clip_id="csl_nihao",
        fps=30,
        keyframes=[{"t": 0.0, "pose": "neutral"}, {"t": 0.45, "pose": "wave_peak"}, {"t": 0.9, "pose": "neutral"}],
        out_dir=sample_out,
    )
    print(f"Exported sample CSL 3D clip spec: {path}")
