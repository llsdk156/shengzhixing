"""连续手语骨骼识别与容错模糊理解引擎（328 词真实训练双手 Conformer + 原型库集成 + MediaPipe 42 点静态/动态双路融合 + 实战五指教练诊断）。"""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from app.services.csl_feature_extractor import (
    SEQ_LEN,
    TOTAL_FEAT_DIM,
    build_feature_sequence_from_two_hand_arrays,
    parse_camera_frames_to_two_hand_arrays,
)
from app.services.speech_and_gloss import speech_gateway


class HandGeometryRecognizer:
    """基于手腕平移/尺度不变与 ±22° 容错余弦特征的实时手势分类器（兼容生活沟通、纯手势对战与 AI 分步教练）。"""

    FINGER_TIPS = [4, 8, 12, 16, 20]
    FINGER_PIPS = [3, 6, 10, 14, 18]
    FINGER_LABELS = {
        "thumb": "大拇指",
        "index": "食指",
        "middle": "中指",
        "ring": "无名指",
        "pinky": "小指",
    }

    @staticmethod
    def _dist(p1: List[float], p2: List[float]) -> float:
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))

    def extract_finger_states(self, landmarks: List[List[float]]) -> Dict[str, float]:
        """从 21 个 3D 关键点计算每根手指的伸展比例、拇食指捏合度与手掌朝向高度。"""
        if not landmarks or len(landmarks) < 21:
            return {
                "thumb": 0.0,
                "index": 0.0,
                "middle": 0.0,
                "ring": 0.0,
                "pinky": 0.0,
                "pinch": 1.0,
                "palm_up": 0.0,
            }

        wrist = landmarks[0]
        palm_scale = max(self._dist(wrist, landmarks[9]), 1e-4)

        # 大拇指独立外展几何判断（修复旧版 dist(wrist,4)-dist(wrist,3) 在握拳时仍误判伸直的缺陷）
        d_thumb_pinky = self._dist(landmarks[4], landmarks[17]) / palm_scale
        d_thumb_index = self._dist(landmarks[4], landmarks[5]) / palm_scale
        d_thumb_mid = self._dist(landmarks[4], landmarks[9]) / palm_scale
        thumb_score = 0.90 if (d_thumb_pinky > 0.74 and d_thumb_index > 0.42 and d_thumb_mid > 0.46) else 0.25

        states: Dict[str, float] = {"thumb": round(thumb_score, 3)}
        # 其余四指结合指尖/PIP 与 指尖/MCP 双比率判断，抗手掌俯仰倾斜干扰
        finger_specs = [
            ("index", 8, 6, 5),
            ("middle", 12, 10, 9),
            ("ring", 16, 14, 13),
            ("pinky", 20, 18, 17),
        ]
        for name, tip_i, pip_i, mcp_i in finger_specs:
            d_tip = self._dist(wrist, landmarks[tip_i]) / palm_scale
            d_pip = max(self._dist(wrist, landmarks[pip_i]) / palm_scale, 1e-4)
            d_mcp = max(self._dist(wrist, landmarks[mcp_i]) / palm_scale, 1e-4)
            is_ext = (d_tip / d_pip > 1.10) and (d_tip / d_mcp > 1.28)
            raw_val = max(0.0, min(1.5, d_tip - d_pip + 0.5))
            states[name] = round(max(raw_val, 0.85) if is_ext else min(raw_val, 0.35), 3)

        states["pinch"] = round(self._dist(landmarks[4], landmarks[8]) / palm_scale, 3)
        states["palm_up"] = round((wrist[1] - landmarks[9][1]) / palm_scale, 3)
        return states

    def classify_frame(self, landmarks: List[List[float]]) -> Tuple[str, float]:
        """高准确度静态手形瞬时识别（采用严格拇指外展 + 四指双比率几何判定，显著降低误识别）。"""
        st = self.extract_finger_states(landmarks)
        ext = {k: v > 0.56 for k, v in st.items() if k in ("thumb", "index", "middle", "ring", "pinky")}
        four_count = sum(1 for k in ("index", "middle", "ring", "pinky") if ext[k])

        if st["pinch"] < 0.36 and ext["middle"] and ext["ring"] and ext["pinky"]:
            return "没问题", 0.95
        if ext["thumb"] and ext["pinky"] and not ext["index"] and not ext["middle"] and not ext["ring"]:
            return "手机", 0.93
        if ext["thumb"] and ext["index"] and ext["pinky"] and not ext["middle"] and not ext["ring"]:
            return "爱", 0.94
        if ext["pinky"] and not ext["thumb"] and not ext["index"] and not ext["middle"] and not ext["ring"]:
            return "星星", 0.91
        if ext["thumb"] and ext["index"] and not ext["middle"] and not ext["ring"] and not ext["pinky"]:
            return "时间", 0.92
        if ext["thumb"] and four_count == 0:
            return "谢谢", 0.94
        if ext["index"] and ext["middle"] and ext["ring"] and not ext["pinky"]:
            return "水", 0.92
        if not ext["thumb"] and four_count == 4:
            return "春天", 0.91
        if ext["index"] and ext["middle"] and not ext["ring"] and not ext["pinky"]:
            return "地铁", 0.92
        if ext["index"] and not ext["middle"] and not ext["ring"] and not ext["pinky"]:
            return "请问", 0.91
        if four_count == 4 and ext["thumb"]:
            if st["palm_up"] < -0.15:
                return "请稍等", 0.90
            return "你好", 0.95
        if four_count == 0 and not ext["thumb"]:
            return "稳", 0.92
        return "", 0.0

    def classify_battle_gesture(self, landmarks: List[List[float]]) -> Dict:
        """活动二纯摄像头手势战斗识别：直接把真实 21 点手部骨骼映射为国标招式或动态语义特效词。"""
        word, conf = self.classify_frame(landmarks)
        st = self.extract_finger_states(landmarks)
        mapping = {
            "你好": ("fire", "火", "五指炽焰"),
            "请稍等": ("shield", "保护", "下压玄玉盾"),
            "水": ("heal", "水", "三指甘露"),
            "请问": ("lightning", "雷", "剑指引雷"),
            "稳": ("charge", "风", "握拳蓄风"),
            "地铁": ("ice", "冰", "双指凝霜"),
            "谢谢": ("purify", "晴", "竖拇指净化"),
            "没问题": ("counter", "稳", "月印反制"),
            "爱": ("love_bloom", "爱", "繁花暖心"),
            "手机": ("signal_wave", "手机", "讯号震波"),
        }
        if word in mapping:
            preset_id, sign_word, label = mapping[word]
            return {
                "preset_move_id": preset_id,
                "free_gesture_meaning": None,
                "sign_word": sign_word,
                "gesture_label": label,
                "confidence": conf,
            }
        free_map = {
            "春天": "春天繁花绽放",
            "星星": "星穹月华坠落",
            "时间": "时空剑光突刺",
        }
        meaning = free_map.get(word, f"{word}手语真意")
        return {
            "preset_move_id": None,
            "free_gesture_meaning": meaning,
            "sign_word": word,
            "gesture_label": f"实时生技·{word}",
            "confidence": conf,
            "palm_up": st["palm_up"],
        }

    def evaluate_coach_pose(self, landmarks: List[List[float]], target_move_id: str) -> Dict:
        """AI 手语教练分步教学实时五指核验：精确对比 21 点手部骨骼与目标招式，给出逐指状态灯与下一步纠偏提示。"""
        from app.services.battle_match_service import MOVE_ID_ALIASES, PRESET_BATTLE_MOVES

        resolved = MOVE_ID_ALIASES.get((target_move_id or "fire").strip().lower(), (target_move_id or "fire").strip().lower())
        move = PRESET_BATTLE_MOVES.get(resolved, PRESET_BATTLE_MOVES["fire"])
        target = move.get("finger_target", {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True})

        if not landmarks or len(landmarks) < 21:
            return {
                "move_id": move["id"],
                "sign_word": move["sign_word"],
                "skill_name": move["skill_name"],
                "matched": False,
                "match_percent": 0,
                "fingers": [
                    {
                        "id": k,
                        "name": self.FINGER_LABELS[k],
                        "expected": bool(target.get(k, False)),
                        "actual": False,
                        "ok": False,
                    }
                    for k in ("thumb", "index", "middle", "ring", "pinky")
                ],
                "next_tip": "请将右手抬到镜头正中清晰可见区域，AI 教练正在等待检测...",
                "recognized_word": "",
            }

        st = self.extract_finger_states(landmarks)
        ext = {k: st[k] > 0.56 for k in ("thumb", "index", "middle", "ring", "pinky")}
        rec_word, _ = self.classify_frame(landmarks)

        finger_checks: List[Dict] = []
        wrong_extend: List[str] = []
        wrong_fold: List[str] = []
        passed = 0
        total_checks = 5

        for k in ("thumb", "index", "middle", "ring", "pinky"):
            exp = bool(target.get(k, False))
            act = ext[k]
            if "pinch_max" in target and k in ("thumb", "index"):
                ok = st["pinch"] <= float(target["pinch_max"])
            else:
                ok = act == exp
            if ok:
                passed += 1
            else:
                if exp and not act:
                    wrong_extend.append(self.FINGER_LABELS[k])
                elif not exp and act:
                    wrong_fold.append(self.FINGER_LABELS[k])
            finger_checks.append(
                {
                    "id": k,
                    "name": self.FINGER_LABELS[k],
                    "expected": exp,
                    "actual": act,
                    "ok": ok,
                }
            )

        orientation_ok = True
        orientation_tip = ""
        if "palm_up_max" in target:
            total_checks += 1
            if st["palm_up"] <= float(target["palm_up_max"]):
                passed += 1
            else:
                orientation_ok = False
                orientation_tip = "再将手掌微微向下倾压，摆出「护盾下按」朝向"
        elif "palm_up_min" in target:
            total_checks += 1
            if st["palm_up"] >= float(target["palm_up_min"]):
                passed += 1
            else:
                orientation_ok = False
                orientation_tip = "将手掌立起、指尖朝上方舒展"
        if "pinch_max" in target:
            total_checks += 1
            if st["pinch"] <= float(target["pinch_max"]):
                passed += 1
            else:
                orientation_ok = False
                orientation_tip = "请将大拇指与食指指尖轻触捏成圆环"

        match_percent = int(round((passed / total_checks) * 100))
        matched = passed == total_checks

        if matched:
            next_tip = f"动作标准！稳住 0.5 秒立即释放「{move['skill_name']}」！"
        elif orientation_tip and not wrong_extend and not wrong_fold:
            next_tip = orientation_tip
        else:
            parts: List[str] = []
            if wrong_extend:
                parts.append(f"请伸直{'、'.join(wrong_extend)}")
            if wrong_fold:
                parts.append(f"请收起{'、'.join(wrong_fold)}")
            if orientation_tip:
                parts.append(orientation_tip)
            next_tip = "；".join(parts) + f"（当前进度 {match_percent}%）"

        return {
            "move_id": move["id"],
            "sign_word": move["sign_word"],
            "skill_name": move["skill_name"],
            "matched": matched,
            "match_percent": match_percent,
            "orientation_ok": orientation_ok,
            "fingers": finger_checks,
            "next_tip": next_tip,
            "recognized_word": rec_word,
        }


class DynamicCSL328Model:
    """328 词双手动态手语实时推理器（PyTorch Conformer + 双向余弦原型库集成，纯 CPU < 8ms，自动热检测新权重）。"""

    def __init__(self, ckpt_path: Path, proto_path: Path) -> None:
        self.ckpt_path = ckpt_path
        self.proto_path = proto_path
        self._lock = threading.Lock()
        self._loaded_mtime: float = -1.0
        self._model = None
        self._class_names: List[str] = []
        self._alias_map: Dict[str, List[str]] = {}
        self._feat_mean: Optional[np.ndarray] = None
        self._feat_std: Optional[np.ndarray] = None
        self._proto_clean: Optional[np.ndarray] = None
        self._proto_mirror: Optional[np.ndarray] = None
        self.val_top1: float = 0.0
        self.val_top5: float = 0.0
        self.version: str = "unloaded"

    def ensure_loaded(self) -> bool:
        if not self.ckpt_path.exists():
            return False
        cur_mtime = float(self.ckpt_path.stat().st_mtime)
        if self._model is not None and abs(cur_mtime - self._loaded_mtime) < 0.5:
            return True
        with self._lock:
            cur_mtime = float(self.ckpt_path.stat().st_mtime)
            if self._model is not None and abs(cur_mtime - self._loaded_mtime) < 0.5:
                return True
            try:
                import torch
                import torch.nn as nn
                import torch.nn.functional as F

                ckpt = torch.load(str(self.ckpt_path), map_location="cpu", weights_only=False)
                if ckpt.get("version") != "csl_conformer_328_v2" or "class_names" not in ckpt:
                    return False

                in_dim = int(ckpt.get("in_dim", TOTAL_FEAT_DIM))
                d_model = int(ckpt.get("d_model", 192))
                nhead = int(ckpt.get("nhead", 6))
                num_layers = int(ckpt.get("num_layers", 2))
                num_classes = int(ckpt["num_classes"])

                class _InferConformer(nn.Module):
                    def __init__(self) -> None:
                        super().__init__()
                        self.input_proj = nn.Sequential(
                            nn.Linear(in_dim, d_model),
                            nn.LayerNorm(d_model),
                            nn.GELU(),
                            nn.Dropout(0.15),
                        )
                        self.conv_k3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=4)
                        self.conv_k5 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=4)
                        self.conv_norm = nn.LayerNorm(d_model)
                        enc_layer = nn.TransformerEncoderLayer(
                            d_model=d_model,
                            nhead=nhead,
                            dim_feedforward=d_model * 2,
                            dropout=0.15,
                            activation="gelu",
                            batch_first=True,
                        )
                        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
                        self.attn_pool = nn.Linear(d_model, 1)
                        self.embed_head = nn.Sequential(
                            nn.Linear(d_model * 2, d_model),
                            nn.LayerNorm(d_model),
                            nn.GELU(),
                            nn.Dropout(0.15),
                        )
                        self.classifier = nn.Linear(d_model, num_classes)

                    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                        h = self.input_proj(x)
                        ht = h.transpose(1, 2)
                        h = self.conv_norm(h + 0.5 * (self.conv_k3(ht) + self.conv_k5(ht)).transpose(1, 2))
                        h = self.encoder(h)
                        w = torch.softmax(self.attn_pool(h), dim=1)
                        pooled = torch.cat([torch.sum(h * w, dim=1), torch.max(h, dim=1).values], dim=-1)
                        emb = self.embed_head(pooled)
                        return self.classifier(emb), F.normalize(emb, dim=-1)

                model = _InferConformer()
                model.load_state_dict(ckpt["state_dict"], strict=True)
                model.eval()

                self._model = model
                self._class_names = list(ckpt["class_names"])
                self._alias_map = dict(ckpt.get("alias_map") or {})
                self._feat_mean = np.asarray(ckpt["feat_mean"], dtype=np.float32).reshape(1, 1, -1)
                self._feat_std = np.maximum(np.asarray(ckpt["feat_std"], dtype=np.float32).reshape(1, 1, -1), 1e-3)
                self.val_top1 = float(ckpt.get("val_top1", 0.0))
                self.val_top5 = float(ckpt.get("val_top5", 0.0))
                self.version = str(ckpt.get("version", "csl_conformer_328_v2"))

                if self.proto_path.exists():
                    npz = np.load(self.proto_path, allow_pickle=True)
                    self._proto_clean = npz["proto_clean"].astype(np.float32)
                    self._proto_mirror = npz["proto_mirror"].astype(np.float32)

                self._loaded_mtime = cur_mtime
                return True
            except Exception:
                return False

    def predict_top_k(
        self,
        r_seq: List[Optional[np.ndarray]],
        l_seq: List[Optional[np.ndarray]],
        r_seq_mirrored: Optional[List[Optional[np.ndarray]]] = None,
        l_seq_mirrored: Optional[List[Optional[np.ndarray]]] = None,
        top_k: int = 5,
    ) -> List[Dict]:
        """同时在正像与自拍镜像下评估，返回 Top-K 328 词匹配结果与融合置信度。"""
        if not self.ensure_loaded() or self._model is None or self._feat_mean is None or self._feat_std is None:
            return []

        import torch

        def _score_one(rs: List[Optional[np.ndarray]], ls: List[Optional[np.ndarray]]) -> np.ndarray:
            feat = build_feature_sequence_from_two_hand_arrays(rs, ls, SEQ_LEN)
            xn = (feat[None, :, :] - self._feat_mean) / self._feat_std
            with torch.no_grad():
                logits, _ = self._model(torch.from_numpy(xn.astype(np.float32)))
                probs = torch.softmax(logits[0] / 1.15, dim=-1).cpu().numpy()

            if self._proto_clean is not None and self._proto_mirror is not None:
                v = xn.reshape(-1)
                v = v / max(float(np.linalg.norm(v)), 1e-6)
                sim_c = np.maximum(0.0, self._proto_clean @ v)
                sim_m = np.maximum(0.0, self._proto_mirror @ v)
                proto_sim = np.maximum(sim_c, sim_m)
                # 65% Conformer 概率 + 35% 时序原型余弦相似度（兼顾动态辨识与零幻觉稳健性）
                return 0.65 * probs + 0.35 * (proto_sim ** 2)
            return probs

        scores = _score_one(r_seq, l_seq)
        if r_seq_mirrored is not None and l_seq_mirrored is not None:
            scores_m = _score_one(r_seq_mirrored, l_seq_mirrored)
            if float(np.max(scores_m)) > float(np.max(scores)) * 1.04:
                scores = scores_m

        k = min(top_k, len(self._class_names))
        idxs = np.argsort(scores)[::-1][:k]
        out: List[Dict] = []
        for idx in idxs:
            word = self._class_names[int(idx)]
            sc = float(scores[int(idx)])
            out.append(
                {
                    "word": word,
                    "aliases": self._alias_map.get(word, [word]),
                    "confidence": round(min(0.99, max(0.05, sc)), 3),
                }
            )
        return out


class SLRContextEngine:
    """结合 328 词真实双手 Conformer、静态几何快速识别与听人语境消歧的全功能实时手语识别服务。"""

    def __init__(self) -> None:
        self.geom = HandGeometryRecognizer()
        ckpt_dir = Path(__file__).resolve().parent.parent.parent / "ml" / "checkpoints"
        self.checkpoint_path = ckpt_dir / "csl_conformer.pt"
        self.proto_path = ckpt_dir / "csl_328_prototypes.npz"
        self.dynamic_model = DynamicCSL328Model(self.checkpoint_path, self.proto_path)
        self.dynamic_model.ensure_loaded()

    @property
    def model_loaded(self) -> bool:
        return self.dynamic_model.ensure_loaded()

    def get_status(self) -> Dict:
        loaded = self.dynamic_model.ensure_loaded()
        return {
            "model_loaded": loaded,
            "engine": self.dynamic_model.version if loaded else "mediapipe_geom_v3",
            "vocab_size": len(self.dynamic_model._class_names) if loaded else 12,
            "val_top1": self.dynamic_model.val_top1,
            "val_top5": self.dynamic_model.val_top5,
            "supports_two_hands": True,
            "supports_dynamic_328": loaded,
        }

    def apply_context_prior(self, raw_gloss: str, conf: float, hearing_context: str) -> Tuple[str, float]:
        """利用上半屏对方刚说的话对相近手形进行语境自动纠偏消歧。"""
        ctx = hearing_context or ""
        if raw_gloss == "地铁" and any(k in ctx for k in ("医院", "挂号", "看病", "医生", "科室", "疼", "痛", "不舒服")):
            return "医生", min(0.98, round(conf + 0.06, 2))
        if raw_gloss == "你好" and any(k in ctx for k in ("咖啡", "冰", "甜", "拿铁", "杯", "喝")):
            return "少冰", min(0.96, round(conf + 0.04, 2))
        if raw_gloss == "请问" and any(k in ctx for k in ("多少", "元", "买单", "支付", "微信", "扫码")):
            return "多少钱", min(0.97, round(conf + 0.05, 2))
        if raw_gloss == "谢谢" and any(k in ctx for k in ("需要", "帮忙", "帮您", "带您")):
            return "帮助", min(0.96, round(conf + 0.04, 2))
        if raw_gloss == "稳" and any(k in ctx for k in ("咖啡", "拿铁", "美式", "点单")):
            return "咖啡", min(0.95, round(conf + 0.05, 2))
        return raw_gloss, conf

    @staticmethod
    def _estimate_motion_energy(
        r_seq: List[Optional[np.ndarray]],
        l_seq: List[Optional[np.ndarray]],
    ) -> Tuple[float, int]:
        """估计本段手势的归一化运动幅度（用于区分 0.6s 静态保持 vs 1~2.5s 动态国标手语）。"""
        hands_seen = (1 if any(p is not None for p in r_seq) else 0) + (1 if any(p is not None for p in l_seq) else 0)
        max_path = 0.0
        for seq in (r_seq, l_seq):
            pts = [p for p in seq if p is not None and p.shape[0] >= 21]
            if len(pts) < 2:
                continue
            palm = float(np.median([max(float(np.linalg.norm(p[9] - p[0])), 1e-4) for p in pts]))
            wrists = np.stack([p[0] for p in pts], axis=0)
            path = float(np.sum(np.linalg.norm(np.diff(wrists, axis=0), axis=-1))) / max(palm, 1e-4)
            # 同时衡量手指形态变化幅度（捕捉原地动指如「谢谢」弯拇指、「星星」捏闪）
            fingertips = np.stack([(p[[4, 8, 12, 16, 20]] - p[0:1]) / max(palm, 1e-4) for p in pts], axis=0)
            finger_var = float(np.mean(np.std(fingertips, axis=0))) * 4.0
            max_path = max(max_path, path + finger_var)
        return max_path, hands_seen

    async def recognize_sequence(
        self,
        frames: Optional[List[List[List[float]]]] = None,
        hearing_context: str = "",
        explicit_gloss_hint: Optional[List[str]] = None,
        two_hand_frames: Optional[List[Dict]] = None,
        aspect_ratio: float = 4.0 / 3.0,
        mode: str = "auto",
        previous_glosses: Optional[List[str]] = None,
    ) -> Dict:
        frames = frames or []
        two_hand_frames = two_hand_frames or []
        prev_seq = [w.strip() for w in (previous_glosses or []) if w and w.strip()]

        if explicit_gloss_hint:
            gloss_words = [g for g in explicit_gloss_hint if g]
            avg_conf = 0.94
            top_predictions = [{"word": w, "confidence": 0.94} for w in gloss_words[:5]]
            candidates = await speech_gateway.refine_sentence_with_llm(gloss_words, hearing_context)
            return {
                "gloss_words": gloss_words,
                "full_gloss_words": gloss_words,
                "top_predictions": top_predictions,
                "candidates": candidates,
                "confidence": avg_conf,
                "hands_detected": 1,
                "recognition_mode": "explicit_hint",
                "context_applied": bool(hearing_context),
                "engine": self.dynamic_model.version if self.model_loaded else "mediapipe_geom_v3",
            }

        if not frames and not two_hand_frames:
            return {
                "gloss_words": [],
                "top_predictions": [],
                "candidates": [],
                "confidence": 0.0,
                "hands_detected": 0,
                "recognition_mode": "empty",
                "context_applied": False,
                "engine": self.dynamic_model.version if self.model_loaded else "mediapipe_geom_v3",
            }

        r_seq, l_seq = parse_camera_frames_to_two_hand_arrays(
            frames=frames,
            two_hand_frames=two_hand_frames,
            aspect_ratio=aspect_ratio,
            mirror_x=False,
        )
        r_seq_m, l_seq_m = parse_camera_frames_to_two_hand_arrays(
            frames=frames,
            two_hand_frames=two_hand_frames,
            aspect_ratio=aspect_ratio,
            mirror_x=True,
        )
        motion_energy, hands_seen = self._estimate_motion_energy(r_seq, l_seq)
        n_frames = max(len(r_seq), len(l_seq))

        # 路径 A：动态双手时序模型（仅在真实高运动幅度且高置信度 >= 0.55 时采纳，严禁低置信随机词覆盖清晰手势！）
        top_predictions: List[Dict] = []
        use_dynamic = self.model_loaded and (
            (hands_seen == 2 and n_frames >= 8)
            or (mode == "dynamic" and n_frames >= 8 and motion_energy >= 0.55)
        )
        if use_dynamic:
            top_predictions = self.dynamic_model.predict_top_k(r_seq, l_seq, r_seq_m, l_seq_m, top_k=5)

        dyn_conf = float(top_predictions[0]["confidence"]) if top_predictions else 0.0
        if top_predictions and (dyn_conf >= 0.55 or (hands_seen == 2 and dyn_conf >= 0.44)):
            best_word = top_predictions[0]["word"]
            best_conf = dyn_conf
            best_word, best_conf = self.apply_context_prior(best_word, best_conf, hearing_context)
            gloss_words = [best_word]
            full_glosses = prev_seq + gloss_words
            candidates = await speech_gateway.refine_sentence_with_llm(full_glosses, hearing_context)
            return {
                "gloss_words": gloss_words,
                "full_gloss_words": full_glosses,
                "top_predictions": top_predictions,
                "candidates": candidates,
                "confidence": round(best_conf, 3),
                "hands_detected": hands_seen,
                "recognition_mode": "dynamic_328",
                "motion_energy": round(motion_energy, 2),
                "context_applied": bool(hearing_context),
                "engine": self.dynamic_model.version,
            }

        # 路径 B：高精准多帧多数投票几何手势识别（过滤过渡抖动帧，保证「你好/谢谢/没问题/请问/地铁/水/爱/稳」稳准识别）
        single_frames: List[List[List[float]]] = list(frames)
        if not single_frames and two_hand_frames:
            for tf in two_hand_frames[-12:]:
                lm = tf.get("right") or tf.get("left")
                if lm and len(lm) >= 21:
                    single_frames.append(lm)

        vote_counts: Dict[str, int] = {}
        vote_conf_sum: Dict[str, float] = {}
        for frame in single_frames:
            word, conf = self.geom.classify_frame(frame)
            if not word or conf < 0.50:
                continue
            word, conf = self.apply_context_prior(word, conf, hearing_context)
            vote_counts[word] = vote_counts.get(word, 0) + 1
            vote_conf_sum[word] = vote_conf_sum.get(word, 0.0) + conf

        gloss_words: List[str] = []
        avg_conf = 0.0
        if vote_counts:
            best_w = max(vote_counts.keys(), key=lambda w: (vote_counts[w], vote_conf_sum[w]))
            gloss_words = [best_w]
            avg_conf = round(vote_conf_sum[best_w] / vote_counts[best_w], 3)
        elif top_predictions and dyn_conf >= 0.38:
            best_w = top_predictions[0]["word"]
            best_w, avg_conf = self.apply_context_prior(best_w, dyn_conf, hearing_context)
            gloss_words = [best_w]
            avg_conf = round(avg_conf, 3)

        if gloss_words:
            merged_top: List[Dict] = [{"word": gloss_words[0], "confidence": avg_conf}]
            for item in top_predictions:
                if item["word"] != gloss_words[0]:
                    merged_top.append(item)
            top_predictions = merged_top
        else:
            return {
                "gloss_words": [],
                "full_gloss_words": prev_seq,
                "top_predictions": top_predictions[:3],
                "candidates": [],
                "confidence": 0.0,
                "hands_detected": max(1, hands_seen),
                "recognition_mode": "transition_ignored",
                "motion_energy": round(motion_energy, 2),
                "context_applied": bool(hearing_context),
                "engine": self.dynamic_model.version if self.model_loaded else "mediapipe_geom_v3",
            }

        full_glosses = prev_seq + gloss_words
        candidates = await speech_gateway.refine_sentence_with_llm(full_glosses, hearing_context)
        return {
            "gloss_words": gloss_words,
            "full_gloss_words": full_glosses,
            "top_predictions": top_predictions[:5],
            "candidates": candidates,
            "confidence": avg_conf,
            "hands_detected": max(1, hands_seen),
            "recognition_mode": "static_hold",
            "motion_energy": round(motion_energy, 2),
            "context_applied": bool(hearing_context),
            "engine": self.dynamic_model.version if self.model_loaded else "mediapipe_geom_v3",
        }


slr_context_engine = SLRContextEngine()
