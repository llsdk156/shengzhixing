"""学习实验室分析服务：
1. 输入文字 ➔ 逐手势拆解教学卡片（联动深藏青主播林清慢放示范）；
2. 上传手势视频 / 实时摄像头双手序列 ➔ 速度谷值自动切分 + 双手时序识别与静态几何多数投票融合，输出整句、Top-3 候选、清晰度/连贯度与逐势改写建议；
3. 上传单张手势图 / 摄像头帧 ➔ 逐指伸展度与手形规则核验，输出 0~100 综合评分、全中文五指达标清单、重点偏差指与一步纠正要领。
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np

from app.services.csl_feature_extractor import parse_camera_frames_to_two_hand_arrays
from app.services.slr_context_engine import HandGeometryRecognizer, slr_context_engine
from app.services.speech_and_gloss import CSL_LEXICON, gloss_translator


FINGER_ORDER: Tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")
FINGER_ZH: Dict[str, str] = {
    "thumb": "大拇指",
    "index": "食指",
    "middle": "中指",
    "ring": "无名指",
    "pinky": "小指",
}

# 高频国标静态/定格手形五指规则库（true=需舒展伸直，false=需自然收拢）
TARGET_HANDSHAPE_RULES: Dict[str, Dict] = {
    "你好": {
        "fingers": {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True},
        "palm_up_min": -0.10,
        "tip": "五指自然并拢平展，掌心微朝前方，举至右肩侧高度轻柔微摆。",
    },
    "您好": {
        "fingers": {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True},
        "palm_up_min": -0.10,
        "tip": "五指并拢舒展，掌心朝前举至肩侧，配合微笑微欠身。",
    },
    "再见": {
        "fingers": {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True},
        "tip": "五指并拢舒展，掌心朝向对方，手腕放松左右轻摆。",
    },
    "火": {
        "fingers": {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True},
        "tip": "五指充分舒展微张，掌心朝前平稳向上推进。",
    },
    "谢谢": {
        "fingers": {"thumb": True, "index": False, "middle": False, "ring": False, "pinky": False},
        "tip": "大拇指清晰立起并向对方轻弯点动两次，其余四指自然轻握掌心。",
    },
    "感谢": {
        "fingers": {"thumb": True, "index": False, "middle": False, "ring": False, "pinky": False},
        "tip": "大拇指竖直立起轻弯两次，其余四指收拢贴合掌心。",
    },
    "晴": {
        "fingers": {"thumb": True, "index": False, "middle": False, "ring": False, "pinky": False},
        "tip": "大拇指清晰立起，其余四指轻拢掌心，神情舒展自然。",
    },
    "没问题": {
        "fingers": {"thumb": True, "index": False, "middle": True, "ring": True, "pinky": True},
        "pinch_max": 0.36,
        "tip": "大拇指与食指指尖轻捏形成清晰圆环，中指、无名指与小指保持舒展挺直。",
    },
    "不客气": {
        "fingers": {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True},
        "tip": "五指舒展自然，掌心向前在胸前右侧轻柔外展摆动。",
    },
    "没关系": {
        "fingers": {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True},
        "tip": "五指平展，掌心向下由胸前向两侧轻松抚平展开。",
    },
    "地铁": {
        "fingers": {"thumb": False, "index": True, "middle": True, "ring": False, "pinky": False},
        "tip": "食指与中指清晰伸直并拢（或微张呈双指势），大拇指、无名指与小指收拢掌心。",
    },
    "医生": {
        "fingers": {"thumb": False, "index": True, "middle": True, "ring": False, "pinky": False},
        "tip": "食指与中指并拢伸直如搭脉手形，其余三指轻收贴合掌心。",
    },
    "冰": {
        "fingers": {"thumb": False, "index": True, "middle": True, "ring": False, "pinky": False},
        "tip": "仅伸直食指与中指，其余三指收拢至掌心。",
    },
    "请问": {
        "fingers": {"thumb": False, "index": True, "middle": False, "ring": False, "pinky": False},
        "tip": "食指清晰伸直向前微引，其余四指自然收拢，配合微抬眉询问神态。",
    },
    "雷": {
        "fingers": {"thumb": False, "index": True, "middle": False, "ring": False, "pinky": False},
        "tip": "单伸食指挺直指向斜上方，其余四指稳握掌心。",
    },
    "爱": {
        "fingers": {"thumb": True, "index": True, "middle": False, "ring": False, "pinky": True},
        "tip": "大拇指、食指与小指同时清晰舒展，中指与无名指轻收贴向掌心。",
    },
    "手机": {
        "fingers": {"thumb": True, "index": False, "middle": False, "ring": False, "pinky": True},
        "tip": "比出清晰「6」字电话手形：大拇指与小指充分张开，中间三指自然握拢。",
    },
    "电话": {
        "fingers": {"thumb": True, "index": False, "middle": False, "ring": False, "pinky": True},
        "tip": "大拇指与小指充分展开置于耳腮侧，中间三指握拢。",
    },
    "水": {
        "fingers": {"thumb": False, "index": True, "middle": True, "ring": True, "pinky": False},
        "tip": "食指、中指、无名指三指清晰伸直，大拇指与小指自然收拢相抵。",
    },
    "请稍等": {
        "fingers": {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True},
        "palm_up_max": -0.05,
        "tip": "五指平展伸直，掌心向下在胸前平稳轻压示意稍等。",
    },
    "保护": {
        "fingers": {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True},
        "tip": "五指并拢平展，掌心向下平稳下压形成护盾姿态。",
    },
    "稳": {
        "fingers": {"thumb": False, "index": False, "middle": False, "ring": False, "pinky": False},
        "tip": "五指紧实自然收握成圆润拳形，手腕端正平稳。",
    },
    "风": {
        "fingers": {"thumb": False, "index": False, "middle": False, "ring": False, "pinky": False},
        "tip": "五指收握成实拳蓄势，手腕稳住不要松散漏指。",
    },
    "星星": {
        "fingers": {"thumb": False, "index": False, "middle": False, "ring": False, "pinky": True},
        "tip": "小指清晰竖直伸展，其余四指自然收握掌心。",
    },
    "时间": {
        "fingers": {"thumb": True, "index": True, "middle": False, "ring": False, "pinky": False},
        "tip": "大拇指与食指清晰伸展张开，中指、无名指与小指自然收拢。",
    },
    "春天": {
        "fingers": {"thumb": False, "index": True, "middle": True, "ring": True, "pinky": True},
        "tip": "食指、中指、无名指、小指四指齐整伸直，大拇指内收贴向掌心。",
    },
}


class LearnAnalyzer:
    def __init__(self) -> None:
        self.geom = HandGeometryRecognizer()

    def breakdown_text(self, text: str) -> Dict:
        translated = gloss_translator.translate(text)
        steps = []
        for idx, item in enumerate(translated["gloss_sequence"]):
            steps.append(
                {
                    "step_index": idx + 1,
                    "gloss": item["gloss"],
                    "clip_id": item["clip_id"],
                    "duration_sec": item["duration_sec"],
                    "is_fingerspell": item["is_fingerspell"],
                    "handshape": item["handshape"],
                    "location": item["location"],
                    "motion": item["motion"],
                    "expression": item["expression"],
                    "recommended_angles": [0, -45, 45, 90],
                }
            )
        return {
            "original": text,
            "grammar_note": translated["grammar_note"],
            "total_steps": len(steps),
            "steps": steps,
        }

    def _vote_static_segment(
        self,
        start_f: int,
        end_f: int,
        has_two: bool,
        frame_landmarks: List[List[List[float]]],
        two_hand_frames: Optional[List[Dict]],
    ) -> Tuple[str, float]:
        """在片段内均匀采样最多 7 帧进行几何多数投票，避免单帧抖动误判。"""
        seg_len = max(1, end_f - start_f)
        sample_count = min(7, seg_len)
        idxs = sorted({start_f + int(round(i * (seg_len - 1) / max(1, sample_count - 1))) for i in range(sample_count)})
        votes: Counter = Counter()
        confs: Dict[str, List[float]] = {}
        for idx in idxs:
            lm = None
            if has_two and two_hand_frames is not None and idx < len(two_hand_frames):
                tf = two_hand_frames[idx]
                lm = tf.get("right") or tf.get("left")
            elif idx < len(frame_landmarks):
                lm = frame_landmarks[idx]
            if lm and len(lm) >= 21:
                g, c = self.geom.classify_frame(lm)
                if g and c >= 0.85:
                    votes[g] += 1
                    confs.setdefault(g, []).append(c)
        if not votes:
            return "", 0.0
        best_g, _ = votes.most_common(1)[0]
        return best_g, float(np.mean(confs[best_g]))

    def analyze_video_trajectory(
        self,
        frame_landmarks: List[List[List[float]]],
        fps: float = 15.0,
        two_hand_frames: Optional[List[Dict]] = None,
        aspect_ratio: float = 4.0 / 3.0,
        hand_scores: Optional[List[float]] = None,
        duration_sec: Optional[float] = None,
    ) -> Dict:
        """通过手腕速度谷值自动切分连续手语视频，融合双手时序模型与多帧静态几何投票完成逐势识别与评估。"""
        has_two = bool(two_hand_frames)
        n = len(two_hand_frames) if has_two else len(frame_landmarks)
        if n == 0:
            return {
                "total_frames": 0,
                "fps": fps,
                "duration_sec": 0.0,
                "hand_coverage_pct": 0,
                "smoothness_score": 0,
                "recognized_sentence": "",
                "overall_feedback": "未检测到清晰手部动作，请确保上半身与双手处于光线明亮处后重新上传。",
                "segments": [],
                "summary": "未检测到有效手部骨骼帧，请确保双手在光线明亮处完整入镜。",
            }

        fps = max(1.0, fps)
        valid_frames = 0
        speeds = [0.0]
        prev_pt: Optional[np.ndarray] = None
        for i in range(n):
            cur_pt = None
            if has_two:
                tf = two_hand_frames[i]  # type: ignore[index]
                pts = []
                for side in ("right", "left"):
                    lm = tf.get(side)
                    if lm and len(lm) >= 1:
                        pts.append(np.asarray(lm[0][:2], dtype=np.float32))
                if pts:
                    cur_pt = np.mean(pts, axis=0)
                    valid_frames += 1
            else:
                if len(frame_landmarks[i]) > 0:
                    cur_pt = np.asarray(frame_landmarks[i][0][:2], dtype=np.float32)
                    valid_frames += 1

            if i > 0:
                if prev_pt is not None and cur_pt is not None:
                    speeds.append(float(np.linalg.norm(cur_pt - prev_pt)))
                else:
                    speeds.append(0.0)
            if cur_pt is not None:
                prev_pt = cur_pt

        dur_sec = round(duration_sec if (duration_sec and duration_sec > 0) else (n / fps), 2)
        min_gap = max(4, int(round(fps * 1.10)))
        split_indices = [0]

        # 裁剪首尾双手均垂落腰下的纯起止静待帧（仅用于送入时序模型，避免起落腰帧拉低命中率）
        def _trim_resting_two_hands(seg_frames: Optional[List[Dict]]) -> Optional[List[Dict]]:
            if not seg_frames or len(seg_frames) < 6:
                return seg_frames
            act_idxs = []
            for ii, tf in enumerate(seg_frames):
                ys = []
                for side in ("right", "left"):
                    lm = tf.get(side)
                    if lm and len(lm) >= 21:
                        ys.append(float(np.median([float(p[1]) for p in lm[:21]])))
                if ys and min(ys) < 0.84:
                    act_idxs.append(ii)
            if len(act_idxs) >= 4:
                return seg_frames[act_idxs[0] : act_idxs[-1] + 1]
            return seg_frames

        # 整段单势优先仲裁：若视频 <= 6.0 秒且整段时序识别已清晰命中单个完整国标词条，绝不把单词中间停顿错切碎！
        whole_single_hit = False
        if dur_sec <= 6.0 and slr_context_engine.model_loaded and n >= 5:
            whole_two = _trim_resting_two_hands(two_hand_frames) if has_two else None
            r_all, l_all = parse_camera_frames_to_two_hand_arrays(
                frames=None if has_two else frame_landmarks,
                two_hand_frames=whole_two,
                aspect_ratio=aspect_ratio,
                mirror_x=False,
            )
            r_all_m, l_all_m = parse_camera_frames_to_two_hand_arrays(
                frames=None if has_two else frame_landmarks,
                two_hand_frames=whole_two,
                aspect_ratio=aspect_ratio,
                mirror_x=True,
            )
            whole_preds = slr_context_engine.dynamic_model.predict_top_k(r_all, l_all, r_all_m, l_all_m, top_k=3)
            if whole_preds and float(whole_preds[0]["confidence"]) >= 0.30:
                whole_single_hit = True

        if (not whole_single_hit) and dur_sec > 3.6 and n >= min_gap * 2:
            nonzero_spds = [s for s in speeds if s > 1e-4]
            mean_spd = float(np.mean(nonzero_spds)) if nonzero_spds else 0.0
            for i in range(min_gap, n - min_gap):
                if speeds[i] <= mean_spd * 0.36 and speeds[i] <= speeds[i - 1] and speeds[i] <= speeds[i + 1]:
                    if i - split_indices[-1] >= min_gap:
                        split_indices.append(i)
        split_indices.append(n)

        segments = []
        for s_idx in range(len(split_indices) - 1):
            start_f = split_indices[s_idx]
            end_f = split_indices[s_idx + 1]
            mid_f = (start_f + end_f) // 2

            # 选取段内手部清晰度最高且靠近中段的代表关键帧（供骨骼缩略图展示）
            peak_f = mid_f
            best_score = -1.0
            for idx in range(start_f, end_f):
                has_hand = False
                if has_two:
                    tf = two_hand_frames[idx]  # type: ignore[index]
                    has_hand = bool(tf.get("right") or tf.get("left"))
                elif idx < len(frame_landmarks):
                    has_hand = len(frame_landmarks[idx]) >= 21
                if not has_hand:
                    continue
                conf_s = float(hand_scores[idx]) if (hand_scores and idx < len(hand_scores)) else 0.65
                center_bias = 1.0 - abs(idx - mid_f) / max(1.0, float(end_f - start_f))
                rank_val = conf_s * 0.75 + center_bias * 0.25
                if rank_val > best_score:
                    best_score = rank_val
                    peak_f = idx

            # 估算该段是否具备明显双手/动态位移
            seg_motion = float(sum(speeds[start_f + 1 : end_f]))
            two_hand_count = 0
            if has_two:
                for idx in range(start_f, end_f):
                    tf = two_hand_frames[idx]  # type: ignore[index]
                    if tf.get("right") and tf.get("left"):
                        two_hand_count += 1
            two_hand_ratio = two_hand_count / max(1, end_f - start_f)

            dyn_top3: List[Dict] = []
            dyn_gloss = ""
            dyn_conf = 0.0
            if slr_context_engine.model_loaded and (end_f - start_f) >= 4:
                seg_two = _trim_resting_two_hands(two_hand_frames[start_f:end_f]) if has_two else None
                seg_one = None if has_two else frame_landmarks[start_f:end_f]
                r_seq, l_seq = parse_camera_frames_to_two_hand_arrays(
                    frames=seg_one, two_hand_frames=seg_two, aspect_ratio=aspect_ratio, mirror_x=False
                )
                r_seq_m, l_seq_m = parse_camera_frames_to_two_hand_arrays(
                    frames=seg_one, two_hand_frames=seg_two, aspect_ratio=aspect_ratio, mirror_x=True
                )
                preds = slr_context_engine.dynamic_model.predict_top_k(r_seq, l_seq, r_seq_m, l_seq_m, top_k=3)
                if preds:
                    dyn_top3 = [
                        {"word": str(p["word"]), "confidence": round(float(p["confidence"]), 3)}
                        for p in preds
                    ]
                    dyn_gloss = dyn_top3[0]["word"]
                    dyn_conf = float(dyn_top3[0]["confidence"])

            g_static, c_static = self._vote_static_segment(start_f, end_f, has_two, frame_landmarks, two_hand_frames)

            # 与实时识别引擎一致的高精度融合门禁：拒绝低置信随机词误报
            dyn_gate = 0.30 if whole_single_hit else (0.36 if two_hand_ratio >= 0.30 else (0.48 if seg_motion >= 0.08 else 0.56))
            top3: List[Dict] = []
            if dyn_gloss and dyn_conf >= dyn_gate:
                gloss, conf = dyn_gloss, dyn_conf
                top3 = list(dyn_top3)
                if g_static and all(p["word"] != g_static for p in top3):
                    top3 = (top3 + [{"word": g_static, "confidence": round(c_static * 0.88, 3)}])[:3]
            elif g_static:
                gloss, conf = g_static, c_static
                top3 = [{"word": g_static, "confidence": round(c_static, 3)}]
                for p in dyn_top3:
                    if p["word"] != g_static and len(top3) < 3:
                        top3.append(p)
            elif dyn_gloss and dyn_conf >= 0.28:
                gloss, conf = dyn_gloss, dyn_conf
                top3 = list(dyn_top3)
            else:
                gloss, conf = "未定型", 0.0
                top3 = list(dyn_top3)

            lex = CSL_LEXICON.get(gloss)
            if gloss == "未定型":
                tip = "该段手形定格较短或遮挡偏多，建议在关键动作处停顿约 0.5 秒并面向镜头舒展五指。"
            elif lex:
                tip = f"动作清晰可辨（匹配度 {int(round(conf * 100))}%）。标准要点：{lex.handshape}，{lex.motion}。"
            else:
                tip = f"动作边界清楚（识别为「{gloss}」，匹配度 {int(round(conf * 100))}%），可对照右侧林清 0.75 倍慢放校准起止幅度。"

            segments.append(
                {
                    "segment_index": s_idx + 1,
                    "start_frame": start_f,
                    "end_frame": end_f,
                    "peak_frame": peak_f,
                    "start_sec": round(start_f / fps, 2),
                    "end_sec": round(end_f / fps, 2),
                    "gloss": gloss,
                    "confidence": round(conf, 3),
                    "top_predictions": top3,
                    "clip_id": lex.clip_id if lex else "csl_nihao",
                    "standard_handshape": lex.handshape if lex else "自然舒展标准手形",
                    "standard_motion": lex.motion if lex else "动作平稳清晰、收势停顿约 0.4 秒",
                    "feedback": tip,
                }
            )

        valid_glosses = [seg["gloss"] for seg in segments if seg["gloss"] and seg["gloss"] != "未定型"]
        sentence = "".join(valid_glosses)
        hand_coverage_pct = int(round((valid_frames / max(1, n)) * 100))
        mean_conf = float(np.mean([seg["confidence"] for seg in segments if seg["confidence"] > 0] or [0.0]))
        smoothness_score = int(
            round(min(99.0, max(45.0, hand_coverage_pct * 0.48 + mean_conf * 42.0 + (10.0 if valid_glosses else 0.0))))
        )

        if valid_glosses:
            overall_feedback = (
                f"共拆解出 {len(segments)} 个手势片段，手部清晰入镜率 {hand_coverage_pct}%。"
                "点选下方任意片段可查看骨骼定格并对照林清慢放校准。"
            )
        else:
            overall_feedback = (
                f"已提取视频画面（手部入镜率 {hand_coverage_pct}%），但关键手形停留较短。"
                "建议放慢语速，每个手语动作定格半秒后重录。"
            )

        return {
            "total_frames": n,
            "fps": round(fps, 2),
            "duration_sec": dur_sec,
            "segment_count": len(segments),
            "hand_coverage_pct": hand_coverage_pct,
            "smoothness_score": smoothness_score,
            "recognized_sentence": sentence,
            "overall_feedback": overall_feedback,
            "engine": slr_context_engine.dynamic_model.version if slr_context_engine.model_loaded else "mediapipe_geom_v3",
            "segments": segments,
        }

    def diagnose_single_image(
        self,
        landmarks: List[List[float]],
        target_gloss: Optional[str] = None,
    ) -> Dict:
        """单张手势照片 21 点骨骼逐指评估，输出 0~100 综合分、全中文五指清单与重点偏差指高亮键。"""
        detected_gloss, conf = self.geom.classify_frame(landmarks)
        states = self.geom.extract_finger_states(landmarks)
        clean_target = (target_gloss or "").strip()
        if clean_target in ("", "自动识别", "自动识别手势"):
            clean_target = ""

        focus_gloss = clean_target or detected_gloss or "你好"
        lex = CSL_LEXICON.get(focus_gloss)
        rule = TARGET_HANDSHAPE_RULES.get(focus_gloss)

        finger_details: List[Dict] = []
        warn_keys: List[str] = []
        worst_key: Optional[str] = None
        worst_gap = 0.0
        extra_tip: Optional[str] = None

        if rule is not None:
            expected_map: Dict[str, bool] = rule["fingers"]
            passed_fingers = 0
            for k in FINGER_ORDER:
                val = float(states.get(k, 0.0))
                ext_pct = int(round(max(0.0, min(100.0, (val / 1.05) * 100.0))))
                actual_ext = val > 0.56
                exp_ext = bool(expected_map.get(k, False))
                ok = actual_ext == exp_ext
                if ok:
                    passed_fingers += 1
                    note = "伸展到位" if exp_ext else "收拢自然"
                else:
                    warn_keys.append(k)
                    gap = abs((0.88 if exp_ext else 0.25) - val)
                    if gap > worst_gap:
                        worst_gap = gap
                        worst_key = k
                    note = "需再伸直舒展" if exp_ext else "需向掌心收拢"
                finger_details.append(
                    {
                        "key": k,
                        "name": FINGER_ZH[k],
                        "expected": exp_ext,
                        "actual": actual_ext,
                        "status": "pass" if ok else "warn",
                        "extension_pct": ext_pct,
                        "note": note,
                    }
                )

            # 专项细节校验：捏合圆环 / 掌心朝向
            pinch_penalty = 0
            if "pinch_max" in rule and float(states.get("pinch", 1.0)) > float(rule["pinch_max"]):
                pinch_penalty = 14
                if "index" not in warn_keys:
                    warn_keys.append("index")
                worst_key = worst_key or "index"
                worst_gap = max(worst_gap, float(states["pinch"]) - float(rule["pinch_max"]))
                extra_tip = "大拇指与食指指尖请再贴合拢成清晰圆环，其余三指保持舒展。"
            elif "palm_up_max" in rule and float(states.get("palm_up", 0.0)) > float(rule["palm_up_max"]):
                pinch_penalty = 10
                extra_tip = "掌心请略微向下轻压，手腕保持平稳。"

            base_score = int(round(passed_fingers * 19.0 + min(5.0, conf * 5.0) - pinch_penalty))
            score = max(25, min(98, base_score))
            if not warn_keys and pinch_penalty == 0:
                score = max(92, score)
                deviation_finger_zh = "无明显偏差"
                deviation_deg = 0
                correction = f"「{focus_gloss}」五指手形非常标准，轮廓清晰！保持当前自然放松的手腕姿态即可。"
            else:
                deviation_finger_zh = FINGER_ZH.get(worst_key or "", "手掌姿态")
                deviation_deg = int(round(max(8.0, min(32.0, worst_gap * 38.0))))
                if extra_tip:
                    correction = extra_tip
                else:
                    need_open = [d["name"] for d in finger_details if d["status"] == "warn" and d["expected"]]
                    need_fold = [d["name"] for d in finger_details if d["status"] == "warn" and not d["expected"]]
                    parts = []
                    if need_open:
                        parts.append(f"请将{'、'.join(need_open)}充分伸直舒展")
                    if need_fold:
                        parts.append(f"将{'、'.join(need_fold)}轻拢贴向掌心")
                    correction = f"{'，同时'.join(parts)}。{rule['tip']}"
        else:
            # 通用姿态清晰度分析（支持用户任选词库中任意词条）
            clear_count = 0
            for k in FINGER_ORDER:
                val = float(states.get(k, 0.0))
                ext_pct = int(round(max(0.0, min(100.0, (val / 1.05) * 100.0))))
                actual_ext = val > 0.56
                ambiguous = 0.42 <= val <= 0.62
                if ambiguous:
                    warn_keys.append(k)
                    gap = 0.55 - abs(val - 0.52)
                    if gap > worst_gap:
                        worst_gap = gap
                        worst_key = k
                    note = "屈伸略显模糊"
                else:
                    clear_count += 1
                    note = "清晰伸展" if actual_ext else "清晰收拢"
                finger_details.append(
                    {
                        "key": k,
                        "name": FINGER_ZH[k],
                        "expected": actual_ext,
                        "actual": actual_ext,
                        "status": "warn" if ambiguous else "pass",
                        "extension_pct": ext_pct,
                        "note": note,
                    }
                )
            matched_bonus = 10 if (detected_gloss and detected_gloss == focus_gloss) else 0
            score = max(55, min(95, 58 + clear_count * 6 + matched_bonus))
            if worst_key:
                deviation_finger_zh = FINGER_ZH[worst_key]
                deviation_deg = 12
                correction = (
                    f"{deviation_finger_zh}屈伸界限略显模糊，建议对照下方林清示范明确伸直或收拢。"
                    + (f"标准手形：{lex.handshape}。" if lex else "")
                )
            else:
                deviation_finger_zh = "无明显偏差"
                deviation_deg = 0
                correction = (
                    f"五指轮廓清晰度良好！可对照下方林清「{focus_gloss}」慢放校准手掌朝向与胸前位置。"
                    + (f"（要点：{lex.handshape}）" if lex else "")
                )

        grade = "优秀" if score >= 88 else ("良好" if score >= 70 else "需调整")
        return {
            "detected_gloss": detected_gloss or "未定型",
            "target_gloss": focus_gloss,
            "confidence": round(conf, 3),
            "score": score,
            "grade": grade,
            "finger_states": states,
            "finger_details": finger_details,
            "deviation_finger": deviation_finger_zh,
            "deviation_finger_key": worst_key,
            "warn_finger_keys": warn_keys,
            "deviation_degrees": deviation_deg,
            "standard_handshape": lex.handshape if lex else "标准规范手形",
            "standard_motion": lex.motion if lex else "动作舒展平稳、关键手形清晰定格",
            "standard_clip_id": lex.clip_id if lex else "csl_nihao",
            "correction_tip": correction,
        }


learn_analyzer = LearnAnalyzer()
