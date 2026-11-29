"""活动一：AI 直播纯手语对话挑战与 4 维能力评分、电子奖状签发引擎。"""

from datetime import datetime
import random
import uuid
from typing import Dict, List, Optional
import httpx

from app.config import settings
from app.services.speech_and_gloss import gloss_translator


SCENARIOS: Dict[str, List[Dict]] = {
    "咖啡店点单": [
        {
            "ai_text": "你好，请问今天想喝什么咖啡？",
            "expected_keywords": ["咖啡", "拿铁", "美式", "少冰", "你好"],
            "hint": "可比划「你好 / 我 / 咖啡 / 拿铁 / 少冰」",
        },
        {
            "ai_text": "没问题，一共二十八元，需要少冰吗？",
            "expected_keywords": ["少冰", "可以", "不要", "没问题", "谢谢"],
            "hint": "可比划「少冰 / 可以 / 谢谢」或「不要 / 冰」",
        },
        {
            "ai_text": "好的，请稍等片刻，马上为您做好。",
            "expected_keywords": ["谢谢", "没问题", "再见", "可以"],
            "hint": "可比划「谢谢 / 没问题」完成对话",
        },
    ],
    "医院挂号": [
        {
            "ai_text": "你好，请问哪里不舒服？",
            "expected_keywords": ["肚子痛", "医院", "医生", "挂号", "帮助"],
            "hint": "可比划「我 / 肚子痛 / 挂号 / 医生」",
        },
        {
            "ai_text": "请先挂内科，二楼左转就是医生诊室。",
            "expected_keywords": ["左转", "医生", "谢谢", "没问题", "可以"],
            "hint": "可比划「谢谢 / 没问题 / 左转」确认路线",
        },
        {
            "ai_text": "需要我带您过去吗？",
            "expected_keywords": ["谢谢", "帮助", "可以", "不要", "没问题"],
            "hint": "可比划「谢谢 / 帮助」或「不要 / 谢谢」",
        },
    ],
    "地铁问路": [
        {
            "ai_text": "你好，请问需要什么帮助？",
            "expected_keywords": ["请问", "地铁", "站", "哪里", "帮助"],
            "hint": "可比划「请问 / 地铁 / 站 / 哪里」",
        },
        {
            "ai_text": "前面左转直走两百米就是地铁站。",
            "expected_keywords": ["左转", "地铁", "谢谢", "没问题"],
            "hint": "可比划「左转 / 地铁 / 谢谢」",
        },
        {
            "ai_text": "不用客气，路上注意安全，再见。",
            "expected_keywords": ["再见", "谢谢", "没问题"],
            "hint": "可比划「谢谢 / 再见」礼貌告别",
        },
    ],
}


class DialogueJudgeService:
    def __init__(self) -> None:
        self._sessions: Dict[str, Dict] = {}

    def start_session(self, user_id: str, nickname: str, scenario: Optional[str] = None) -> Dict:
        chosen = scenario if scenario in SCENARIOS else random.choice(list(SCENARIOS.keys()))
        session_id = f"dlg_{uuid.uuid4().hex[:10]}"
        rounds = SCENARIOS[chosen]
        first = rounds[0]
        ai_gloss = gloss_translator.translate(first["ai_text"])

        self._sessions[session_id] = {
            "session_id": session_id,
            "user_id": user_id,
            "nickname": nickname,
            "scenario": chosen,
            "round_index": 0,
            "total_rounds": len(rounds),
            "history": [],
            "completed": False,
        }

        return {
            "session_id": session_id,
            "scenario": chosen,
            "round_index": 1,
            "total_rounds": len(rounds),
            "ai_text": first["ai_text"],
            "ai_gloss_sequence": ai_gloss["gloss_sequence"],
            "hint": first["hint"],
        }

    async def submit_round(
        self,
        session_id: str,
        user_gloss_words: List[str],
        user_sentence: str,
        handshape_conf: float = 0.9,
        response_seconds: float = 3.5,
    ) -> Dict:
        sess = self._sessions.get(session_id)
        if not sess:
            return {"ok": False, "error": "对话会话不存在或已过期"}
        if sess["completed"]:
            return {"ok": False, "error": "该场对话挑战已结束"}

        rounds = SCENARIOS[sess["scenario"]]
        cur = rounds[sess["round_index"]]

        # 计算本轮语义契合分
        matched = [
            k
            for k in cur["expected_keywords"]
            if k in user_gloss_words or k in (user_sentence or "")
        ]
        sem_ratio = min(1.0, (len(matched) + 0.5) / 2.0) if (user_gloss_words or user_sentence) else 0.35
        round_handshape = int(round(max(65, min(99, handshape_conf * 100))))
        round_fluency = int(round(max(68, min(98, 100 - max(0.0, response_seconds - 2.0) * 4.5))))
        round_semantics = int(round(max(65, min(99, 60 + sem_ratio * 38))))

        feedback = (
            f"语义切题（命中关键词：{'、'.join(matched)}），手形清晰稳定。"
            if matched
            else "手势表达完整，建议结合情境加入核心关键词以进一步提升回应精准度。"
        )

        sess["history"].append(
            {
                "round": sess["round_index"] + 1,
                "ai_text": cur["ai_text"],
                "user_gloss_words": user_gloss_words,
                "user_sentence": user_sentence,
                "handshape": round_handshape,
                "fluency": round_fluency,
                "semantics": round_semantics,
                "feedback": feedback,
            }
        )
        sess["round_index"] += 1

        if sess["round_index"] < len(rounds):
            nxt = rounds[sess["round_index"]]
            ai_gloss = gloss_translator.translate(nxt["ai_text"])
            return {
                "ok": True,
                "finished": False,
                "round_index": sess["round_index"] + 1,
                "total_rounds": len(rounds),
                "last_round_feedback": feedback,
                "ai_text": nxt["ai_text"],
                "ai_gloss_sequence": ai_gloss["gloss_sequence"],
                "hint": nxt["hint"],
            }

        # 全部回合结束，生成 4 维评分与电子奖状元数据
        sess["completed"] = True
        hist = sess["history"]
        handshape_avg = int(round(sum(x["handshape"] for x in hist) / len(hist)))
        fluency_avg = int(round(sum(x["fluency"] for x in hist) / len(hist)))
        semantics_avg = int(round(sum(x["semantics"] for x in hist) / len(hist)))
        coherence_avg = int(round((fluency_avg * 0.45 + semantics_avg * 0.55)))
        total_score = int(round((handshape_avg + fluency_avg + semantics_avg + coherence_avg) / 4))

        if total_score >= 92:
            award_title = "国家通用手语 · 沟通之星"
        elif total_score >= 84:
            award_title = "国家通用手语 · 进阶达人"
        else:
            award_title = "国家通用手语 · 实战先锋"

        serial = f"SZ{datetime.now().strftime('%Y%m%d')}{random.randint(1000, 9999)}"
        summary = await self._build_summary(sess["scenario"], total_score, hist)

        return {
            "ok": True,
            "finished": True,
            "result": {
                "session_id": session_id,
                "user_id": sess["user_id"],
                "nickname": sess["nickname"],
                "scenario": sess["scenario"],
                "total_score": total_score,
                "radar": {
                    "handshape": handshape_avg,
                    "fluency": fluency_avg,
                    "semantics": semantics_avg,
                    "coherence": coherence_avg,
                },
                "award_title": award_title,
                "certificate_serial": serial,
                "issued_date": datetime.now().strftime("%Y 年 %m 月 %d 日"),
                "summary_feedback": summary,
                "rounds_review": hist,
            },
        }

    async def _build_summary(self, scenario: str, score: int, hist: List[Dict]) -> str:
        fallback = (
            f"你在「{scenario}」纯手语实战中表现沉稳，综合得分 {score} 分。"
            "手形轮廓清晰，建议在词与词衔接处保持肩腕放松，可继续挑战进阶生活情境。"
        )
        if not settings.llm_api_key:
            return fallback
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                resp = await client.post(
                    f"{settings.llm_api_base.rstrip('/')}/chat/completions",
                    headers={"Authorization": f"Bearer {settings.llm_api_key}"},
                    json={
                        "model": settings.llm_model,
                        "messages": [
                            {
                                "role": "user",
                                "content": f"请用80字以内温和鼓励并专业点评一场「{scenario}」中国手语纯手势对话挑战（总分{score}分，记录：{hist}）。",
                            }
                        ],
                        "temperature": 0.4,
                        "max_tokens": 120,
                    },
                )
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"].strip() or fallback
        except Exception:
            return fallback


dialogue_judge_service = DialogueJudgeService()
