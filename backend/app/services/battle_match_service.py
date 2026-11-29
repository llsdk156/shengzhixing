"""活动二：纯手势驱动的 100 血 3D 回合制战斗游戏引擎（V3 实时语义程序化特效版）
- 10 组绑定真实《国家通用手语》与原创 AI 主播示范词条的预设手势招式 + 分步五指教学目标；
- 150+ 中文手语语义实时程序化 3D 特效编译器（8 大几何引擎 × 8 种动态粒子贴图 × 专属配色与物理动力学，零外部 LLM 延迟）；
- 严格攻防平衡护栏防秒杀；支持 PVE / 全服 PVP / 6 位好友房约战。
"""

from dataclasses import dataclass, field
import hashlib
import json
import random
import re
import uuid
from typing import Dict, List, Optional, Tuple
import httpx

from app.config import settings


# ==============================================================================
# 实时手语语义 -> 3D 程序化特效配方编译器（150+ 中文手语词汇零延迟编译）
# ==============================================================================
SEMANTIC_VFX_DOMAINS: List[Dict] = [
    {
        "tag": "烈焰焚阳",
        "pattern": r"火|焰|炎|太阳|日|热|闷热|升温|夏|烤|烧|爆|烟|红|灯|亮|火山|熔|光|暖|炽",
        "archetype": "projectile",
        "particle_shape": "spark",
        "primary_color": "#FF6A1A",
        "secondary_color": "#FFD166",
        "glow_color": "#FF4500",
        "particle_count": 240,
        "speed": 1.18,
        "scale": 1.15,
        "camera_shake": 0.13,
        "duration": 1.30,
        "target_mode": "enemy",
        "legacy_vfx": "fire",
        "base_stats": {"damage": 21, "shield": 0, "heal": 0, "charge": False, "debuff": None},
        "suffix": "烈焰破",
    },
    {
        "tag": "寒霜冰晶",
        "pattern": r"冰|雪|冷|冬|冬天|冻|寒|霜|凉|降温|白|银|凝|停|静|冰箱",
        "archetype": "rising_pillars",
        "particle_shape": "snowflake",
        "primary_color": "#7CE8FF",
        "secondary_color": "#E6FAFF",
        "glow_color": "#2AB8F5",
        "particle_count": 210,
        "speed": 1.05,
        "scale": 1.12,
        "camera_shake": 0.10,
        "duration": 1.45,
        "target_mode": "enemy",
        "legacy_vfx": "ice_strike",
        "base_stats": {"damage": 15, "shield": 5, "heal": 0, "charge": False, "debuff": "weaken"},
        "suffix": "霜封阵",
    },
    {
        "tag": "紫霄天雷",
        "pattern": r"雷|电|闪|劈|快|剑|刀|切|击|打|破|危险|损坏|铁|钢|车|地铁|火车|飞机|枪|箭|急|冲|跳",
        "archetype": "sky_strike",
        "particle_shape": "bolt",
        "primary_color": "#A78BFA",
        "secondary_color": "#E0F2FE",
        "glow_color": "#60A5FA",
        "particle_count": 200,
        "speed": 1.45,
        "scale": 1.22,
        "camera_shake": 0.16,
        "duration": 1.05,
        "target_mode": "enemy",
        "legacy_vfx": "lightning",
        "base_stats": {"damage": 23, "shield": 0, "heal": 0, "charge": False, "debuff": "pierce"},
        "suffix": "天雷贯",
    },
    {
        "tag": "碧波甘露",
        "pattern": r"水|雨|下雨|河|海|湖|潮湿|喝|洗|茶|咖啡|汤|奶|医|医生|医院|药|治|健康|休息|睡|舒服|干净|凉茶|酒",
        "archetype": "bloom_wave",
        "particle_shape": "droplet",
        "primary_color": "#2CE8B5",
        "secondary_color": "#A7F3D0",
        "glow_color": "#10B981",
        "particle_count": 190,
        "speed": 0.92,
        "scale": 1.15,
        "camera_shake": 0.04,
        "duration": 1.50,
        "target_mode": "self",
        "legacy_vfx": "water_heal",
        "base_stats": {"damage": 0, "shield": 4, "heal": 16, "charge": False, "debuff": "cleanse"},
        "suffix": "甘露愈",
    },
    {
        "tag": "玄玉守护",
        "pattern": r"保护|护|盾|防|挡|安全|家|回家|雨伞|稳|墙|门|房|山|石|土|重|站|坐|宾馆|床|钥匙|安心|相信",
        "archetype": "dome_aura",
        "particle_shape": "ring",
        "primary_color": "#26D8BC",
        "secondary_color": "#CCFBF1",
        "glow_color": "#14B8A6",
        "particle_count": 170,
        "speed": 0.88,
        "scale": 1.16,
        "camera_shake": 0.05,
        "duration": 1.65,
        "target_mode": "self",
        "legacy_vfx": "ice_shield",
        "base_stats": {"damage": 0, "shield": 18, "heal": 3, "charge": False, "debuff": None},
        "suffix": "天罡盾",
    },
    {
        "tag": "青岚疾风",
        "pattern": r"风|云|天空|蓝天|飞|鸟|跑|走|气|运动|体育|旅游|自由|蓄|加|力|换乘|转弯|一直|排队|出发",
        "archetype": "vortex_storm",
        "particle_shape": "ring",
        "primary_color": "#5EEAD4",
        "secondary_color": "#FEF08A",
        "glow_color": "#34D399",
        "particle_count": 220,
        "speed": 1.32,
        "scale": 1.12,
        "camera_shake": 0.09,
        "duration": 1.25,
        "target_mode": "enemy",
        "legacy_vfx": "wind_charge",
        "base_stats": {"damage": 9, "shield": 3, "heal": 0, "charge": True, "debuff": None},
        "suffix": "青岚斩",
    },
    {
        "tag": "繁花暖心",
        "pattern": r"爱|喜欢|花|春|春天|草|树|高兴|开心|笑|祝福|祝贺|结婚|朋友|家人|亲人|谢谢|欢迎|礼物|漂亮|好|很好|美好|生日|蛋糕|甜|陪|关心",
        "archetype": "orbit_swarms",
        "particle_shape": "heart",
        "primary_color": "#FF7AA2",
        "secondary_color": "#FFE4EC",
        "glow_color": "#F43F5E",
        "particle_count": 200,
        "speed": 0.96,
        "scale": 1.12,
        "camera_shake": 0.05,
        "duration": 1.55,
        "target_mode": "self",
        "legacy_vfx": "water_heal",
        "base_stats": {"damage": 6, "shield": 8, "heal": 12, "charge": False, "debuff": "cleanse"},
        "suffix": "芳华愈",
    },
    {
        "tag": "星穹月华",
        "pattern": r"星|星星|月亮|月|夜|晚上|梦|时间|手表|小时|分钟|秒|明天|昨天|宇宙|神秘|暗|蓝|紫|读书|学习|书|音乐|唱歌|电影|摄影|照片|画画",
        "archetype": "orbit_swarms",
        "particle_shape": "star",
        "primary_color": "#818CF8",
        "secondary_color": "#FDE68A",
        "glow_color": "#6366F1",
        "particle_count": 230,
        "speed": 1.12,
        "scale": 1.18,
        "camera_shake": 0.11,
        "duration": 1.40,
        "target_mode": "enemy",
        "legacy_vfx": "lightning",
        "base_stats": {"damage": 18, "shield": 6, "heal": 0, "charge": False, "debuff": None},
        "suffix": "星辉破",
    },
    {
        "tag": "讯号震波",
        "pattern": r"手机|电话|微信|上网|无线上网|电脑|视频|发信息|通知|联系|刷卡|支付|银行|钱|商店|买|超市|工作|加班|考试|老师|学生|问题|手语",
        "archetype": "ground_shatter",
        "particle_shape": "ring",
        "primary_color": "#38BDF8",
        "secondary_color": "#FBBF24",
        "glow_color": "#0EA5E9",
        "particle_count": 210,
        "speed": 1.25,
        "scale": 1.14,
        "camera_shake": 0.13,
        "duration": 1.25,
        "target_mode": "enemy",
        "legacy_vfx": "earth_shield",
        "base_stats": {"damage": 17, "shield": 8, "heal": 0, "charge": False, "debuff": None},
        "suffix": "震荡波",
    },
]

_FALLBACK_ARCHETYPES = [
    ("projectile", "spark", "#F59E0B", "#FEF08A", "#D97706"),
    ("ground_shatter", "ring", "#10B981", "#A7F3D0", "#059669"),
    ("orbit_swarms", "star", "#8B5CF6", "#DDD6FE", "#7C3AED"),
    ("vortex_storm", "petal", "#EC4899", "#FBCFE8", "#DB2777"),
    ("rising_pillars", "droplet", "#06B6D4", "#CFFAFE", "#0891B2"),
]


def compile_sign_to_vfx_recipe(
    sign_word: str,
    fallback_vfx: str = "fire",
    target_mode_override: Optional[str] = None,
) -> Dict:
    """根据任意中国手语词实时编译 3D 程序化粒子与几何特效配方（<1ms，覆盖 150+ 语义与任意自由词）。"""
    word = (sign_word or "火").strip()[:20]
    for dom in SEMANTIC_VFX_DOMAINS:
        if re.search(dom["pattern"], word):
            # 同一语义域下微调细粒度造型（如「花/春」用 petal，「爱/喜欢」用 heart）
            shape = dom["particle_shape"]
            if dom["tag"] == "繁花暖心" and re.search(r"花|春|草|树|漂亮|美", word):
                shape = "petal"
            elif dom["tag"] == "星穹月华" and re.search(r"月亮|月|表|时间", word):
                shape = "ring"
            elif dom["tag"] == "青岚疾风" and re.search(r"春|树|鸟|花|旅游", word):
                shape = "petal"
            return {
                "sign_word": word,
                "element_tag": dom["tag"],
                "archetype": dom["archetype"],
                "particle_shape": shape,
                "primary_color": dom["primary_color"],
                "secondary_color": dom["secondary_color"],
                "glow_color": dom["glow_color"],
                "particle_count": dom["particle_count"],
                "speed": dom["speed"],
                "scale": dom["scale"],
                "camera_shake": dom["camera_shake"],
                "duration": dom["duration"],
                "target_mode": target_mode_override or dom["target_mode"],
            }

    # 若为未收录的新奇自由词汇，按哈希确定性地合成独一无二的高颜值 3D 配方
    h = int(hashlib.md5(word.encode("utf-8")).hexdigest()[:8], 16)
    arch, shape, c1, c2, glow = _FALLBACK_ARCHETYPES[h % len(_FALLBACK_ARCHETYPES)]
    if "shield" in (fallback_vfx or ""):
        arch, shape = "dome_aura", "ring"
    elif "heal" in (fallback_vfx or ""):
        arch, shape = "bloom_wave", "droplet"
    elif "light" in (fallback_vfx or ""):
        arch, shape = "sky_strike", "bolt"
    return {
        "sign_word": word,
        "element_tag": f"{word[:2]}真意",
        "archetype": arch,
        "particle_shape": shape,
        "primary_color": c1,
        "secondary_color": c2,
        "glow_color": glow,
        "particle_count": 195 + (h % 55),
        "speed": round(0.95 + (h % 40) / 100.0, 2),
        "scale": 1.12,
        "camera_shake": 0.10,
        "duration": 1.32,
        "target_mode": target_mode_override or ("self" if arch in ("dome_aura", "bloom_wave") else "enemy"),
    }


# ==============================================================================
# 10 个预设标准手语教学招式（绑定原创 AI 主播 328 词库 + 五指逐指分步教学目标）
# ==============================================================================
PRESET_BATTLE_MOVES: Dict[str, Dict] = {
    "fire": {
        "id": "fire",
        "sign_word": "火",
        "coach_gloss": "太阳",
        "pose_title": "五指张掌",
        "clip_id": "csl_battle_fire",
        "skill_name": "烈焰破防",
        "vfx": "fire",
        "damage": 20,
        "shield": 0,
        "heal": 0,
        "charge": False,
        "debuff": None,
        "guide": "右手五指自然张开、掌心朝前举在胸前，模拟火焰/日光升腾释放炽焰破防。",
        "steps": [
            "第一步：将右手抬至胸前镜头中央，掌心朝向镜头",
            "第二步：将大拇指到小指五根手指全部舒展张开",
            "第三步：稳定保持 0.7 秒，蓄力满后自动轰出炽焰火球！",
        ],
        "finger_target": {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True, "palm_up_min": -0.10},
    },
    "shield": {
        "id": "shield",
        "sign_word": "保护",
        "coach_gloss": "安全",
        "pose_title": "下压护掌",
        "clip_id": "csl_battle_shield",
        "skill_name": "玄玉守护盾",
        "vfx": "ice_shield",
        "damage": 0,
        "shield": 18,
        "heal": 0,
        "charge": False,
        "debuff": None,
        "guide": "五指舒展并拢、指尖微向下压，构筑青玉六边形防护结界抵挡伤害。",
        "steps": [
            "第一步：举手至胸前，让五指全部张开或并拢伸直",
            "第二步：手腕微倾，使指尖朝下或向侧前方下按护盾姿势",
            "第三步：稳定保持 0.7 秒，展开玄玉天罡穹顶护盾！",
        ],
        "finger_target": {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True, "palm_up_max": -0.15},
    },
    "heal": {
        "id": "heal",
        "sign_word": "水",
        "coach_gloss": "下雨",
        "pose_title": "三指甘露",
        "clip_id": "csl_battle_water",
        "skill_name": "碧波甘露",
        "vfx": "water_heal",
        "damage": 0,
        "shield": 0,
        "heal": 16,
        "charge": False,
        "debuff": "cleanse",
        "guide": "伸直食指、中指、无名指三指，轻收大拇指与小指，召唤碧波清泉回复生命。",
        "steps": [
            "第一步：将右手举至镜头正中，掌心朝前",
            "第二步：清晰伸直「食指、中指、无名指」，收起小指",
            "第三步：保持三指姿势 0.7 秒，即刻释放甘露回春阵！",
        ],
        "finger_target": {"thumb": False, "index": True, "middle": True, "ring": True, "pinky": False},
    },
    "charge": {
        "id": "charge",
        "sign_word": "风",
        "coach_gloss": "风",
        "pose_title": "握拳蓄风",
        "clip_id": "csl_battle_wind",
        "skill_name": "青岚疾风斩",
        "vfx": "wind_charge",
        "damage": 8,
        "shield": 0,
        "heal": 0,
        "charge": True,
        "debuff": None,
        "guide": "五指握紧成拳于胸前蓄势，掀起青岚旋风并使下回合攻击伤害提升 1.7 倍。",
        "steps": [
            "第一步：举起右手进入镜头中央识别区",
            "第二步：将五根手指全部自然收拢握紧成拳",
            "第三步：稳定握拳 0.7 秒，释放青岚风暴并获得蓄能增益！",
        ],
        "finger_target": {"thumb": False, "index": False, "middle": False, "ring": False, "pinky": False},
    },
    "ice": {
        "id": "ice",
        "sign_word": "冰",
        "coach_gloss": "雪",
        "pose_title": "双指凝霜",
        "clip_id": "csl_battle_ice",
        "skill_name": "寒霜冰封",
        "vfx": "ice_strike",
        "damage": 15,
        "shield": 5,
        "heal": 0,
        "charge": False,
        "debuff": "weaken",
        "guide": "伸直食指与中指（剪刀/双指手势），收拢其余三指，升起冰晶柱削弱对手 35% 攻击。",
        "steps": [
            "第一步：右手举至胸前正对镜头",
            "第二步：伸直「食指」和「中指」，将无名指与小指收紧",
            "第三步：保持双指凝冰手势 0.7 秒，瞬间冻结对手！",
        ],
        "finger_target": {"thumb": False, "index": True, "middle": True, "ring": False, "pinky": False},
    },
    "lightning": {
        "id": "lightning",
        "sign_word": "雷",
        "coach_gloss": "星星",
        "pose_title": "单指剑指",
        "clip_id": "csl_battle_lightning",
        "skill_name": "紫霄神雷",
        "vfx": "lightning",
        "damage": 23,
        "shield": 0,
        "heal": 0,
        "charge": False,
        "debuff": "pierce",
        "guide": "仅竖直伸出食指指向天空，收起其余四指，引动紫霄天雷穿透 50% 护盾。",
        "steps": [
            "第一步：右手举高至肩前镜头视野内",
            "第二步：仅伸直「食指」，将其余四根手指全部握拢",
            "第三步：稳稳保持单指剑指 0.7 秒，召下紫霄神雷！",
        ],
        "finger_target": {"thumb": False, "index": True, "middle": False, "ring": False, "pinky": False},
    },
    "purify": {
        "id": "purify",
        "sign_word": "晴",
        "coach_gloss": "帮助",
        "pose_title": "竖大拇指",
        "clip_id": "csl_battle_purify",
        "skill_name": "明晴净化",
        "vfx": "water_heal",
        "damage": 0,
        "shield": 8,
        "heal": 11,
        "charge": False,
        "debuff": "cleanse",
        "guide": "竖起大拇指（手语「好 / 帮」核心手形），其余四指握拢，清除削弱并回血加盾。",
        "steps": [
            "第一步：握拳举至胸前正对镜头",
            "第二步：仅向上竖直伸出「大拇指」，保持另外四指收拢",
            "第三步：稳定保持 0.7 秒，释放暖阳净化光环！",
        ],
        "finger_target": {"thumb": True, "index": False, "middle": False, "ring": False, "pinky": False},
    },
    "counter": {
        "id": "counter",
        "sign_word": "稳",
        "coach_gloss": "月亮",
        "pose_title": "OK 月印",
        "clip_id": "csl_battle_counter",
        "skill_name": "沉稳星月反制",
        "vfx": "earth_shield",
        "damage": 13,
        "shield": 10,
        "heal": 0,
        "charge": False,
        "debuff": None,
        "guide": "大拇指与食指指尖轻捏成圆环，中指、无名指、小指舒展伸直，攻守兼备。",
        "steps": [
            "第一步：右手面向镜头，大拇指与食指指尖相触捏成圆环",
            "第二步：伸直中指、无名指和小指保持舒展",
            "第三步：保持 OK 手势 0.7 秒，打出沉稳攻防反制！",
        ],
        "finger_target": {"thumb": True, "index": False, "middle": True, "ring": True, "pinky": True, "pinch_max": 0.40},
    },
    "love_bloom": {
        "id": "love_bloom",
        "sign_word": "爱",
        "coach_gloss": "爱",
        "pose_title": "我爱你手势",
        "clip_id": "csl_battle_purify",
        "skill_name": "繁花暖心愈",
        "vfx": "water_heal",
        "damage": 6,
        "shield": 7,
        "heal": 12,
        "charge": False,
        "debuff": "cleanse",
        "guide": "国际通用「我爱你」手语：同时伸直大拇指、食指与小指，收起中指与无名指。",
        "steps": [
            "第一步：右手掌心面向镜头抬起",
            "第二步：同时伸直「大拇指、食指、小指」，弯收中指和无名指",
            "第三步：保持 0.7 秒，召唤环绕爱心与花瓣治愈光环！",
        ],
        "finger_target": {"thumb": True, "index": True, "middle": False, "ring": False, "pinky": True},
    },
    "signal_wave": {
        "id": "signal_wave",
        "sign_word": "手机",
        "coach_gloss": "手机",
        "pose_title": "六/电话手势",
        "clip_id": "csl_battle_counter",
        "skill_name": "讯号震荡波",
        "vfx": "earth_shield",
        "damage": 17,
        "shield": 7,
        "heal": 0,
        "charge": False,
        "debuff": None,
        "guide": "伸直大拇指与小指（手语「电话/六」），其余三指握拳，发出脉冲地面震荡波。",
        "steps": [
            "第一步：右手抬至胸前镜头视野内",
            "第二步：同时伸展「大拇指」和「小指」，收起食指、中指、无名指",
            "第三步：保持 0.7 秒，震裂地面释放讯号脉冲波！",
        ],
        "finger_target": {"thumb": True, "index": False, "middle": False, "ring": False, "pinky": True},
    },
}

# 兼容旧版或别称 move_id
MOVE_ID_ALIASES: Dict[str, str] = {
    "water": "heal",
    "wind": "charge",
    "love": "love_bloom",
    "phone": "signal_wave",
}

# 预生成每个预设招式的实时程序化 3D 特效配方
for _m in PRESET_BATTLE_MOVES.values():
    _tmode = "self" if _m["damage"] == 0 else "enemy"
    _m["vfx_recipe"] = compile_sign_to_vfx_recipe(_m["sign_word"], _m["vfx"], target_mode_override=_tmode)


# 数值平衡硬护栏（防止自由手势 AI 裁判给出离谱秒杀数值破坏游戏性）
MAX_DAMAGE_BASE = 28
MAX_DAMAGE_CHARGED = 42
MAX_SHIELD_GAIN = 22
MAX_HEAL_GAIN = 20
MAX_HP = 100


@dataclass
class FighterState:
    user_id: str
    name: str
    avatar_glb_url: str
    hp: int = MAX_HP
    shield: int = 0
    charged: bool = False
    weakened: bool = False


@dataclass
class BattleRoom:
    room_id: str
    room_code: str
    mode: str  # pve | pvp | friend
    difficulty: str
    player1: FighterState
    player2: Optional[FighterState] = None
    turn: int = 1
    current_actor: str = "player1"
    winner: Optional[str] = None
    practiced_signs: List[str] = field(default_factory=list)
    events: List[Dict] = field(default_factory=list)


class BattleMatchService:
    def __init__(self) -> None:
        self.rooms: Dict[str, BattleRoom] = {}
        self.code_to_room: Dict[str, str] = {}
        self.pvp_queue: List[Dict] = []

    def list_preset_moves(self) -> List[Dict]:
        return list(PRESET_BATTLE_MOVES.values())

    def resolve_move_id(self, move_id: Optional[str]) -> Optional[str]:
        if not move_id:
            return None
        key = move_id.strip().lower()
        key = MOVE_ID_ALIASES.get(key, key)
        return key if key in PRESET_BATTLE_MOVES else None

    def create_pve_room(
        self,
        user_id: str,
        name: str,
        avatar_glb_url: str,
        difficulty: str = "进阶切磋",
    ) -> BattleRoom:
        room_id = f"btl_{uuid.uuid4().hex[:10]}"
        code = str(random.randint(100000, 999999))
        p1 = FighterState(user_id=user_id, name=name, avatar_glb_url=avatar_glb_url)
        p2 = FighterState(
            user_id="ai_opponent",
            name=f"AI 守擂师 · {difficulty}",
            avatar_glb_url="./models/guyan.vrm",
        )
        room = BattleRoom(room_id=room_id, room_code=code, mode="pve", difficulty=difficulty, player1=p1, player2=p2)
        self.rooms[room_id] = room
        return room

    def create_friend_room(self, user_id: str, name: str, avatar_glb_url: str) -> BattleRoom:
        room_id = f"btl_{uuid.uuid4().hex[:10]}"
        code = str(random.randint(100000, 999999))
        while code in self.code_to_room:
            code = str(random.randint(100000, 999999))
        room = BattleRoom(
            room_id=room_id,
            room_code=code,
            mode="friend",
            difficulty="好友对战",
            player1=FighterState(user_id=user_id, name=name, avatar_glb_url=avatar_glb_url),
        )
        self.rooms[room_id] = room
        self.code_to_room[code] = room_id
        return room

    def join_friend_room(self, room_code: str, user_id: str, name: str, avatar_glb_url: str) -> Tuple[Optional[BattleRoom], str]:
        room_id = self.code_to_room.get(room_code.strip())
        if not room_id or room_id not in self.rooms:
            return None, "未找到该 6 位房间码，请核对后重试"
        room = self.rooms[room_id]
        if room.player2 is not None and room.player2.user_id != user_id:
            return None, "该房间已满员"
        room.player2 = FighterState(user_id=user_id, name=name, avatar_glb_url=avatar_glb_url)
        return room, "成功加入好友房间，准备开战"

    def enqueue_pvp(self, user_id: str, name: str, avatar_glb_url: str) -> Dict:
        for idx, waiting in enumerate(self.pvp_queue):
            if waiting["user_id"] != user_id:
                partner = self.pvp_queue.pop(idx)
                room_id = f"btl_{uuid.uuid4().hex[:10]}"
                code = str(random.randint(100000, 999999))
                room = BattleRoom(
                    room_id=room_id,
                    room_code=code,
                    mode="pvp",
                    difficulty="全服竞技",
                    player1=FighterState(
                        user_id=partner["user_id"],
                        name=partner["name"],
                        avatar_glb_url=partner["avatar_glb_url"],
                    ),
                    player2=FighterState(user_id=user_id, name=name, avatar_glb_url=avatar_glb_url),
                )
                self.rooms[room_id] = room
                return {"matched": True, "room": self.serialize_room(room)}

        if not any(x["user_id"] == user_id for x in self.pvp_queue):
            self.pvp_queue.append({"user_id": user_id, "name": name, "avatar_glb_url": avatar_glb_url})
        return {"matched": False, "queue_size": len(self.pvp_queue), "message": "已加入匹配队列，正在寻找在线手语对手"}

    async def judge_free_gesture(self, gesture_meaning: str) -> Dict:
        """零延迟语义程序化特效裁判：把任意识别到的中国手语词直接编译为专属 3D 特效配方与平衡攻防数值。"""
        text = (gesture_meaning or "").strip()[:30]
        if not text:
            return dict(PRESET_BATTLE_MOVES["fire"])

        # 可选外部 LLM 裁判（有 Key 时启用，否则走本地 150+ 语义零延迟引擎）
        if settings.llm_api_key:
            try:
                async with httpx.AsyncClient(timeout=3.5) as client:
                    resp = await client.post(
                        f"{settings.llm_api_base.rstrip('/')}/chat/completions",
                        headers={"Authorization": f"Bearer {settings.llm_api_key}"},
                        json={
                            "model": settings.llm_model,
                            "messages": [
                                {
                                    "role": "user",
                                    "content": (
                                        f"玩家在100血回合制手势战斗游戏中比划了手语含义：「{text}」。"
                                        "请返回一个纯 JSON 对象，字段仅限："
                                        '{"skill_name":"4-6字中文技能名","vfx":"fire|ice_shield|water_heal|wind_charge|ice_strike|lightning|earth_shield",'
                                        '"damage":0到28整数,"shield":0到22整数,"heal":0到20整数,"charge":false,"debuff":null或"weaken"或"pierce"}。'
                                        "注意数值总预算不超过26点（攻防平衡，绝不秒杀）。"
                                    ),
                                }
                            ],
                            "temperature": 0.4,
                            "max_tokens": 120,
                        },
                    )
                    resp.raise_for_status()
                    raw = resp.json()["choices"][0]["message"]["content"]
                    m = re.search(r"\{.*\}", raw, re.S)
                    if m:
                        data = json.loads(m.group(0))
                        return self._clamp_skill(text, data)
            except Exception:
                pass

        # 本地 150+ 语义零延迟实时编译
        for dom in SEMANTIC_VFX_DOMAINS:
            if re.search(dom["pattern"], text):
                stats = dict(dom["base_stats"])
                raw_skill = {
                    "skill_name": f"{text[:3]}{dom['suffix']}",
                    "vfx": dom["legacy_vfx"],
                    **stats,
                }
                return self._clamp_skill(text, raw_skill)

        # 未列举的任意创意手语词 -> 哈希生成均衡攻防与独特程序化 3D 特效
        dmg = 17 + (sum(ord(c) for c in text) % 9)  # 17 ~ 25
        raw_skill = {
            "skill_name": f"{text[:4]}真意击",
            "vfx": "fire",
            "damage": dmg,
            "shield": 0,
            "heal": 0,
            "charge": False,
            "debuff": None,
        }
        return self._clamp_skill(text, raw_skill)

    @staticmethod
    def _clamp_skill(sign_word: str, data: Dict) -> Dict:
        allowed_vfx = {"fire", "ice_shield", "water_heal", "wind_charge", "ice_strike", "lightning", "earth_shield"}
        vfx = data.get("vfx", "fire")
        if vfx not in allowed_vfx:
            vfx = "fire"
        damage = max(0, min(MAX_DAMAGE_BASE, int(data.get("damage", 0))))
        shield = max(0, min(MAX_SHIELD_GAIN, int(data.get("shield", 0))))
        heal = max(0, min(MAX_HEAL_GAIN, int(data.get("heal", 0))))
        budget = damage + shield + heal
        if budget > 30:
            scale = 30.0 / budget
            damage = int(round(damage * scale))
            shield = int(round(shield * scale))
            heal = int(round(heal * scale))

        target_mode = "self" if damage == 0 else "enemy"
        recipe = compile_sign_to_vfx_recipe(sign_word, fallback_vfx=vfx, target_mode_override=target_mode)

        return {
            "id": "free_ai",
            "sign_word": sign_word,
            "clip_id": "csl_battle_fire",
            "skill_name": str(data.get("skill_name", f"{sign_word[:4]}招式"))[:12],
            "vfx": vfx,
            "vfx_recipe": recipe,
            "damage": damage,
            "shield": shield,
            "heal": heal,
            "charge": bool(data.get("charge", False)),
            "debuff": data.get("debuff") if data.get("debuff") in ("weaken", "pierce", "cleanse") else None,
        }

    def _apply_skill(self, attacker: FighterState, defender: FighterState, skill: Dict) -> Dict:
        raw_damage = int(skill.get("damage", 0))
        if raw_damage > 0:
            if attacker.charged:
                raw_damage = min(MAX_DAMAGE_CHARGED, int(round(raw_damage * 1.7)))
                attacker.charged = False
            if attacker.weakened:
                raw_damage = int(round(raw_damage * 0.65))
                attacker.weakened = False

        if skill.get("debuff") == "pierce" and defender.shield > 0:
            effective_shield = defender.shield // 2
            absorbed = min(effective_shield, raw_damage)
            defender.shield = max(0, defender.shield - absorbed)
        else:
            absorbed = min(defender.shield, raw_damage)
            defender.shield -= absorbed

        final_damage = max(0, raw_damage - absorbed)
        defender.hp = max(0, defender.hp - final_damage)

        shield_gain = int(skill.get("shield", 0))
        heal_gain = int(skill.get("heal", 0))
        attacker.shield = min(40, attacker.shield + shield_gain)
        actual_heal = min(MAX_HP - attacker.hp, heal_gain)
        attacker.hp += actual_heal

        if skill.get("charge"):
            attacker.charged = True
        if skill.get("debuff") == "weaken":
            defender.weakened = True
        if skill.get("debuff") == "cleanse":
            attacker.weakened = False

        recipe = skill.get("vfx_recipe") or compile_sign_to_vfx_recipe(
            skill["sign_word"],
            fallback_vfx=skill.get("vfx", "fire"),
            target_mode_override="self" if final_damage == 0 and raw_damage == 0 else "enemy",
        )

        return {
            "actor_id": attacker.user_id,
            "actor_name": attacker.name,
            "sign_word": skill["sign_word"],
            "clip_id": skill.get("clip_id", "csl_battle_fire"),
            "skill_name": skill["skill_name"],
            "vfx": skill["vfx"],
            "vfx_recipe": recipe,
            "damage_dealt": final_damage,
            "shield_absorbed": absorbed,
            "shield_gained": shield_gain,
            "healed": actual_heal,
            "haptic_intensity": "heavy" if final_damage >= 20 else ("medium" if final_damage > 0 else "light"),
        }

    async def execute_turn(
        self,
        room_id: str,
        actor_user_id: str,
        preset_move_id: Optional[str] = None,
        free_gesture_meaning: Optional[str] = None,
    ) -> Dict:
        room = self.rooms.get(room_id)
        if not room:
            return {"ok": False, "error": "战斗房间不存在"}
        if room.winner:
            return {"ok": False, "error": "本局对战已分出胜负"}
        if not room.player2:
            return {"ok": False, "error": "等待对手加入房间"}

        is_p1 = actor_user_id == room.player1.user_id
        if is_p1 and room.current_actor != "player1":
            return {"ok": False, "error": "当前不是您的行动回合"}
        if not is_p1 and room.current_actor != "player2":
            return {"ok": False, "error": "当前不是您的行动回合"}

        attacker = room.player1 if is_p1 else room.player2
        defender = room.player2 if is_p1 else room.player1

        resolved_id = self.resolve_move_id(preset_move_id)
        if resolved_id:
            skill = dict(PRESET_BATTLE_MOVES[resolved_id])
        else:
            skill = await self.judge_free_gesture(free_gesture_meaning or "火")

        if skill["sign_word"] not in room.practiced_signs:
            room.practiced_signs.append(skill["sign_word"])

        turn_events = [self._apply_skill(attacker, defender, skill)]

        if defender.hp <= 0:
            room.winner = "player1" if is_p1 else "player2"
        elif room.mode == "pve":
            ai_skill = self._pick_ai_skill(room)
            turn_events.append(self._apply_skill(room.player2, room.player1, ai_skill))
            if room.player1.hp <= 0:
                room.winner = "player2"
            room.turn += 1
        else:
            room.current_actor = "player2" if is_p1 else "player1"
            if not is_p1:
                room.turn += 1

        room.events.extend(turn_events)
        return {
            "ok": True,
            "turn_events": turn_events,
            "room": self.serialize_room(room),
        }

    def _pick_ai_skill(self, room: BattleRoom) -> Dict:
        ai = room.player2
        assert ai is not None
        if ai.hp <= 42 and random.random() < 0.45:
            return dict(PRESET_BATTLE_MOVES["heal"])
        if room.player1.charged and random.random() < 0.65:
            return dict(PRESET_BATTLE_MOVES["shield"])
        if room.difficulty == "大师对决":
            pool = ["lightning", "ice", "fire", "counter", "charge", "signal_wave", "love_bloom"]
        elif room.difficulty == "进阶切磋":
            pool = ["fire", "ice", "shield", "counter", "love_bloom"]
        else:
            pool = ["fire", "shield", "counter"]
        return dict(PRESET_BATTLE_MOVES[random.choice(pool)])

    def serialize_room(self, room: BattleRoom) -> Dict:
        def _f(f: Optional[FighterState]) -> Optional[Dict]:
            if not f:
                return None
            return {
                "user_id": f.user_id,
                "name": f.name,
                "avatar_glb_url": f.avatar_glb_url,
                "hp": f.hp,
                "max_hp": MAX_HP,
                "shield": f.shield,
                "charged": f.charged,
                "weakened": f.weakened,
            }

        return {
            "room_id": room.room_id,
            "room_code": room.room_code,
            "mode": room.mode,
            "difficulty": room.difficulty,
            "turn": room.turn,
            "current_actor": room.current_actor,
            "winner": room.winner,
            "player1": _f(room.player1),
            "player2": _f(room.player2),
            "practiced_signs": room.practiced_signs,
            "recent_events": room.events[-4:],
        }


battle_match_service = BattleMatchService()
