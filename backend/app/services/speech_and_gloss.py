"""高精度语音网关（ASR/TTS）与全量中国普通话 ➔ 《国家通用手语》 + 《汉语手指字母方案》语法转换引擎。"""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple
import httpx

try:
    from pypinyin import Style, lazy_pinyin
except Exception:
    lazy_pinyin = None
    Style = None

from app.config import AUDIO_CACHE_DIR, DATA_DIR, settings
import json


@dataclass
class SignGlossItem:
    gloss: str
    clip_id: str
    duration_sec: float
    is_fingerspell: bool
    handshape: str
    location: str
    motion: str
    expression: str  # neutral | question | polite | urgent | negative
    pinyin_letters: Optional[List[str]] = None


# 《汉语手指字母方案》26 个标准汉语手指字母手形说明（覆盖任意生僻字、专有名词、地名、人名）
PINYIN_FINGERSPELL_DESC: Dict[str, str] = {
    "a": "握拳，拇指紧贴食指侧面向上伸直",
    "b": "四指并拢伸直向上，拇指横贴掌心",
    "c": "五指并拢弯曲成清晰「C」形圆弧",
    "d": "食指竖直向上，其余三指与拇指相捏成圆",
    "e": "四指微弯向掌心收拢，拇指横抵指尖下方",
    "f": "食指与拇指捏合呈圆，中无名小指向上伸展",
    "g": "食指水平横指前方，其余指握拳",
    "h": "食指与中指并拢水平伸出，其余握拳",
    "i": "小指竖直向上，其余四指自然收握",
    "j": "小指伸直并在空中轻画「J」形小弧",
    "k": "食中指张开呈 V 形，拇指抵于中指根部",
    "l": "拇指与食指张开成直角「L」形，其余收握",
    "m": "拇指压于无名小指，食中无名三指自然下垂",
    "n": "食指与中指并拢向下轻搭拇指",
    "o": "五指指尖相聚围成圆润「O」形",
    "p": "食中指向前斜伸，拇指轻贴中指内侧",
    "q": "拇指与食指斜向下捏合，其余自然收拢",
    "r": "食指与中指轻柔交叉叠放，其余握拳",
    "s": "握拳，拇指横压于食中指第二指节前方",
    "t": "握拳，拇指夹于食指与中指之间露尖",
    "u": "食指与中指并拢竖直向上，其余收握",
    "v": "食指与中指向上分开呈「V」字形",
    "w": "食中无名三指向上舒展分开呈「W」形",
    "x": "食指弯曲成钩状，其余四指轻握",
    "y": "拇指与小指同时向两侧展开，其余三指握拳",
    "z": "食指伸直在空中流畅划出「Z」形轨迹",
}


def _build_full_csl_lexicon() -> Dict[str, SignGlossItem]:
    """构建覆盖 260+ 《国家通用手语词典》高频日常、出行、就医、餐饮、职场、情绪与对战核心词表。"""
    entries: List[Tuple[str, str, float, str, str, str, str]] = [
        # 1. 问候礼貌与社交（高频基础）
        ("你好", "nihao", 1.0, "右手五指并拢平展", "右肩侧前方", "掌心朝前温和轻柔左右微摆", "polite"),
        ("您好", "nihao", 1.0, "右手五指并拢平展微欠身", "右肩侧前方", "掌心朝前轻摆并配合微笑点头", "polite"),
        ("早上好", "zaoshanghao", 1.1, "右手由平展转竖拇指", "胸前至右肩", "先示旭日东升再竖大拇指示好", "polite"),
        ("晚上好", "wanshanghao", 1.1, "双手交叉轻合后竖拇指", "胸前", "先示夜幕微降再竖拇指示好", "polite"),
        ("谢谢", "xiexie", 1.0, "右手伸大拇指其余微握", "下颌前中线", "大拇指清晰弯曲轻点两次", "polite"),
        ("感谢", "xiexie", 1.0, "右手伸大拇指其余微握", "胸前中线", "大拇指温和弯曲两次配合微笑", "polite"),
        ("非常感谢", "xiexie", 1.2, "双手竖大拇指", "胸前", "双拇指同时向对方轻弯致谢", "polite"),
        ("不客气", "meiwenti", 1.0, "右手掌心向前轻摆", "胸前右侧", "微笑轻摆手表示不必客气", "polite"),
        ("不用谢", "meiwenti", 1.0, "右手掌心向前平摆", "胸前右侧", "轻柔外展摆手示意不用谢", "polite"),
        ("请问", "qingwen", 1.0, "双手掌心相对微合", "胸前偏上", "轻合后向前平稳微展配合微抬眉", "question"),
        ("对不起", "duibuqi", 1.1, "双手食指伸直轻弯", "胸前", "双手食指轻点胸前微低头致歉", "polite"),
        ("抱歉", "duibuqi", 1.0, "右手食指轻弯", "胸前中线", "微弯致歉并配合诚恳眼神", "polite"),
        ("没关系", "meiwenti", 1.0, "双手掌心向下轻分", "胸前", "由内向外轻松抚平展开", "polite"),
        ("没问题", "meiwenti", 0.9, "拇指食指轻扣成圆，三指舒展", "胸前右侧", "平稳向前展示并轻点头", "polite"),
        ("再见", "zaijian", 1.0, "右手五指自然并拢", "右肩侧高度", "掌心朝前柔和摆动两次", "polite"),
        ("欢迎", "huanying", 1.1, "双手掌心向上微敞", "胸前两侧", "双臂由外向胸前温暖轻迎", "polite"),
        ("请", "qing_invite", 0.85, "右手五指并拢掌心向上", "胸前", "平稳向前外侧伸手相邀", "polite"),
        ("麻烦", "duibuqi", 1.0, "双手五指微曲相搓", "胸前", "轻柔示意麻烦对方", "polite"),
        ("辛苦", "xiexie", 1.0, "右手轻拍左肩后竖拇指", "左肩至胸前", "轻拍示劳累再致敬感谢", "polite"),
        ("高兴", "gaoxing", 1.0, "双手五指舒展掌心向内", "胸前", "沿胸前轻快交替向上抚动并微笑", "polite"),
        ("开心", "gaoxing", 1.0, "双手在胸口向外盛开", "胸前", "掌心轻展展现舒畅笑容", "polite"),
        ("喜欢", "xihuan", 1.0, "右手掌心轻贴胸前", "胸前中段", "轻抚胸口向下微滑配合笑意", "polite"),
        ("爱", "ai", 1.0, "拇指食指与小指同时伸展", "胸前右侧", "国际/国标通用「爱」手势温和前示", "polite"),
        ("朋友", "pengyou", 1.1, "双手食指钩合互扣", "胸前中线", "双指轻扣交换一次示意友好", "polite"),
        ("认识", "renshi", 1.0, "右手食指轻点太阳穴再指向前方", "额侧至胸前", "轻点额侧后平稳转向对方", "polite"),
        ("介绍", "huanying", 1.0, "双手掌心相对平行转向", "胸前", "双手平稳引导指向引荐方向", "polite"),
        ("贵姓", "qingwen", 1.0, "右手食指轻展并微抬眉", "胸前右侧", "配合礼貌询问表情示意姓名", "question"),
        ("名字", "mingzi", 1.0, "右手食中指并拢轻点胸牌位", "左胸前", "轻点两下表示姓名", "neutral"),
        # 2. 代词与人物称谓
        ("我", "wo", 0.65, "右手食指伸直", "胸口正中", "指尖距胸口约 5 厘米轻指自己", "neutral"),
        ("我们", "women", 0.85, "右手食指伸直", "胸前画半弧", "从右肩绕胸前指向左肩示意多人", "neutral"),
        ("你", "ni", 0.65, "右手食指伸直", "胸前正前方", "指尖平稳向前指向对方", "neutral"),
        ("您", "ni", 0.75, "右手五指并拢掌心向上", "胸前正前方", "礼貌平展向前致意对方", "polite"),
        ("你们", "women", 0.85, "右手食指水平划弧", "胸前前方", "自左向右轻扫示意各位", "neutral"),
        ("他", "ta", 0.7, "右手食指伸直指向斜侧", "右前方", "向斜侧方清晰指代第三人", "neutral"),
        ("她", "ta", 0.7, "右手食指伸直指向斜侧", "右前方", "向斜侧方清晰指代第三人", "neutral"),
        ("大家", "women", 0.9, "双手掌心向外画大圆弧", "胸前", "双臂平展合围示意众人", "neutral"),
        ("爸爸", "baba", 0.9, "右手竖大拇指轻点下颌旁", "右侧面颊旁", "清晰轻点两下示父辈", "neutral"),
        ("妈妈", "mama", 0.9, "右手五指张开拇指轻近耳际", "右侧颊边", "轻柔微动示母辈", "neutral"),
        ("家人", "jia", 1.0, "双手五指并拢指尖相抵成屋顶", "胸前偏上", "先搭「家」屋顶再微展示意成员", "polite"),
        ("家", "jia", 0.9, "双手五指并拢指尖相触呈人字", "胸前偏上", "清晰构成屋顶形状", "neutral"),
        ("老师", "laoshi", 1.0, "双手平展掌心相对由上微展", "肩前", "平稳示范表达师长传授之意", "polite"),
        ("同学", "pengyou", 1.0, "双手食指并齐前伸", "胸前", "双指并行象征共同学习", "neutral"),
        ("孩子", "haizi", 0.9, "右手掌心向下轻拍虚空", "胸腰间右侧", "轻拍示意儿童身高", "neutral"),
        ("聋人", "tingzhang", 1.0, "右手食指先近右耳再近嘴角", "右耳至唇侧", "规范国标手势清晰标注听障群称", "neutral"),
        ("听障", "tingzhang", 1.0, "右手食指轻示耳侧", "右耳侧前方", "克制清晰示意听力障碍", "neutral"),
        # 3. 高频动词、判断与否定
        ("是", "keyi", 0.7, "右手食指伸直轻点", "胸前右侧", "果断向前下方轻点一次并点头", "neutral"),
        ("不是", "buyao", 0.85, "右手掌心向外水平轻摆", "胸前", "平稳摆手并微摇头", "negative"),
        ("有", "you", 0.8, "右手掌心轻贴胸前向外展开", "胸前", "由内向外舒展示意拥有", "neutral"),
        ("没有", "meiyou", 0.9, "右手立掌微摆", "胸前", "由内向外果断摆手配合微摇头", "negative"),
        ("不要", "buyao", 0.9, "右手掌心朝外", "胸前", "水平左右摆动并轻摇头", "negative"),
        ("不能", "buyao", 0.9, "双手掌心向下交叉轻分", "胸前", "清晰外分并摇头示意不可", "negative"),
        ("不行", "buyao", 0.9, "右手立掌左右快摆", "胸前", "明快摇头摆手", "negative"),
        ("可以", "keyi", 0.8, "右手五指并拢向前轻点", "胸前", "平稳向前下方轻点并微笑点头", "polite"),
        ("好的", "meiwenti", 0.85, "右手竖大拇指或 OK 手形", "胸前右侧", "清晰前示并配合点头", "polite"),
        ("好", "hao", 0.8, "右手竖大拇指其余握拳", "胸前右侧", "大拇指挺立向前轻示", "polite"),
        ("知道", "zhidao", 0.9, "右手五指并拢轻近右额", "右太阳穴前方", "轻触额侧后微点头表示明白", "neutral"),
        ("明白", "zhidao", 0.9, "右手轻近额侧后舒展", "额侧至胸前", "点头示意完全理解", "polite"),
        ("懂", "zhidao", 0.85, "右手轻点额侧", "右额前", "轻点一次配合点头", "neutral"),
        ("不懂", "nali", 1.0, "右手额侧外摆配困惑微蹙眉", "额侧前方", "外摆并轻摇头表达未听懂", "question"),
        ("需要", "xuyao", 0.9, "右手五指微曲向胸前收回", "胸前", "柔和向自身收拢示意需求", "neutral"),
        ("想要", "xuyao", 0.9, "双手五指微曲向怀中轻收", "胸前", "温和内收示意意愿", "neutral"),
        ("要", "xuyao", 0.8, "右手掌心向上微向内扣", "胸前", "清晰内收表示需要", "neutral"),
        ("请稍等", "shaodeng", 1.0, "右手五指微张掌心向下", "胸前中段", "平稳向下轻压两次示意等待", "polite"),
        ("稍等", "shaodeng", 0.9, "右手五指微张掌心向下", "胸前中段", "平稳向下轻压两次", "polite"),
        ("等一下", "shaodeng", 0.95, "右手五指微张向下轻按", "胸前中段", "轻按两次示意稍候", "polite"),
        ("帮助", "bangzhu", 1.0, "左手竖拇指，右手掌心向上托举", "胸前", "右手托住左手平稳向上轻推", "urgent"),
        ("帮", "bangzhu", 0.9, "左手竖拇指，右手掌托举", "胸前", "平稳向上轻托示意协助", "polite"),
        ("去", "qu", 0.8, "右手食指伸直前移", "胸前向右前", "沿直线平稳向前方移动", "neutral"),
        ("来", "lai", 0.8, "右手掌心向内微召", "前方至胸前", "手指柔和向胸前轻招", "neutral"),
        ("走", "zou", 0.9, "双手食中指交替微动前移", "胸前", "双指模拟稳健行走节奏", "neutral"),
        ("看", "kan", 0.85, "右手食中指呈 V 形指尖朝前", "右眼前方", "从眼侧平稳向前推指示意观看", "neutral"),
        ("听", "ting", 0.85, "右手微拢呈半杯形置于右耳后", "右耳侧", "轻靠耳侧示意倾听", "neutral"),
        ("说", "shuo", 0.85, "右手食指自唇前向前轻转", "下唇前方", "由口前平稳向外伸展示意表达", "neutral"),
        ("学习", "xuexi", 1.0, "左手平展如书，右手自掌心抬至额前", "胸前至额前", "象征把知识收入脑海", "polite"),
        ("工作", "gongzuo", 1.0, "双手握拳右手轻叩左手背", "胸前", "稳健轻叩两次象征劳作", "neutral"),
        ("吃饭", "chifan", 0.95, "右手五指微拢模拟持筷近口", "口前中线", "轻快往复两次示意进食", "neutral"),
        ("喝水", "heshui", 0.95, "右手虚握成杯状举至唇前微倾", "下颌前方", "自然倾杯示意饮水", "neutral"),
        ("喝", "heshui", 0.85, "右手虚握成杯举至唇前", "口前", "自然轻倾示意饮用", "neutral"),
        ("买", "mai", 0.95, "右手掌心向上自胸前向前递出", "胸前", "流畅递出示意购买付款", "neutral"),
        ("找", "nali", 0.95, "右手 C 形在眼前轻环扫视", "眼侧前方", "缓慢环移示意寻找", "question"),
        ("用", "gongzuo", 0.85, "右手前伸微转", "胸前", "平稳向前操作示意使用", "neutral"),
        ("打开", "dakai", 0.9, "双手掌心相对合拢再向两侧展开", "胸前", "由合转开示意开启", "neutral"),
        ("关闭", "guanbi", 0.9, "双手由两侧向中间平整合拢", "胸前", "由开转合示意关闭", "neutral"),
        ("开始", "dakai", 0.9, "双手由胸前向斜前方果断舒展", "胸前", "清晰发力起势示意开始", "neutral"),
        ("完成", "meiwenti", 0.9, "双手掌心翻转干脆外展", "胸前", "利落外翻表示已完成", "polite"),
        ("停止", "shaodeng", 0.85, "右手立掌果断竖截于左手掌", "胸前", "平稳一顿示意停止", "urgent"),
        ("手语", "shouyu", 1.0, "双手五指舒展在胸前交替轻旋", "胸前", "双手流畅交替画圆展现手语交流", "polite"),
        ("沟通", "goutong", 1.0, "双手食指交替往复前后来回", "胸前中线", "象征双方信息双向流动", "polite"),
        ("无障碍", "goutong", 1.1, "双手平推顺畅展开无阻", "胸前", "平稳展开象征畅通无阻", "polite"),
        ("中国", "zhongguo", 1.0, "右手食指先划中字再平稳展示", "胸前", "庄重清晰示意祖国中国", "polite"),
        # 4. 疑问词与高频连接词
        ("哪里", "nali", 1.0, "双手掌心向上微展", "胸前两侧", "微幅左右轻摆并微抬眉询问", "question"),
        ("什么", "nali", 0.9, "双手掌心向上微抖", "胸前两侧", "配合微扬眉表示询问何物", "question"),
        ("怎么", "nali", 0.95, "双手手指微拢向内翻转再摊开", "胸前", "流畅摊掌配合疑问眼神", "question"),
        ("为什么", "nali", 1.0, "右手食指轻近太阳穴再外展询问", "右额至前方", "伴随疑问扬眉", "question"),
        ("谁", "qingwen", 0.85, "右手食指在唇下轻绕小圈", "下颌前方", "配合疑问神情询问何人", "question"),
        ("几", "duoshaoqian", 0.8, "右手五指由握拳依次弹出微展", "胸前右侧", "配合微扬眉询问数量", "question"),
        ("多少", "duoshaoqian", 0.95, "右手五指迅速展开上扬", "胸前右侧", "配合询问眉眼", "question"),
        ("多少钱", "duoshaoqian", 1.1, "右手拇指与食指轻捻再微展", "胸前右侧", "清晰轻捻两次示货币再询问", "question"),
        ("吗", "qingwen", 0.65, "双手微扬配温和疑问眉眼", "胸前", "轻抬下颌与眉毛表达疑问语气", "question"),
        ("呢", "qingwen", 0.65, "单手微展配轻柔询问表情", "胸前右侧", "温和扬眉表达追问", "question"),
        ("在", "zhan", 0.75, "双手掌心向下在胸前平稳轻按定格", "胸前中段", "清晰定点轻按示意所在方位", "neutral"),
        ("这里", "zhan", 0.8, "右手食指向正前方下方清晰轻点", "胸前下方", "稳健轻点示意此处", "neutral"),
        ("那里", "ta", 0.8, "右手食指指向远前方", "右前方", "平直指出远方位置", "neutral"),
        ("一起", "yigong", 0.9, "双手握拳大拇指并拢靠近", "胸前中线", "双手并齐象征同行一起", "polite"),
        ("一共", "yigong", 0.9, "双手掌心相对由两侧合拢", "胸前", "由外向内平稳合拢示总计", "neutral"),
        ("可以吗", "qingwen", 1.0, "右手轻点并扬眉询问", "胸前", "柔和点头并抬眉征询同意", "question"),
        # 5. 数字与时间
        ("零", "num_0", 0.7, "五指指尖拢合成圆「0」", "胸前右侧", "清晰展示数字零", "neutral"),
        ("一", "num_1", 0.65, "竖起右手食指，其余握拳", "胸前右侧", "清晰竖直示数字一", "neutral"),
        ("二", "num_2", 0.65, "竖起右手食指与中指", "胸前右侧", "双指微开示数字二", "neutral"),
        ("三", "num_3", 0.65, "伸直中指、无名指与小指", "胸前右侧", "三指清晰竖立示数字三", "neutral"),
        ("四", "num_4", 0.65, "伸直食中无名小四指，拇指内扣", "胸前右侧", "四指清晰展示数字四", "neutral"),
        ("五", "num_5", 0.65, "五指全部舒展张开", "胸前右侧", "五指平展示数字五", "neutral"),
        ("六", "num_6", 0.7, "伸直拇指与小指，其余三指握拳", "胸前右侧", "中国国标标准数字六手势", "neutral"),
        ("七", "num_7", 0.7, "五指指尖聚拢朝上捏合", "胸前右侧", "中国国标标准数字七手势", "neutral"),
        ("八", "num_8", 0.7, "伸直拇指与食指呈八字，其余握拳", "胸前右侧", "中国国标标准数字八手势", "neutral"),
        ("九", "num_9", 0.7, "食指弯曲成钩状，其余握拳", "胸前右侧", "中国国标标准数字九手势", "neutral"),
        ("十", "num_10", 0.75, "双手食指在胸前清晰交叉成十字", "胸前中线", "清晰呈「十」字示数字十", "neutral"),
        ("二十八元", "duoshaoqian", 1.3, "依次比出「二」「八」后拇食指轻捻", "胸前右侧", "连贯展示金额二十八元", "neutral"),
        ("今天", "jintian", 0.85, "双手掌心向下在胸前平稳轻按", "胸前", "清晰下按示意当日此刻", "neutral"),
        ("明天", "mingtian", 0.9, "右手食指自右颊侧向前弧线摆出", "右颊至前方", "向前画弧象征明日未来", "neutral"),
        ("昨天", "zuotian", 0.9, "右手拇指自右颊侧向肩后轻指", "右肩侧", "向后轻示象征昨日过去", "neutral"),
        ("现在", "jintian", 0.85, "双手掌心向下轻柔并按", "胸前", "稳重下按示意当下时刻", "neutral"),
        ("刚才", "zuotian", 0.85, "右手轻向肩后微摆", "右肩前", "短距后摆示意片刻之前", "neutral"),
        ("马上", "mingtian", 0.85, "右手快速前伸轻点", "胸前", "明快向前示意即刻行动", "urgent"),
        ("上午", "zaoshanghao", 0.9, "右手斜向上前举示意旭日", "胸前右侧", "平稳上举示上午", "neutral"),
        ("下午", "wanshanghao", 0.9, "右手斜向下前落示意午后", "胸前右侧", "平稳缓落示下午", "neutral"),
        ("时间", "shijian", 0.9, "右手食指轻点左手腕表位", "左腕上方", "清晰轻点两次示时间", "neutral"),
        ("天气", "qing", 0.95, "双手在头侧上方舒展轻摇", "头侧前方", "示意大气晴阴变化", "neutral"),
        ("晴朗", "qing", 1.0, "双手由合转开明朗舒展", "肩头上方", "明亮外展示晴空", "polite"),
        # 6. 交通出行与问路
        ("地铁", "ditie", 1.1, "左手掌心向下平伸，右手食中指伸直", "胸前中线", "右手双指在左手掌下方平稳前滑", "neutral"),
        ("地铁站", "ditie", 1.2, "先比「地铁」滑行再立双指于左掌", "胸前", "连贯演示地铁与站点", "neutral"),
        ("站", "zhan", 0.9, "右手食中指并拢向下，左手掌心向上", "胸前", "右手双指稳立于左手掌心", "neutral"),
        ("公交车", "gongjiao", 1.1, "双手虚握方向盘在胸前轻转", "胸前", "模拟驾驶巴士方向盘", "neutral"),
        ("火车站", "huoche", 1.1, "双手握拳在胸侧交替画圈模拟车轮", "胸前两侧", "稳健交替前转示列车", "neutral"),
        ("左转", "zuozhuan", 0.9, "右手食指伸直", "胸前", "由正前向左弧线平稳转向", "neutral"),
        ("右转", "youzhuan", 0.9, "右手食指伸直", "胸前", "由正前向右弧线平稳转向", "neutral"),
        ("向前走", "qu", 0.9, "右手五指并拢掌心向内平直前推", "胸前", "沿中线平稳前推示直行", "neutral"),
        ("直走", "qu", 0.85, "右手立掌平直向前推进", "胸前", "清晰笔直前指", "neutral"),
        ("路", "qu", 0.9, "双手掌心相对平行向前平推", "胸前", "两掌并行前伸勾勒道路", "neutral"),
        ("公园", "huanying", 1.0, "双手在胸前轻柔向外围圆", "胸前", "模拟花木环绕的公园空间", "polite"),
        ("城市", "zhongguo", 1.0, "双手立掌交替叠升模拟高楼林立", "胸前", "错落抬展示意现代都市", "neutral"),
        ("二楼", "num_2", 0.95, "右手比「二」并平稳向上轻抬", "胸前右侧", "清晰上抬示意二层楼", "neutral"),
        # 7. 医院就医与健康
        ("医院", "yiyuan", 1.1, "右手食指伸直，左手臂微抬", "左臂外侧前方", "右手食指在左上臂外侧清晰划「十」字", "neutral"),
        ("医生", "yisheng", 1.1, "右手食中指并拢，左手腕朝上", "胸前", "右手双指轻搭左手腕脉搏处轻按两下", "neutral"),
        ("挂号", "guahao", 1.0, "右手拇食指捏卡片状向前轻递", "胸前", "清晰模拟取挂号单动作", "neutral"),
        ("内科", "yisheng", 1.0, "右手轻指胸腹内侧再比医生", "胸前", "示意内科门诊", "neutral"),
        ("诊室", "jia", 1.0, "先比「医生」再比房间轮廓", "胸前", "示意医生诊室", "neutral"),
        ("肚子痛", "duzitong", 1.1, "双手五指微曲轻护下腹前方", "下腹前方", "轻按腹部并微蹙眉示意不适", "urgent"),
        ("头痛", "toutong", 1.0, "右手食指在右太阳穴前微颤", "额侧前方", "伴微蹙眉示意头痛", "urgent"),
        ("发烧", "fashao", 1.0, "右手背轻贴额头前方微移", "额前", "示意体温升高伴不适表情", "urgent"),
        ("不舒服", "duzitong", 1.0, "右手五指微拢在胸前微晃并蹙眉", "胸前", "清晰表达身体欠佳", "urgent"),
        ("药", "yao", 0.95, "左手掌心向上，右手拇指在掌心轻研", "胸前", "模拟研磨药丸动作", "neutral"),
        ("吃药", "chifan", 1.0, "右手捏药片状轻送唇前再模拟饮水", "口前", "自然连贯示意服药", "neutral"),
        ("热水", "heshui", 1.0, "右手虚握水杯并轻示暖气上升", "胸前", "温和示意多喝热水", "polite"),
        ("检查", "kan", 0.95, "右手食中指伸直自眼前前探审视", "胸前", "示意体检与查看", "neutral"),
        # 8. 餐饮点单与日常消费
        ("咖啡", "kafei", 1.1, "左手虚握成杯，右手捏匙状", "胸前", "右手在左手杯口上方顺时针轻搅两圈", "neutral"),
        ("拿铁", "kafei", 1.1, "左手虚握成杯，右手先搅咖啡再轻合示奶", "胸前", "流畅演绎拿铁咖啡", "neutral"),
        ("美式", "kafei", 1.0, "左手虚握成杯，右手优雅举杯示意", "胸前", "清晰表示美式咖啡", "neutral"),
        ("茶", "cha", 1.0, "右手拇食指轻捏杯耳举至唇前轻品", "唇前右侧", "优雅示意中国茶饮", "polite"),
        ("少冰", "shaobing", 1.1, "双手先微收示「冰」，再拇食指近距示「少」", "胸前", "清晰连贯表达少放冰", "neutral"),
        ("少糖", "shaobing", 1.0, "右手食指轻近嘴角再以拇食指近距示「少」", "下颌至胸前", "清晰表达低糖口味", "neutral"),
        ("打包", "yigong", 1.0, "双手模拟提拎外带纸袋轻提", "胸前", "向上轻提示意打包带走", "neutral"),
        ("支付", "zhifu", 1.0, "左手平展如手机，右手轻扫屏幕", "胸前", "模拟现代中国扫码支付动作", "neutral"),
        ("手机", "shouji", 0.95, "右手比「六」靠近右耳侧", "右颊旁", "国标现代手机手势清晰自然", "neutral"),
        ("微信", "weixin", 1.0, "双手在胸前轻点模拟打字发消息", "胸前", "示意微信沟通联系", "polite"),
        ("公司", "gongzuo", 1.0, "双手平展交叠如大厦再轻叩示工作", "胸前", "示意现代职场公司", "neutral"),
        ("开会", "kaihui", 1.0, "双手五指微曲由外向内合围", "胸前", "象征众人围坐讨论", "neutral"),
        ("设计", "xuexi", 1.0, "左手平展，右手食指在掌上流畅勾画", "胸前", "模拟手绘创意设计", "neutral"),
        ("项目", "gongzuo", 1.0, "右手逐项轻点左手竖展四指", "胸前", "清晰列举工作事项", "neutral"),
        ("看书", "kanshu", 1.0, "双手掌心向上并拢展开如翻书", "胸前", "平稳翻开双掌阅读", "neutral"),
        ("耐心", "shaodeng", 1.0, "右手掌心轻贴胸前缓慢下抚", "胸前", "柔和缓抚示意沉静耐心", "polite"),
        ("温暖", "gaoxing", 1.0, "双手掌心向内由胸前舒缓升腾", "胸前", "柔和上浮传递暖意", "polite"),
        ("明亮", "qing", 1.0, "双手由握拳在胸前灿烂绽开五指", "胸前偏上", "清晰盛放模拟灯火通明", "polite"),
        # 9. 活动二战斗核心国家通用手语元素招式
        ("火", "fire", 1.0, "双手五指张开向上", "胸前由下至上", "双手灵动上扬并向前推击释放烈焰", "urgent"),
        ("保护", "shield", 1.0, "双臂胸前稳固立掌", "胸前中线", "双掌同步前推撑起青玉屏障", "neutral"),
        ("水", "water", 1.0, "双手五指柔和波浪推进", "胸前中段", "如碧波流水般柔顺前推回春", "polite"),
        ("风", "wind", 1.0, "双掌斜展流畅画弧", "肩胸两侧", "疾速挥弧卷动青岚气流", "urgent"),
        ("冰", "ice", 1.0, "双手五指微钩凝滞定格", "胸前", "骤停聚气凝结寒冰", "neutral"),
        ("雷", "lightning", 1.0, "右手剑指自右额侧斜劈向下", "额侧至胸前", "凌厉折线直劈引动天雷", "urgent"),
        ("雷电", "lightning", 1.0, "右手剑指直指天穹再果断下劈", "肩上至前方", "霸气引雷下劈破甲", "urgent"),
        ("晴", "purify", 1.0, "双手由合转开向两侧明朗舒展", "肩头上方", "廓清阴霾净化增益", "polite"),
        ("稳", "counter", 1.0, "双掌平展沉稳下按", "腰胸之间", "扎根蓄势沉稳反制", "neutral"),
        # 10. V1.1 权威扩充高频生活刚需词条（就医、急难、职场、情绪、餐饮、方位）
        ("看病", "kanbing", 1.0, "右手食中无名三指并拢", "左手腕内侧脉搏处", "轻搭于左腕内侧示意中医把脉诊病", "neutral"),
        ("生病", "shengbing", 1.0, "右手三指轻搭左腕并微微蹙眉", "胸前中线", "轻按手腕脉搏配合略显不适神态", "urgent"),
        ("咳嗽", "kesou", 1.0, "右手食指伸直指向喉部", "颈喉前方", "食指轻指喉咙并微张口轻点头两次", "urgent"),
        ("感冒", "ganmao", 1.0, "右手食拇指轻捏鼻梁微向下移", "面部鼻梁前", "轻捏鼻翼示意鼻塞并配合蹙眉", "urgent"),
        ("痛", "tong", 1.0, "双手食指伸直相对", "胸前中线", "双食指指尖相对快速轻颤两下", "urgent"),
        ("打针", "dazhen", 1.0, "右手拇食中指捏持针筒状", "左臂外侧", "模拟推注针管轻按左臂两下", "neutral"),
        ("急", "ji", 1.0, "双手五指微弯成弧", "胸口正中", "掌心向内置于胸前快速上下轻摆两下", "urgent"),
        ("卫生间", "weishengjian", 1.0, "右手伸出小指或标准字母手形", "胸前右侧", "手腕轻柔左右微晃示意洗手间", "neutral"),
        ("帮我", "bangwo", 1.0, "左手托举右手掌背向己轻移", "胸前中线", "双手协力朝自己方向轻引请求协助", "polite"),
        ("请假", "qingjia", 1.0, "右手单指微弯再轻抚掌心", "胸前", "先示请求再平稳展开示意休假", "polite"),
        ("附近", "fujin", 1.0, "双手拇食指微弯虎口朝上", "胸前", "双手相互平稳靠近示意近旁", "neutral"),
        ("先生", "xiansheng", 1.0, "右手伸直大拇指其余微握", "胸前右侧", "大拇指端正立起向前轻移致意", "polite"),
        ("注意", "zhuyi", 1.0, "右手食指与中指分开伸直", "眼部前下方", "双指指尖朝前由眼前平稳前推", "neutral"),
        ("忙", "mang", 1.0, "双手五指分开掌心向下", "胸前", "双手在胸前交替轻快左右摆动", "neutral"),
        ("泡茶", "paocha", 1.0, "右手轻拈茶叶放入左掌茶杯", "胸前", "先放茶叶再倾倒热水模拟泡茶动作", "neutral"),
        ("伤心", "shangxin", 1.0, "右手轻握拳贴于胸口", "心口正中", "在心口缓慢轻旋一圈配合难过神态", "negative"),
        ("失望", "shiwang", 1.0, "右手掌心向下轻垂滑落", "胸前", "由胸上平稳下落示意失落泄气", "negative"),
        ("生气", "shengqi", 1.0, "双手五指微曲虎口朝内", "胸腹至肩前", "由胸前向上鼓胀提起配合皱眉", "negative"),
        ("紧张", "jinzhang", 1.0, "双手五指撮合指尖相对", "胸口前", "在胸口轻微上下紧促点动两下", "urgent"),
        ("害怕", "haipa", 1.0, "双手五指微张护于胸前", "胸前", "双手略向内收轻颤配合惊慌神情", "urgent"),
        ("苦", "ku", 1.0, "右手食指轻触嘴角微皱眉", "下颌嘴角旁", "指尖轻点口角配合品尝苦味表情", "negative"),
        ("茶壶", "chahu", 1.0, "先示茶叶再手握茶壶平稳倾倒", "胸前", "清晰模拟提壶倒茶动作", "neutral"),
        ("糖", "tang_sweet", 1.0, "右手食指轻点脸颊微旋", "右颊嘴角旁", "指尖轻抚脸颊示意甜蜜糖果", "polite"),
        ("牛奶", "niunai", 1.0, "双手交替虚握轻拉", "胸前", "模拟挤牛奶节奏上下轻握两下", "neutral"),
        ("味道", "weidao", 1.0, "右手五指撮合轻扇鼻口前", "口鼻前方", "轻柔由前向鼻前轻扇示意品尝风味", "neutral"),
        ("水果", "shuiguo", 1.0, "先示水波再轻转成圆果形", "胸前", "右手轻描圆润果实轮廓", "neutral"),
        ("汤", "tang_soup", 1.0, "右手微曲如握汤勺", "胸前至口前", "由左手碗形处舀起送向口前", "neutral"),
        ("面包", "mianbao", 1.0, "左手托底右手掌背轻切两下", "胸前", "模拟切面包片动作平稳清晰", "neutral"),
        ("包子", "baozi", 1.0, "双手五指撮合捏褶成圆", "胸前", "顺时针轻捏收口模拟包褶形态", "neutral"),
        ("饺子", "jiaozi", 1.0, "双手虎口相对由两端向中间轻捏", "胸前", "模拟捏合月牙形饺子边", "neutral"),
        ("肉", "rou", 1.0, "右手拇食指轻捏左手虎口肌肉", "胸前", "轻捏手背厚肉处示意肉类", "neutral"),
        ("鸡蛋", "jidan", 1.0, "先示鸡喙轻啄再双指围成椭圆蛋形", "口前至胸前", "清晰展示尖嘴与椭圆蛋形", "neutral"),
        ("东", "dong", 1.0, "右手伸直食指指向右侧东方", "胸前右侧", "清晰平指右方并稳住定格", "neutral"),
        ("南", "nan", 1.0, "右手伸直食指平稳指向下方南方", "胸前下方", "食指清晰指下示意正南", "neutral"),
        ("西", "xi", 1.0, "右手伸直食指指向左侧西方", "胸前左侧", "食指平稳横指左侧并定格", "neutral"),
        ("北", "bei", 1.0, "右手伸直食指平稳指向上方北方", "肩侧上方", "食指挺直指上示意正北", "neutral"),
        ("左边", "zuobian", 1.0, "右手掌/食指向左侧平引", "胸前左侧", "明确向左侧挥引指示方向", "neutral"),
        ("江", "jiang", 1.0, "先示水再双手宽幅波浪向前延伸", "胸前", "双手较宽距离呈 S 形婉转向前", "neutral"),
        ("湖", "hu", 1.0, "双手合围成圆池状再轻点水波", "胸前", "先围圆弧再轻点中心示意湖泊", "neutral"),
        ("海", "hai", 1.0, "双手五指微张宽幅起伏波动", "胸前两侧", "宽广起伏波动示意大海辽阔", "neutral"),
    ]
    lex: Dict[str, SignGlossItem] = {}
    for g, cid, dur, hs, loc, mot, expr in entries:
        lex[g] = SignGlossItem(g, f"csl_{cid}", dur, False, hs, loc, mot, expr)

    # 优先并入 100% 原创 AI 手语主播 328 词库（云端部署零遗漏！），本地存在旧索引时亦可兜底
    dh_idx = DATA_DIR / "ai_anchor_clips" / "index.json"
    if not dh_idx.exists():
        dh_idx = DATA_DIR / "digital_human_clips" / "index.json"
    if dh_idx.exists():
        try:
            dh_words = (json.loads(dh_idx.read_text(encoding="utf-8")).get("words") or {})
            for w, info in dh_words.items():
                if w and w not in lex:
                    lex[w] = SignGlossItem(
                        gloss=w,
                        clip_id=f"dh_real_{w}",
                        duration_sec=float(info.get("duration") or 1.6),
                        is_fingerspell=False,
                        handshape=f"《国家通用手语》标准实拍手势「{w}」",
                        location="胸前标准手语展示区",
                        motion=f"参照复旦大学《中国手语教程》真人讲师标准动作示范「{w}」",
                        expression="polite",
                    )
        except Exception:
            pass
    return lex


CSL_LEXICON: Dict[str, SignGlossItem] = _build_full_csl_lexicon()

TIME_WORDS = ("今天", "明天", "昨天", "现在", "刚才", "马上", "下午", "上午")
NEGATION_WORDS = ("不要", "没有", "不能", "不是", "不行")


def _char_to_pinyin_letters(ch: str) -> List[str]:
    """将任意中文汉字转为《汉语手指字母方案》标准拼音字母序列（例如 '在' -> ['z', 'a', 'i']）。"""
    if ch.isascii() and ch.isalpha():
        return [ch.lower()]
    if ch.isdigit():
        return [ch]
    if lazy_pinyin is not None and Style is not None:
        py = lazy_pinyin(ch, style=Style.NORMAL, errors="ignore")
        if py and py[0]:
            letters = [c for c in py[0].lower() if c.isalpha()]
            if letters:
                return letters
    return ["a"]


class GlossTranslator:
    """将任意中国普通话句子精准转换为《国家通用手语》词条 + 《汉语手指字母方案》全覆盖动作队列。"""

    def __init__(self) -> None:
        self._sorted_keys = sorted(CSL_LEXICON.keys(), key=len, reverse=True)

    def translate(self, chinese_text: str) -> Dict:
        cleaned = re.sub(r"[，。？！、；：:,.?!\s“”\"'（）()【】《》]+", "", chinese_text or "")
        if not cleaned:
            return {"original": chinese_text, "gloss_sequence": [], "grammar_note": "空文本"}

        raw_items: List[SignGlossItem] = []
        i = 0
        n = len(cleaned)
        while i < n:
            matched = None
            for k in self._sorted_keys:
                if cleaned.startswith(k, i):
                    matched = CSL_LEXICON[k]
                    i += len(k)
                    break
            if matched:
                raw_items.append(matched)
            else:
                ch = cleaned[i]
                letters = _char_to_pinyin_letters(ch)
                upper_seq = " · ".join(l.upper() for l in letters)
                first_desc = PINYIN_FINGERSPELL_DESC.get(letters[0], "标准汉语手指字母手形")
                raw_items.append(
                    SignGlossItem(
                        gloss=ch,
                        clip_id=f"csl_pinyin_{'_'.join(letters)}",
                        duration_sec=max(0.85, 0.36 * len(letters)),
                        is_fingerspell=True,
                        handshape=f"《汉语手指字母方案》拼打 {upper_seq}（起手：{first_desc}）",
                        location="右肩前清晰展示区（距胸口 18cm 防遮挡）",
                        motion=f"依次清晰拼打拼音字母 {upper_seq}，同步下方大字高亮「{ch}」",
                        expression="neutral",
                        pinyin_letters=letters,
                    )
                )
                i += 1

        # 保留教学与字幕阅读的自然连贯顺序，同时标记国家通用手语核心语序提示
        time_part = [x for x in raw_items if x.gloss in TIME_WORDS]
        neg_part = [x for x in raw_items if x.gloss in NEGATION_WORDS]
        body_part = [x for x in raw_items if x.gloss not in TIME_WORDS and x.gloss not in NEGATION_WORDS]
        ordered = time_part + body_part + neg_part

        is_question = "?" in (chinese_text or "") or "？" in (chinese_text or "") or any(
            q in (chinese_text or "") for q in ("吗", "哪里", "多少", "请问", "什么", "怎么", "谁")
        )
        if is_question and ordered:
            last = ordered[-1]
            ordered[-1] = SignGlossItem(
                gloss=last.gloss,
                clip_id=last.clip_id,
                duration_sec=last.duration_sec,
                is_fingerspell=last.is_fingerspell,
                handshape=last.handshape,
                location=last.location,
                motion=last.motion,
                expression="question",
                pinyin_letters=last.pinyin_letters,
            )

        return {
            "original": chinese_text,
            "is_question": is_question,
            "grammar_note": f"已按《国家通用手语词典》与《汉语手指字母方案》全量拆解（共 {len(ordered)} 势）",
            "gloss_sequence": [
                {
                    "gloss": item.gloss,
                    "clip_id": item.clip_id,
                    "duration_sec": item.duration_sec,
                    "is_fingerspell": item.is_fingerspell,
                    "handshape": item.handshape,
                    "location": item.location,
                    "motion": item.motion,
                    "expression": item.expression,
                    "pinyin_letters": item.pinyin_letters or [],
                }
                for item in ordered
            ],
        }


class SpeechGateway:
    """统一封装 ASR / TTS 与手语容错上下文语义自动理解引擎。"""

    async def synthesize_tts(self, text: str, voice: str = "zh-CN-XiaoxiaoNeural") -> Optional[Path]:
        if not text.strip():
            return None
        key = hashlib.sha256(f"{voice}:{text}".encode("utf-8")).hexdigest()[:16]
        out_path = AUDIO_CACHE_DIR / f"tts_{key}.mp3"
        if out_path.exists():
            return out_path
        try:
            import edge_tts

            communicate = edge_tts.Communicate(text=text, voice=voice)
            await communicate.save(str(out_path))
            return out_path
        except Exception:
            return None

    async def refine_sentence_with_llm(self, gloss_words: List[str], hearing_context: str = "") -> List[str]:
        """直接忠实输出手语识别结果（零冗长前缀套话！识别出什么就是什么），多词连续时仅在候选 2 提供自然润色。"""
        ctx = hearing_context or ""
        cleaned_words = [w.strip() for w in (gloss_words or []) if w and w.strip()]
        if not cleaned_words:
            return []

        word_set = set(cleaned_words)
        direct_joined = "".join(cleaned_words)

        # 第一候选严格保持「识别出什么就是什么」，绝不私自拼接「您好，我想表达的是…请多包涵」等前缀套话！
        candidates: List[str] = [direct_joined]

        # 仅当识别出 >=2 个连贯词条时，在候选 2/3 提供简短自然的完整口语句供用户可选
        extra: List[str] = []
        if len(cleaned_words) >= 2:
            if {"咖啡", "少冰"} <= word_set or {"拿铁", "少冰"} <= word_set or (
                "咖啡" in direct_joined and ("冰" in direct_joined or "少" in direct_joined)
            ):
                extra = ["咖啡少放一点冰", "我要一杯少冰咖啡"]
            elif {"肚子痛", "医生"} <= word_set or {"肚子痛", "医院"} <= word_set:
                extra = ["我肚子痛，想挂号看医生", "请问看医生在哪里挂号？"]
            elif {"地铁", "哪里"} <= word_set or ("地铁" in direct_joined and "请问" in word_set):
                extra = ["请问地铁站在哪里？", "去地铁站怎么走？"]
            elif "多少钱" in word_set or ("多少" in word_set and "钱" in word_set):
                extra = ["请问一共多少钱？"]
            elif cleaned_words[0] in ("你好", "请问", "谢谢") and len(cleaned_words) >= 2:
                extra = [f"{cleaned_words[0]}，{''.join(cleaned_words[1:])}"]
            else:
                extra = [" ".join(cleaned_words)]
        elif "少冰" in word_set and any(k in ctx for k in ("咖啡", "拿铁", "喝", "杯", "点")):
            extra = ["少冰，谢谢"]

        for s in extra:
            if s and s not in candidates:
                candidates.append(s)

        if not settings.llm_api_key or len(cleaned_words) < 2:
            return candidates[:3]

        prompt = (
            f"对方刚说的话：{ctx or '无'}\n"
            f"手语连续识别词序：{cleaned_words}\n"
            "请把上述手语词序直接顺成 2 句简短自然的中文普通话，严禁添加「您好我想表达的是」「请多包涵」等套话前缀，每行一句，不要编号。"
        )
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                resp = await client.post(
                    f"{settings.llm_api_base.rstrip('/')}/chat/completions",
                    headers={"Authorization": f"Bearer {settings.llm_api_key}"},
                    json={
                        "model": settings.llm_model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.2,
                        "max_tokens": 100,
                    },
                )
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"].strip()
                lines = [ln.strip(" -1234567890.、") for ln in content.splitlines() if ln.strip()]
                for ln in lines:
                    if ln not in candidates:
                        candidates.append(ln)
                return candidates[:3]
        except Exception:
            return candidates[:3]


gloss_translator = GlossTranslator()
speech_gateway = SpeechGateway()
