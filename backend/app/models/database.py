from datetime import datetime, timezone
from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Integer, String, Text, create_engine, text
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

from app.config import settings

connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
engine = create_engine(settings.database_url, connect_args=connect_args, future=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
Base = declarative_base()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class UserProfile(Base):
    __tablename__ = "user_profiles"

    id = Column(String(64), primary_key=True)
    nickname = Column(String(64), nullable=False, default="手语学习者")
    active_avatar_id = Column(String(64), nullable=True)
    created_at = Column(DateTime(timezone=True), default=utcnow)


class CustomAvatar(Base):
    __tablename__ = "custom_avatars"

    id = Column(String(64), primary_key=True)
    user_id = Column(String(64), ForeignKey("user_profiles.id"), nullable=False, index=True)
    name = Column(String(64), nullable=False)
    avatar_type = Column(String(32), nullable=False, default="human_avaturn")
    source_photo_path = Column(String(255), nullable=True)
    glb_url = Column(String(512), nullable=False)
    rig_profile = Column(String(64), nullable=False, default="unity_humanoid_30_fingers_arkit52")
    moderation_status = Column(String(32), nullable=False, default="approved")
    created_at = Column(DateTime(timezone=True), default=utcnow)


class CourseEpisode(Base):
    __tablename__ = "course_episodes"

    id = Column(Integer, primary_key=True, autoincrement=True)
    series_name = Column(String(128), nullable=False)
    category = Column(String(32), nullable=False, default="基础入门")
    episode_num = Column(String(16), nullable=False)
    title = Column(String(128), nullable=False)
    duration = Column(String(16), nullable=False)
    instructor = Column(String(64), nullable=False)
    bvid = Column(String(32), nullable=False, default="")
    cid = Column(String(32), nullable=False, default="")
    page_num = Column(Integer, nullable=False, default=1)
    source_institution = Column(String(128), nullable=False)
    source_url = Column(String(512), nullable=False)
    embed_url = Column(String(512), nullable=False)
    copyright_notice = Column(String(255), nullable=False)
    focus_gloss = Column(String(64), nullable=False)
    completed = Column(Boolean, default=False)


class MomentPost(Base):
    __tablename__ = "moment_posts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    author_id = Column(String(64), nullable=False, index=True)
    author_name = Column(String(64), nullable=False)
    content = Column(Text, nullable=False)
    media_type = Column(String(24), nullable=False, default="none")
    media_url = Column(String(512), nullable=True)
    moderation_status = Column(String(32), nullable=False, default="approved")
    moderation_reason = Column(String(255), nullable=True)
    likes_count = Column(Integer, nullable=False, default=0)
    report_count = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime(timezone=True), default=utcnow)

    comments = relationship("MomentComment", back_populates="post", cascade="all, delete-orphan")


class MomentComment(Base):
    __tablename__ = "moment_comments"

    id = Column(Integer, primary_key=True, autoincrement=True)
    post_id = Column(Integer, ForeignKey("moment_posts.id"), nullable=False, index=True)
    author_id = Column(String(64), nullable=False)
    author_name = Column(String(64), nullable=False)
    content = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow)

    post = relationship("MomentPost", back_populates="comments")


class BlockedUser(Base):
    __tablename__ = "blocked_users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(64), nullable=False, index=True)
    blocked_user_id = Column(String(64), nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow)


class DialogueRecord(Base):
    __tablename__ = "dialogue_records"

    id = Column(String(64), primary_key=True)
    user_id = Column(String(64), nullable=False, index=True)
    nickname = Column(String(64), nullable=False)
    scenario = Column(String(64), nullable=False)
    total_score = Column(Integer, nullable=False)
    handshape_score = Column(Integer, nullable=False)
    fluency_score = Column(Integer, nullable=False)
    semantics_score = Column(Integer, nullable=False)
    coherence_score = Column(Integer, nullable=False)
    award_title = Column(String(64), nullable=False)
    certificate_serial = Column(String(64), nullable=False, unique=True)
    summary_feedback = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utcnow)


class BattleRecord(Base):
    __tablename__ = "battle_records"

    id = Column(String(64), primary_key=True)
    room_code = Column(String(16), nullable=True)
    mode = Column(String(16), nullable=False)
    player_id = Column(String(64), nullable=False)
    opponent_name = Column(String(64), nullable=False)
    winner = Column(String(16), nullable=False)
    player_remaining_hp = Column(Integer, nullable=False)
    opponent_remaining_hp = Column(Integer, nullable=False)
    turns = Column(Integer, nullable=False)
    practiced_signs_csv = Column(Text, nullable=False, default="")
    created_at = Column(DateTime(timezone=True), default=utcnow)


def _bili_course(
    num: str,
    category: str,
    title: str,
    dur: str,
    instructor: str,
    bvid: str,
    cid: str,
    focus_gloss: str,
    page_num: int = 1,
    institution: str = "哔哩哔哩公开课 · 真人实拍《国家通用手语》教学",
) -> dict:
    p_query = f"?p={page_num}" if page_num > 1 else ""
    return {
        "series_name": f"《国家通用手语》真人实拍视频课 · {category}",
        "category": category,
        "episode_num": num,
        "title": title,
        "duration": dur,
        "instructor": instructor,
        "bvid": bvid,
        "cid": cid,
        "page_num": page_num,
        "source_institution": f"{institution}（原视频号 {bvid} P{page_num}）",
        "source_url": f"https://www.bilibili.com/video/{bvid}{p_query}",
        "embed_url": (
            f"https://player.bilibili.com/player.html?isOutside=true"
            f"&bvid={bvid}&cid={cid}&p={page_num}&high_quality=1&danmaku=0&autoplay=0"
        ),
        "copyright_notice": "真实真人视频版权归原出版方、讲师及哔哩哔哩发布方所有，本软件内置直看并永久标注出处与原址。",
        "focus_gloss": focus_gloss,
    }


COURSE_CATEGORIES_ORDER = ["基础入门", "出行与就医", "生活与社交", "理论与职场", "实战与手语歌"]

# 36 节 100% 经 API 核验的真实人类讲师出镜高清实拍手语教学视频（严格按真实内容精准分入 5 大类）
AUTHORITATIVE_COURSES_SEED = [
    # ================= 一、基础入门（01~08：零基础启蒙、问候、致谢道歉、时间） =================
    _bili_course(
        "01", "基础入门", "复旦大学《中国手语教程》第一课：问候", "06:26",
        "倪兰 · 复旦音像", "BV1KA411V7KC", "327619227", "你好，请问您贵姓？",
        page_num=1, institution="复旦大学音像出版社官方配套真人视频",
    ),
    _bili_course(
        "02", "基础入门", "国家通用标准规范手语 · 零基础学起（第 01 讲）", "14:53",
        "国家通用手语讲师", "BV1iUtSehEdx", "25960383449", "你好，欢迎学习国家通用手语",
    ),
    _bili_course(
        "03", "基础入门", "聋校姬老师 · 手语问候教程（第 2 讲）", "03:08",
        "聋校姬老师", "BV1av4y1K7Ht", "713627299", "早上好，晚上好，好久不见",
        institution="武汉特殊教育学校 · 聋校姬老师实拍",
    ),
    _bili_course(
        "04", "基础入门", "大家学手语 100 句 · 问候与自我介绍", "11:51",
        "葛玉红 老师", "BV1Hs411E7aP", "46789633", "你好，我叫林清，很高兴认识你",
        page_num=2, institution="《大家学手语 100 句》主讲：葛玉红",
    ),
    _bili_course(
        "05", "基础入门", "大家学手语 100 句 · 致谢与礼貌回应", "01:31",
        "葛玉红 老师", "BV1Hs411E7aP", "46789766", "非常感谢，不用客气",
        page_num=7, institution="《大家学手语 100 句》主讲：葛玉红",
    ),
    _bili_course(
        "06", "基础入门", "大家学手语 100 句 · 道歉与道别", "02:00",
        "葛玉红 老师", "BV1Hs411E7aP", "46790056", "对不起，没关系，再见",
        page_num=8, institution="《大家学手语 100 句》主讲：葛玉红",
    ),
    _bili_course(
        "07", "基础入门", "复旦大学《中国手语教程》第二课：学习", "07:14",
        "倪兰 · 复旦音像", "BV1KA411V7KC", "327628144", "我每天学习中国国家通用手语",
        page_num=2, institution="复旦大学音像出版社官方配套真人视频",
    ),
    _bili_course(
        "08", "基础入门", "大家学手语 100 句 · 时间、星期几与日期", "02:50",
        "葛玉红 老师", "BV1Hs411E7aP", "46790527", "今天星期三下午三点半见",
        page_num=19, institution="《大家学手语 100 句》主讲：葛玉红",
    ),

    # ================= 二、出行与就医（09~16：问路、出行、旅游、医院挂号看病） =================
    _bili_course(
        "09", "出行与就医", "复旦大学《中国手语教程》第七课：出行", "06:35",
        "倪兰 · 复旦音像", "BV1KA411V7KC", "327883183", "请问坐地铁去火车站怎么走？",
        page_num=7, institution="复旦大学音像出版社官方配套真人视频",
    ),
    _bili_course(
        "10", "出行与就医", "大家学手语 100 句 · 实用问路表达", "02:32",
        "葛玉红 老师", "BV1Hs411E7aP", "46790072", "请问地铁站在哪里？向前走左转",
        page_num=10, institution="《大家学手语 100 句》主讲：葛玉红",
    ),
    _bili_course(
        "11", "出行与就医", "手语学堂 · 认识、自我介绍与问路篇", "05:46",
        "鑫野玩家", "BV1yb4y1y72q", "414718825", "请问去医院往哪边走？",
    ),
    _bili_course(
        "12", "出行与就医", "复旦大学《中国手语教程》第十课：旅游", "08:25",
        "倪兰 · 复旦音像", "BV1KA411V7KC", "327887440", "我们周末去杭州西湖旅游",
        page_num=10, institution="复旦大学音像出版社官方配套真人视频",
    ),
    _bili_course(
        "13", "出行与就医", "聋校姬老师 · 就医手语（第 5 讲）", "02:13",
        "聋校姬老师", "BV18A4y1R7dd", "745592981", "我头痛发烧，请问挂号处在哪里？",
        institution="武汉特殊教育学校 · 聋校姬老师实拍",
    ),
    _bili_course(
        "14", "出行与就医", "大家学手语 100 句 · 看病与就医沟通", "03:45",
        "葛玉红 老师", "BV1Hs411E7aP", "46790105", "我肚子痛，需要看医生和拿药",
        page_num=12, institution="《大家学手语 100 句》主讲：葛玉红",
    ),
    _bili_course(
        "15", "出行与就医", "手语公益小课堂 · 第七课：医院专题", "04:55",
        "小迟不迟到Chi", "BV1t2dNYGEM6", "29317859235", "这个药每天吃三次，多喝热水",
    ),
    _bili_course(
        "16", "出行与就医", "医用手语实战课程（聋人交往与问诊语法）", "42:12",
        "赵老师手语课堂", "BV1aK421e7YX", "1484812658", "请问您哪里不舒服？持续几天了？",
        institution="赵老师手语课堂 · 医护手语实战公开课",
    ),

    # ================= 三、生活与社交（17~24：家庭、购物、天气、兴趣、节日、聚会、求助） =================
    _bili_course(
        "17", "生活与社交", "复旦大学《中国手语教程》第三课：家庭", "06:16",
        "倪兰 · 复旦音像", "BV1KA411V7KC", "327631462", "爸爸妈妈和家人都在家吃饭",
        page_num=3, institution="复旦大学音像出版社官方配套真人视频",
    ),
    _bili_course(
        "18", "生活与社交", "复旦大学《中国手语教程》第八课：购物", "06:14",
        "倪兰 · 复旦音像", "BV1KA411V7KC", "327884263", "请问这个一共多少钱？手机支付",
        page_num=8, institution="复旦大学音像出版社官方配套真人视频",
    ),
    _bili_course(
        "19", "生活与社交", "大家学手语 100 句 · 商场购物实用句", "02:33",
        "葛玉红 老师", "BV1Hs411E7aP", "46790082", "请问这杯咖啡可以少冰少糖吗？",
        page_num=11, institution="《大家学手语 100 句》主讲：葛玉红",
    ),
    _bili_course(
        "20", "生活与社交", "复旦大学《中国手语教程》第五课：天气", "07:14",
        "倪兰 · 复旦音像", "BV1KA411V7KC", "327880946", "今天天气晴朗，明天可能会下雨",
        page_num=5, institution="复旦大学音像出版社官方配套真人视频",
    ),
    _bili_course(
        "21", "生活与社交", "复旦大学《中国手语教程》第四课：兴趣", "06:48",
        "倪兰 · 复旦音像", "BV1KA411V7KC", "327635370", "我喜欢看书、画画和运动",
        page_num=4, institution="复旦大学音像出版社官方配套真人视频",
    ),
    _bili_course(
        "22", "生活与社交", "复旦大学《中国手语教程》第六课：节日", "07:47",
        "倪兰 · 复旦音像", "BV1KA411V7KC", "327882451", "祝你新年快乐，身体健康",
        page_num=6, institution="复旦大学音像出版社官方配套真人视频",
    ),
    _bili_course(
        "23", "生活与社交", "复旦大学《中国手语教程》第九课：聚会", "08:11",
        "倪兰 · 复旦音像", "BV1KA411V7KC", "327885793", "周末和朋友一起聚会聊天很开心",
        page_num=9, institution="复旦大学音像出版社官方配套真人视频",
    ),
    _bili_course(
        "24", "生活与社交", "大家学手语 100 句 · 请求帮助与提供帮助", "04:53",
        "葛玉红 老师", "BV1Hs411E7aP", "46790166", "请问可以帮我一下吗？没问题",
        page_num=13, institution="《大家学手语 100 句》主讲：葛玉红",
    ),

    # ================= 四、理论与职场（25~31：构成原则、手语种类、学习法、词根、职场） =================
    _bili_course(
        "25", "理论与职场", "张钟老师手语教程 · 手语的定义及构成原则", "08:27",
        "张钟 老师", "BV17k1fYEEsW", "26161972659", "手形、手位、方向、动作与表情",
        institution="张钟老师《国家通用手语》名师理论精讲",
    ),
    _bili_course(
        "26", "理论与职场", "张钟老师手语教程 · 自然手语与通用手语辨析", "12:09",
        "张钟 老师", "BV1uf1fYqE4W", "26162037827", "自然手语和国家通用手语的区别",
        institution="张钟老师《国家通用手语》名师理论精讲",
    ),
    _bili_course(
        "27", "理论与职场", "张钟老师手语教程 · 学习手语的方法和作用", "04:07",
        "张钟 老师", "BV1oz1eYVEbN", "26162039018", "每天坚持练习手势与面部表情",
        institution="张钟老师《国家通用手语》名师理论精讲",
    ),
    _bili_course(
        "28", "理论与职场", "手语词根学习法 · 以“水”为词根举一反三", "04:26",
        "赵老丝的手语日记", "BV1EP4y127oK", "884816351", "水、河、海、洗、汤等词根联想",
    ),
    _bili_course(
        "29", "理论与职场", "张钟老师手语教程 · 职业、职务、职称与学位（上）", "12:32",
        "张钟 老师", "BV1oz1eYVE8Y", "26162168045", "医生、老师、工程师与设计师",
        institution="张钟老师《国家通用手语》名师理论精讲",
    ),
    _bili_course(
        "30", "理论与职场", "张钟老师手语教程 · 职业、职务、职称与学位（下）", "10:44",
        "张钟 老师", "BV1jz1eY5EfW", "26162168363", "经理、研究员、本科与硕士",
        institution="张钟老师《国家通用手语》名师理论精讲",
    ),
    _bili_course(
        "31", "理论与职场", "张钟老师手语教程 · 工作与职场常用表达", "07:49",
        "张钟 老师", "BV1MP2FYNEJs", "26162234570", "明天上午九点开会讨论项目",
        institution="张钟老师《国家通用手语》名师理论精讲",
    ),

    # ================= 五、实战与手语歌（32~36：综合对话、实用一句、公益实景、手语歌） =================
    _bili_course(
        "32", "实战与手语歌", "《中国手语教程》（初级）情景综合对话实战", "11:37",
        "倪兰教材配套", "BV1Rf3Lz7EdZ", "30841505883", "你好，请问你住在哪里？",
    ),
    _bili_course(
        "33", "实战与手语歌", "每日实用一句 · “抱歉我不会说话，你打手语可以吗”", "02:40",
        "biu塔塔", "BV1wM4y1j7q9", "1190136733", "抱歉，我不会说话，可以打手语吗？",
    ),
    _bili_course(
        "34", "实战与手语歌", "城市无障碍沟通实景短片 · 沟通·爱·尊重", "03:14",
        "宋晓波 · 随手执梦", "BV1dk1eY3ENW", "26164527740", "请多一点耐心，我们无障碍沟通",
    ),
    _bili_course(
        "35", "实战与手语歌", "北大手语 · 经典手语歌《追光者》逐句教学", "06:09",
        "北大手语", "BV1RA411t7Bm", "174166644", "如果说你是海上的烟火，我是浪花的泡沫",
        institution="北京大学手语社 · 经典手语歌教学",
    ),
    _bili_course(
        "36", "实战与手语歌", "手语韵律与连贯表达 · 《灯火里的中国》", "03:56",
        "会手语的Irene", "BV1DChizmE6f", "32052807648", "灯火里的中国青春婀娜",
    ),
]


def _ensure_course_columns() -> None:
    """Safely add new columns to existing SQLite course_episodes table without losing check-ins."""
    with engine.begin() as conn:
        cols = {row[1] for row in conn.execute(text("PRAGMA table_info(course_episodes)")).fetchall()}
        if not cols:
            return
        if "category" not in cols:
            conn.execute(text("ALTER TABLE course_episodes ADD COLUMN category VARCHAR(32) NOT NULL DEFAULT '基础入门'"))
        if "bvid" not in cols:
            conn.execute(text("ALTER TABLE course_episodes ADD COLUMN bvid VARCHAR(32) NOT NULL DEFAULT ''"))
        if "cid" not in cols:
            conn.execute(text("ALTER TABLE course_episodes ADD COLUMN cid VARCHAR(32) NOT NULL DEFAULT ''"))
        if "page_num" not in cols:
            conn.execute(text("ALTER TABLE course_episodes ADD COLUMN page_num INTEGER NOT NULL DEFAULT 1"))


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
    _ensure_course_columns()
    with SessionLocal() as db:
        if not db.query(UserProfile).filter(UserProfile.id == "demo_user").first():
            db.add(UserProfile(id="demo_user", nickname="林清", active_avatar_id="cn_real_female"))
            db.add(
                CustomAvatar(
                    id="cn_real_female",
                    user_id="demo_user",
                    name="林清（中国现代真人女主播）",
                    avatar_type="preset",
                    glb_url="./models/cn_real_female.glb",
                    rig_profile="unity_humanoid_30_fingers_arkit52",
                    moderation_status="approved",
                )
            )
            db.add(
                CustomAvatar(
                    id="cn_real_male",
                    user_id="demo_user",
                    name="顾言（中国现代真人男选手）",
                    avatar_type="preset",
                    glb_url="./models/cn_real_male.glb",
                    rig_profile="unity_humanoid_30_fingers_arkit52",
                    moderation_status="approved",
                )
            )

        # 无缝升级至 36 节真实真人实拍、5 大精准分类、带完整 bvid/cid/page_num 的课程库（保留打卡进度）
        existing_courses = db.query(CourseEpisode).all()
        needs_upgrade = (
            len(existing_courses) != len(AUTHORITATIVE_COURSES_SEED)
            or any(not (c.cid or "").strip() or not (c.bvid or "").strip() for c in existing_courses)
            or any((c.category or "") not in COURSE_CATEGORIES_ORDER for c in existing_courses)
        )
        if needs_upgrade:
            done_nums = {c.episode_num for c in existing_courses if c.completed}
            for old in existing_courses:
                db.delete(old)
            db.flush()
            for item in AUTHORITATIVE_COURSES_SEED:
                ep = CourseEpisode(**item)
                if ep.episode_num in done_nums:
                    ep.completed = True
                db.add(ep)

        if db.query(MomentPost).count() == 0:
            db.add(
                MomentPost(
                    author_id="user_linqing",
                    author_name="林清",
                    content="刚完成了「咖啡店点单」纯手语 AI 直播对话挑战，拿到 94 分和手语沟通之星奖状，动作连贯度提升很明显。",
                    media_type="certificate",
                    media_url="/assets/certificates/sample_sz20261121088.png",
                    moderation_status="approved",
                    likes_count=28,
                )
            )
            db.add(
                MomentPost(
                    author_id="user_zhouyu",
                    author_name="周屿",
                    content="今天把第 10 课医院挂号与就医手语全部跟练了一遍，用学习实验室的全句连贯演示和 360° 旋转终于看清了「医生」和「医院」的手位区别。",
                    media_type="none",
                    moderation_status="approved",
                    likes_count=16,
                )
            )
        db.commit()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
