import io
from PIL import Image
from fastapi.testclient import TestClient

from app.main import app
from app.models.database import init_db


init_db()
client = TestClient(app)


def _make_hand_landmarks(extended_fingers):
    """构造 21 点标准手部关键点用于几何识别与诊断测试。"""
    pts = [[0.0, 0.0, 0.0] for _ in range(21)]
    pts[9] = [0.0, 1.0, 0.0]  # palm scale = 1.0
    mapping = {
        "thumb": (3, 4, -0.3),
        "index": (6, 8, -0.15),
        "middle": (10, 12, 0.0),
        "ring": (14, 16, 0.15),
        "pinky": (18, 20, 0.3),
    }
    for name, (pip, tip, x) in mapping.items():
        pts[pip] = [x, 1.0, 0.0]
        if name in extended_fingers:
            pts[tip] = [x, 1.85, 0.0]
        else:
            pts[tip] = [x, 0.72, 0.0]
    return pts


def _make_test_png_bytes() -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (128, 128), color=(215, 200, 185))
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_authoritative_courses():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    c = client.get("/api/courses")
    assert c.status_code == 200
    body = c.json()
    assert body["total_count"] == 36
    cat_map = {item["name"]: item["count"] for item in body["categories"]}
    assert cat_map["全部"] == 36
    for cat_name in ("基础入门", "出行与就医", "生活与社交", "理论与职场", "实战与手语歌"):
        assert cat_map[cat_name] >= 5
        fc = client.get("/api/courses", params={"category": cat_name})
        assert fc.status_code == 200
        assert len(fc.json()["episodes"]) == cat_map[cat_name]
    # 强验证：每节真人实拍课必须携带精准分类、出处机构、原址 URL、真实视频流地址与内嵌播放地址
    for ep in body["episodes"]:
        assert ep["category"] in cat_map
        assert ep["bvid"].startswith("BV")
        assert ep["cid"]
        assert ep["stream_url"].startswith("/api/courses/")
        assert ep["source_institution"]
        assert ep["source_url"].startswith("https://")
        assert ep["embed_url"].startswith("https://")
        assert ep["copyright_notice"]


def test_gloss_grammar_and_fingerspelling_fallback():
    res = client.post("/api/live/text-to-gloss", json={"text": "今天去杭州西湖，不要冰美式，请问多少钱？"})
    assert res.status_code == 200
    data = res.json()
    assert data["is_question"] is True
    glosses = [g["gloss"] for g in data["gloss_sequence"]]
    # 否定词「不要」应重排至末尾
    assert glosses[-1] == "不要"
    # 地名等专有名词自动降级为《汉语手指字母方案》标准拼音指拼序列
    fs = [g for g in data["gloss_sequence"] if g["is_fingerspell"]]
    assert len(fs) > 0
    assert len(fs[0]["pinyin_letters"]) > 0


def test_live_duplex_websocket_and_echo_shield():
    with client.websocket_connect("/ws/live-duplex") as ws:
        # 1. 上半屏接收听人语音 -> 下发手语动画队列
        ws.send_json({"type": "hearing_transcript", "text": "请问需要看内科医生吗？"})
        msg1 = ws.receive_json()
        assert msg1["type"] == "sign_playback"
        assert len(msg1["data"]["gloss_sequence"]) > 0

        # 2. 下半屏发送手部骨骼（食中指伸直）结合医生上下文 -> 语境消歧为「医生」
        two_finger = _make_hand_landmarks({"index", "middle"})
        ws.send_json({"type": "gesture_frames", "frames": [two_finger, two_finger]})
        msg2 = ws.receive_json()
        assert msg2["type"] == "gesture_candidates"
        assert "医生" in msg2["data"]["gloss_words"]
        assert msg2["data"]["context_applied"] is True

        # 3. 播报确认期间开启防自听回声锁 -> 忽略自身扬声器回传
        ws.send_json({"type": "tts_lock", "locked": True})
        assert ws.receive_json()["locked"] is True
        ws.send_json({"type": "hearing_transcript", "text": "自己刚刚播报的声音"})
        assert ws.receive_json()["type"] == "hearing_ignored_echo_shield"


def test_learn_lab_text_video_and_single_image():
    r1 = client.post("/api/learn/text-breakdown", json={"text": "你好，请问地铁站在哪里？"})
    assert r1.status_code == 200
    assert r1.json()["total_steps"] >= 5

    # 模拟三段不同速度的手势骨骼轨迹
    frames = []
    for k in range(30):
        lm = _make_hand_landmarks({"thumb"} if k < 15 else {"thumb", "index", "middle", "ring", "pinky"})
        lm[0] = [0.05 * k if (k % 15) not in (0, 14) else 0.0, 0.0, 0.0]
        frames.append(lm)
    r2 = client.post("/api/learn/video-analyze", json={"frame_landmarks": frames, "fps": 15.0})
    assert r2.status_code == 200
    assert len(r2.json()["segments"]) >= 1

    r3 = client.post(
        "/api/learn/image-diagnose",
        json={"landmarks": _make_hand_landmarks({"thumb"}), "target_gloss": "谢谢"},
    )
    assert r3.status_code == 200
    assert r3.json()["detected_gloss"] == "谢谢"
    assert "correction_tip" in r3.json()


def test_custom_photo_avatar_upload_and_risk_block():
    ok_res = client.post(
        "/api/avatars/upload",
        data={"user_id": "demo_user", "display_name": "小明的写实形象", "mode": "human_avaturn"},
        files={"photo": ("portrait.png", _make_test_png_bytes(), "image/png")},
    )
    assert ok_res.status_code == 200
    assert ok_res.json()["rig_profile"] == "unity_humanoid_30_fingers_arkit52"

    # 违规风险图必须被阻断
    bad_res = client.post(
        "/api/avatars/upload",
        data={"user_id": "demo_user", "display_name": "bad", "mode": "human_avaturn"},
        files={"photo": ("illegal_nsfw.png", _make_test_png_bytes(), "image/png")},
    )
    assert bad_res.status_code == 400


def test_moments_four_layer_moderation_and_privacy_gate():
    # 1. 含拆分混淆的敏感词必须被严格拦截
    bad = client.post(
        "/api/moments",
        json={"author_id": "u1", "author_name": "测试", "content": "加 微 信 赚 钱，高额 刷*单 返现！"},
    )
    assert bad.status_code == 400

    # 2. 正常短视频进入 reviewing_private（其他用户不可见，本人可见）
    vid = client.post(
        "/api/moments",
        json={
            "author_id": "author_vid",
            "author_name": "周屿",
            "content": "分享一段今天学习国家通用手语的跟练视频",
            "media_type": "video",
            "media_filename": "practice.mp4",
            "video_duration_sec": 22.0,
        },
    )
    assert vid.status_code == 200
    assert vid.json()["moderation_status"] == "reviewing_private"
    post_id = vid.json()["id"]

    other_feed = client.get("/api/moments?viewer_id=other_person").json()["posts"]
    assert all(p["id"] != post_id for p in other_feed)

    self_feed = client.get("/api/moments?viewer_id=author_vid").json()["posts"]
    assert any(p["id"] == post_id for p in self_feed)


def test_activity1_dialogue_scoring_and_certificate():
    start = client.post(
        "/api/activity/dialogue/start",
        json={"user_id": "demo_user", "nickname": "林清", "scenario": "咖啡店点单"},
    )
    assert start.status_code == 200
    sid = start.json()["session_id"]

    r1 = client.post(
        "/api/activity/dialogue/submit-round",
        json={"session_id": sid, "user_gloss_words": ["你好", "咖啡", "少冰"], "user_sentence": "你好我要少冰咖啡"},
    )
    assert r1.status_code == 200 and r1.json()["finished"] is False

    r2 = client.post(
        "/api/activity/dialogue/submit-round",
        json={"session_id": sid, "user_gloss_words": ["少冰", "可以"], "user_sentence": "少冰可以"},
    )
    assert r2.status_code == 200 and r2.json()["finished"] is False

    r3 = client.post(
        "/api/activity/dialogue/submit-round",
        json={"session_id": sid, "user_gloss_words": ["谢谢", "没问题"], "user_sentence": "谢谢没问题"},
    )
    assert r3.status_code == 200
    final = r3.json()
    assert final["finished"] is True
    assert final["result"]["total_score"] >= 80
    assert final["result"]["certificate_serial"].startswith("SZ")


def test_activity2_battle_pve_friend_and_balance_guardrails():
    # 1. PVE 实战 + 自由手势平衡护栏校验（即使输入夸张词也不能秒杀 100 血）
    c = client.post(
        "/api/activity/battle/create",
        json={"user_id": "demo_user", "name": "林清", "mode": "pve", "difficulty": "进阶切磋"},
    )
    assert c.status_code == 200
    room_id = c.json()["room"]["room_id"]

    t1 = client.post(
        "/api/activity/battle/turn",
        json={"room_id": room_id, "actor_user_id": "demo_user", "free_gesture_meaning": "毁天灭地无限秒杀雷电劈击"},
    )
    assert t1.status_code == 200
    events = t1.json()["turn_events"]
    assert 0 < events[0]["damage_dealt"] <= 28  # 严守单回合最高基础伤害护栏
    assert t1.json()["room"]["player2"]["hp"] >= 72

    # 2. 6 位房间码好友约战闭环
    f_create = client.post(
        "/api/activity/battle/create",
        json={"user_id": "host_u", "name": "房主", "mode": "friend"},
    )
    assert f_create.status_code == 200
    code = f_create.json()["room"]["room_code"]
    assert len(code) == 6

    f_join = client.post(
        "/api/activity/battle/join",
        json={"room_code": code, "user_id": "guest_u", "name": "好友"},
    )
    assert f_join.status_code == 200
    assert f_join.json()["room"]["player2"]["name"] == "好友"


def test_procedural_vfx_compiler_and_sign_semantics():
    cases = [
        ("太阳", "projectile", "spark"),
        ("雪", "rising_pillars", "snowflake"),
        ("雷电", "sky_strike", "bolt"),
        ("下雨", "bloom_wave", "droplet"),
        ("保护", "dome_aura", "ring"),
        ("风", "vortex_storm", "ring"),
        ("爱", "orbit_swarms", "heart"),
        ("春天花开", "orbit_swarms", "petal"),
        ("星星", "orbit_swarms", "star"),
        ("手机", "ground_shatter", "ring"),
    ]
    for word, exp_arch, exp_shape in cases:
        r = client.post("/api/activity/battle/vfx-preview", json={"sign_word": word})
        assert r.status_code == 200
        rec = r.json()["vfx_recipe"]
        assert rec["archetype"] == exp_arch, f"{word}: got {rec}"
        assert rec["particle_shape"] == exp_shape, f"{word}: got {rec}"
        assert rec["primary_color"].startswith("#")

    # 任意未收录创意手语词也必须实时编译出完整 3D 特效配方
    novel = client.post("/api/activity/battle/vfx-preview", json={"sign_word": "彩虹巨鲸"})
    assert novel.status_code == 200
    assert novel.json()["vfx_recipe"]["archetype"] in {
        "projectile", "sky_strike", "dome_aura", "vortex_storm",
        "bloom_wave", "rising_pillars", "orbit_swarms", "ground_shatter",
    }

    # 实战回合必须附带 vfx_recipe
    c = client.post("/api/activity/battle/create", json={"user_id": "vfx_u", "name": "林清", "mode": "pve"})
    rid = c.json()["room"]["room_id"]
    lm_love = _make_hand_landmarks({"thumb", "index", "pinky"})
    g_turn = client.post(
        "/api/activity/battle/turn-gesture",
        json={"room_id": rid, "actor_user_id": "vfx_u", "landmarks": lm_love},
    )
    assert g_turn.status_code == 200
    ev0 = g_turn.json()["turn_events"][0]
    assert ev0["sign_word"] == "爱"
    assert ev0["vfx_recipe"]["particle_shape"] == "heart"


def test_battle_ai_coach_five_finger_check():
    # 1. 目标「冰」（双指 V 字：食指+中指伸直）-> 精确匹配
    lm_ice = _make_hand_landmarks({"index", "middle"})
    ok = client.post("/api/activity/battle/coach-check", json={"target_move_id": "ice", "landmarks": lm_ice})
    assert ok.status_code == 200
    body_ok = ok.json()
    assert body_ok["matched"] is True
    assert body_ok["match_percent"] == 100
    assert len(body_ok["fingers"]) == 5

    # 2. 目标「冰」但玩家握拳 -> 指出需要伸直食指与中指
    lm_fist = _make_hand_landmarks(set())
    miss = client.post("/api/activity/battle/coach-check", json={"target_move_id": "ice", "landmarks": lm_fist})
    assert miss.status_code == 200
    body_miss = miss.json()
    assert body_miss["matched"] is False
    assert body_miss["match_percent"] < 100
    assert "食指" in body_miss["next_tip"] and "中指" in body_miss["next_tip"]


def test_zero_copyright_ai_anchor_status():
    from app.services.digital_human_synthesizer import DH_ROOT

    assert DH_ROOT.name == "ai_anchor_clips"
    st = client.get("/api/digital-human/status")
    assert st.status_code == 200
    data = st.json()
    assert data["zero_copyright"] is True
    assert data["anchor_id"] == "female_01_linqing"


def test_real_328_word_two_hand_dynamic_camera_slr():
    """验证真实训练的 328 词双手 Conformer 模型对模拟前置摄像头加噪轨迹的动态识别准确率。"""
    import json
    from pathlib import Path
    import numpy as np

    st = client.get("/api/live/slr-status")
    assert st.status_code == 200
    status = st.json()
    assert status["model_loaded"] is True
    assert status["vocab_size"] >= 300
    assert status["val_top1"] >= 0.95
    assert status["supports_two_hands"] is True

    root = Path(__file__).resolve().parents[1]
    pose_idx = json.loads((root / "data" / "ai_anchor_poses_v2" / "pose_index.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(7)
    test_words = ["谢谢", "再见", "下雨", "爱", "朋友", "咖啡", "帮助", "我们", "手机", "多少"]
    hits = 0
    for w in test_words:
        meta = pose_idx["words"][w]
        npz = np.load(root / "data" / "ai_anchor_poses_v2" / meta["track"])
        kpts = npz["kpts"].astype(np.float32)
        scores = npz["scores"].astype(np.float32)
        src_w = float(npz["width"]) if "width" in npz else 640.0
        src_h = float(npz["height"]) if "height" in npz else 640.0
        two_hand_frames = []
        # 模拟 4:3 前置摄像头归一化坐标 + 轻微手抖噪声
        for t in range(0, kpts.shape[0], 2):
            r_sc = float(np.mean(scores[t, 113:134]))
            l_sc = float(np.mean(scores[t, 92:113]))
            r_pts = None
            l_pts = None
            if r_sc >= 0.22:
                arr = kpts[t, 113:134, :2] / np.array([[src_w, src_h]], dtype=np.float32)
                arr = arr + rng.normal(0.0, 0.003, size=arr.shape)
                r_pts = [[round(float(x), 4), round(float(y), 4), 0.0] for x, y in arr]
            if l_sc >= 0.22:
                arr = kpts[t, 92:113, :2] / np.array([[src_w, src_h]], dtype=np.float32)
                arr = arr + rng.normal(0.0, 0.003, size=arr.shape)
                l_pts = [[round(float(x), 4), round(float(y), 4), 0.0] for x, y in arr]
            two_hand_frames.append({"right": r_pts, "left": l_pts, "aspect": 1.0})

        resp = client.post(
            "/api/live/recognize-gesture",
            json={"two_hand_frames": two_hand_frames, "aspect_ratio": 1.0, "mode": "dynamic"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["recognition_mode"] == "dynamic_328"
        top3 = [p["word"] for p in body.get("top_predictions", [])[:3]]
        aliases = set()
        for p in body.get("top_predictions", [])[:3]:
            aliases.update(p.get("aliases", [p["word"]]))
        if w in top3 or w in aliases:
            hits += 1
    assert hits >= 9, f"Expected >=9/10 dynamic 328-word hits, got {hits}/10"


def test_real_upload_image_and_video_cv_extraction():
    """验证学习实验室上传真实图片/视频走 RTMPose + 328 词 Conformer 真视觉管线（非占位假数据）。"""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    ref_img = root / "data" / "ai_anchor_clips" / "ref_female_01_navy_576.png"
    assert ref_img.exists()
    r_img = client.post(
        "/api/learn/upload-image-diagnose",
        data={"target_gloss": "谢谢"},
        files={"image": ("ref.png", ref_img.read_bytes(), "image/png")},
    )
    assert r_img.status_code == 200
    d_img = r_img.json()
    assert d_img["source_mode"] == "real_rtmpose_hand5"
    assert d_img["extracted_hands"] >= 1
    assert "correction_tip" in d_img
    assert 0 <= d_img["score"] <= 100
    assert d_img["grade"] in {"优秀", "良好", "需调整"}
    assert len(d_img["finger_details"]) == 5
    # 严禁向用户泄露原始英文手指名
    assert d_img["deviation_finger"] not in {"thumb", "index", "middle", "ring", "pinky"}
    assert d_img["annotated_image_b64"].startswith("data:image/jpeg;base64,")
    assert len(d_img["annotated_image_b64"]) > 2000

    # 对真实生成的 V4.3 成片跑端到端视频上传识别
    v4_dir = root / "data" / "ai_anchor_clips" / "clips_v4_navy_hd"
    mp4s = sorted(v4_dir.glob("*.mp4"))
    if mp4s:
        r_vid = client.post(
            "/api/learn/upload-video-analyze",
            files={"video": (mp4s[0].name, mp4s[0].read_bytes(), "video/mp4")},
        )
        assert r_vid.status_code == 200
        d_vid = r_vid.json()
        assert d_vid["source_mode"] == "real_rtmpose_conformer_328"
        assert len(d_vid["segments"]) >= 1
        assert d_vid["hand_coverage_pct"] > 0
        assert d_vid["smoothness_score"] >= 45
        assert "overall_feedback" in d_vid and "328" not in d_vid["overall_feedback"]
        assert d_vid["segments"][0]["keyframe_b64"].startswith("data:image/jpeg;base64,")
        assert len(d_vid["segments"][0]["keyframe_b64"]) > 1500
