"""「声之形」Python FastAPI 实时多模态主服务。"""

from contextlib import asynccontextmanager
from typing import Dict, List, Optional
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.models.database import (
    COURSE_CATEGORIES_ORDER,
    BlockedUser,
    CourseEpisode,
    CustomAvatar,
    DialogueRecord,
    MomentComment,
    MomentPost,
    UserProfile,
    get_db,
    init_db,
)
from app.services.asr_service import local_asr_service
from app.services.avatar_3d_service import avatar_3d_service
from app.services.battle_match_service import battle_match_service
from app.services.course_video_proxy import course_video_proxy
from app.services.dialogue_judge import dialogue_judge_service
from app.services.digital_human_synthesizer import (
    DH_CACHE_DIR,
    DH_FAST_DIR,
    DH_IDLE_PATH,
    digital_human_synthesizer,
)
from app.services.learn_analyzer import learn_analyzer
from app.services.moderation_gateway import moderation_gateway
from app.services.slr_context_engine import slr_context_engine
from app.services.speech_and_gloss import gloss_translator, speech_gateway
from app.services.vision_hand_extractor import render_hand_skeleton_overlay, vision_hand_extractor


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="声之形 · 全双工听障辅助与 3D 手语互动后端",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================================================================
# Pydantic 请求契约
# ==============================================================================
class GlossRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500)


class SLRRecognizeRequest(BaseModel):
    frames: List[List[List[float]]] = Field(default_factory=list)
    two_hand_frames: List[Dict] = Field(default_factory=list)
    aspect_ratio: float = 4.0 / 3.0
    mode: str = "auto"  # auto | dynamic | static
    hearing_context: str = ""
    explicit_gloss_hint: Optional[List[str]] = None
    previous_glosses: List[str] = Field(default_factory=list)


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=300)
    voice: str = "zh-CN-XiaoxiaoNeural"


class VideoAnalyzeRequest(BaseModel):
    frame_landmarks: List[List[List[float]]]
    fps: float = 15.0


class ImageDiagnoseRequest(BaseModel):
    landmarks: List[List[float]]
    target_gloss: Optional[str] = None


class MomentCreateRequest(BaseModel):
    author_id: str = "demo_user"
    author_name: str = "林清"
    content: str
    media_type: str = "none"  # none | image | video | certificate
    media_url: Optional[str] = None
    media_filename: str = ""
    video_duration_sec: float = 0.0


class CommentCreateRequest(BaseModel):
    author_id: str = "demo_user"
    author_name: str = "林清"
    content: str


class BlockUserRequest(BaseModel):
    user_id: str = "demo_user"
    blocked_user_id: str


class DialogueStartRequest(BaseModel):
    user_id: str = "demo_user"
    nickname: str = "林清"
    scenario: Optional[str] = None


class DialogueRoundRequest(BaseModel):
    session_id: str
    user_gloss_words: List[str] = Field(default_factory=list)
    user_sentence: str = ""
    handshape_conf: float = 0.92
    response_seconds: float = 3.2


class BattleCreateRequest(BaseModel):
    user_id: str = "demo_user"
    name: str = "林清"
    avatar_glb_url: str = "./models/linqing.vrm"
    mode: str = "pve"  # pve | pvp | friend
    difficulty: str = "进阶切磋"


class BattleJoinRequest(BaseModel):
    room_code: str
    user_id: str
    name: str
    avatar_glb_url: str = "./models/suqing.vrm"


class BattleTurnRequest(BaseModel):
    room_id: str
    actor_user_id: str
    preset_move_id: Optional[str] = None
    free_gesture_meaning: Optional[str] = None


# ==============================================================================
# 1. 健康检查
# ==============================================================================
@app.get("/api/health")
def health() -> Dict:
    return {
        "status": "ok",
        "service": "shengzhixing-backend",
        "slr_model_loaded": slr_context_engine.model_loaded,
    }


# ==============================================================================
# 2. 同屏全双工生活沟通 API + WebSocket
# ==============================================================================
@app.post("/api/live/text-to-gloss")
def text_to_gloss(req: GlossRequest) -> Dict:
    return gloss_translator.translate(req.text)


@app.get("/api/live/slr-status")
def live_slr_status() -> Dict:
    return slr_context_engine.get_status()


@app.post("/api/live/recognize-gesture")
async def recognize_gesture(req: SLRRecognizeRequest) -> Dict:
    return await slr_context_engine.recognize_sequence(
        frames=req.frames,
        two_hand_frames=req.two_hand_frames,
        aspect_ratio=req.aspect_ratio,
        mode=req.mode,
        hearing_context=req.hearing_context,
        explicit_gloss_hint=req.explicit_gloss_hint,
        previous_glosses=req.previous_glosses,
    )


class DigitalHumanSynthRequest(BaseModel):
    text: str = ""
    gloss_sequence: Optional[List[Dict]] = None
    fluent: bool = True


@app.get("/api/digital-human/status")
def digital_human_status() -> Dict:
    return digital_human_synthesizer.get_library_stats()


@app.post("/api/digital-human/synthesize")
def synthesize_digital_human(req: DigitalHumanSynthRequest) -> Dict:
    return digital_human_synthesizer.synthesize(
        text=req.text,
        gloss_sequence=req.gloss_sequence,
        fluent=req.fluent,
    )


@app.post("/api/digital-human/queue")
def get_digital_human_fast_queue(req: DigitalHumanSynthRequest) -> Dict:
    """沟通页零编码延迟 (<2ms) 极速微片段流式播放队列。"""
    return digital_human_synthesizer.build_fast_queue(
        text=req.text,
        gloss_sequence=req.gloss_sequence,
    )


@app.get("/api/digital-human/fast/{filename}")
def get_digital_human_fast_clip(filename: str):
    if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".mp4"):
        raise HTTPException(status_code=400, detail="非法视频文件名")
    path = DH_FAST_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="极速手语片段不存在")
    return FileResponse(
        str(path),
        media_type="video/mp4",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.post("/api/live/asr")
async def recognize_speech_audio(audio: UploadFile = File(...)) -> Dict:
    """纯本地 CPU 中文普通话语音识别（兼容小米/夸克/Edge/Chrome，零谷歌外网依赖，零 GPU 显存占用）。"""
    audio_bytes = await audio.read()
    return local_asr_service.transcribe_audio_bytes(audio_bytes)


@app.get("/api/digital-human/idle.mp4")
def get_digital_human_idle():
    idle_path = digital_human_synthesizer.get_active_idle_path()
    if not idle_path.exists():
        raise HTTPException(status_code=404, detail="原创 AI 手语主播待机影像尚未构建")
    return FileResponse(str(idle_path), media_type="video/mp4")


@app.get("/api/digital-human/poster.png")
def get_digital_human_poster():
    poster_path = digital_human_synthesizer.get_active_poster_path()
    if not poster_path.exists():
        raise HTTPException(status_code=404, detail="原创 AI 手语主播静态底图不存在")
    return FileResponse(str(poster_path), media_type="image/png")


@app.get("/api/digital-human/video/{filename}")
def get_digital_human_video(filename: str):
    if "/" in filename or "\\" in filename or ".." in filename or not filename.endswith(".mp4"):
        raise HTTPException(status_code=400, detail="非法视频文件名")
    path = DH_CACHE_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="合成手语视频不存在")
    return FileResponse(str(path), media_type="video/mp4")


@app.post("/api/live/tts")
async def synthesize_speech(req: TTSRequest):
    audio_path = await speech_gateway.synthesize_tts(req.text, req.voice)
    if audio_path and audio_path.exists():
        return FileResponse(str(audio_path), media_type="audio/mpeg", filename=audio_path.name)
    return {"fallback": "device_native_tts", "text": req.text}


@app.websocket("/ws/live-duplex")
async def ws_live_duplex(ws: WebSocket) -> None:
    """同屏全双工实时流：
    - 上行 `hearing_transcript`: 听人语音转文字 ➔ 立即返回国家通用手语 Gloss 动画序列；
    - 上行 `gesture_frames`: 聋人视频骨骼帧 ➔ 结合听人上下文实时返回识别词汇与候选中文句；
    - 上行 `tts_lock`: 播报确认期间标记防自听回声保护。
    """
    await ws.accept()
    last_hearing_text = ""
    echo_shield_active = False
    try:
        while True:
            msg = await ws.receive_json()
            mtype = msg.get("type")
            if mtype == "tts_lock":
                echo_shield_active = bool(msg.get("locked", False))
                await ws.send_json({"type": "echo_shield_ack", "locked": echo_shield_active})
            elif mtype == "hearing_transcript":
                if echo_shield_active:
                    await ws.send_json({"type": "hearing_ignored_echo_shield"})
                    continue
                last_hearing_text = str(msg.get("text", ""))
                gloss_data = gloss_translator.translate(last_hearing_text)
                await ws.send_json({"type": "sign_playback", "data": gloss_data})
            elif mtype == "gesture_frames":
                res = await slr_context_engine.recognize_sequence(
                    frames=msg.get("frames", []),
                    two_hand_frames=msg.get("two_hand_frames", []),
                    aspect_ratio=float(msg.get("aspect_ratio", 4.0 / 3.0) or 4.0 / 3.0),
                    mode=str(msg.get("mode", "auto")),
                    hearing_context=last_hearing_text,
                    explicit_gloss_hint=msg.get("explicit_gloss_hint"),
                )
                await ws.send_json({"type": "gesture_candidates", "data": res})
    except WebSocketDisconnect:
        return


# ==============================================================================
# 3. 全应用照片自定义 3D 人物形象 API
# ==============================================================================
@app.get("/api/avatars/{user_id}")
def list_avatars(user_id: str, db: Session = Depends(get_db)) -> Dict:
    user = db.query(UserProfile).filter(UserProfile.id == user_id).first()
    avatars = db.query(CustomAvatar).filter(CustomAvatar.user_id == user_id).all()
    return {
        "active_avatar_id": user.active_avatar_id if user else None,
        "avatars": [
            {
                "id": a.id,
                "name": a.name,
                "avatar_type": a.avatar_type,
                "glb_url": a.glb_url,
                "rig_profile": a.rig_profile,
                "source_photo_path": a.source_photo_path,
            }
            for a in avatars
        ],
    }


@app.post("/api/avatars/upload")
async def upload_custom_avatar(
    user_id: str = Form("demo_user"),
    display_name: str = Form("我的专属 3D 形象"),
    mode: str = Form("human_avaturn"),
    photo: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> Dict:
    data = await photo.read()
    res = await avatar_3d_service.create_avatar_from_photo(
        user_id=user_id,
        photo_bytes=data,
        filename=photo.filename or "photo.jpg",
        display_name=display_name,
        mode=mode,
    )
    if not res["ok"]:
        raise HTTPException(status_code=400, detail=res["error"])

    if not db.query(UserProfile).filter(UserProfile.id == user_id).first():
        db.add(UserProfile(id=user_id, nickname=display_name))

    record = CustomAvatar(
        id=res["avatar_id"],
        user_id=user_id,
        name=res["name"],
        avatar_type=res["avatar_type"],
        source_photo_path=res["source_photo_path"],
        glb_url=res["glb_url"],
        rig_profile=res["rig_profile"],
        moderation_status=res["moderation_status"],
    )
    db.add(record)
    user = db.query(UserProfile).filter(UserProfile.id == user_id).first()
    if user:
        user.active_avatar_id = record.id
    db.commit()
    return res


# ==============================================================================
# 4. 学习实验室（文字逐势拆解 / 视频时间轴切分 / 单图 21 点诊断）
# ==============================================================================
@app.post("/api/learn/text-breakdown")
def learn_text_breakdown(req: GlossRequest) -> Dict:
    return learn_analyzer.breakdown_text(req.text)


@app.post("/api/learn/video-analyze")
def learn_video_analyze(req: VideoAnalyzeRequest) -> Dict:
    return learn_analyzer.analyze_video_trajectory(req.frame_landmarks, req.fps)


@app.post("/api/learn/image-diagnose")
def learn_image_diagnose(req: ImageDiagnoseRequest) -> Dict:
    return learn_analyzer.diagnose_single_image(req.landmarks, req.target_gloss)


@app.post("/api/learn/upload-image-diagnose")
async def learn_upload_image_diagnose(
    image: UploadFile = File(...),
    target_gloss: Optional[str] = Form(None),
) -> Dict:
    """真实图片上传 21 点双手骨骼提取 + 逐指姿态纠错诊断 + 骨骼标注图可视化回传。"""
    img_bytes = await image.read()
    extracted = vision_hand_extractor.extract_hands_from_image_bytes(img_bytes, keep_bgr=True)
    if not extracted.get("ok"):
        raise HTTPException(status_code=400, detail=extracted.get("error", "图片识别失败"))
    primary = extracted.get("primary")
    if not primary:
        raise HTTPException(status_code=422, detail="未在照片中检测到清晰手部，请确保五指完整清晰且光线充足。")
    diag = learn_analyzer.diagnose_single_image(primary, target_gloss)
    bgr = extracted.get("bgr")
    if bgr is not None:
        diag["annotated_image_b64"] = render_hand_skeleton_overlay(
            bgr,
            right_lm=extracted.get("right"),
            left_lm=extracted.get("left"),
            highlight_finger=diag.get("deviation_finger_key"),
            warn_fingers=diag.get("warn_finger_keys"),
            max_side=560,
            jpeg_quality=80,
        )
    else:
        diag["annotated_image_b64"] = ""
    diag["extracted_hands"] = (1 if extracted.get("right") else 0) + (1 if extracted.get("left") else 0)
    diag["hand_confidence"] = round(float(extracted.get("hand_conf", 0.0)), 3)
    diag["source_mode"] = "real_rtmpose_hand5"
    return diag


@app.post("/api/learn/upload-video-analyze")
async def learn_upload_video_analyze(video: UploadFile = File(...)) -> Dict:
    """真实手语视频上传双手骨骼提取 + 逐势切分识别 + 每段峰值关键帧骨骼标注图回传。"""
    vid_bytes = await video.read()
    extracted = vision_hand_extractor.extract_hands_from_video_bytes(
        vid_bytes,
        filename=video.filename or "upload.mp4",
        keep_frames_bgr=True,
    )
    if not extracted.get("ok"):
        raise HTTPException(status_code=400, detail=extracted.get("error", "视频解析失败"))
    if extracted.get("detected_hand_frames", 0) < 3:
        raise HTTPException(status_code=422, detail="未在视频中检测到足够清晰的手部动作，请将镜头对准上半身与双手后重传。")
    two_hand_frames = extracted.get("two_hand_frames", [])
    frames_bgr = extracted.get("frames_bgr", [])
    res = learn_analyzer.analyze_video_trajectory(
        frame_landmarks=extracted.get("primary_frames", []),
        fps=float(extracted.get("fps", 5.5)),
        two_hand_frames=two_hand_frames,
        aspect_ratio=float(extracted.get("aspect", 4.0 / 3.0)),
        hand_scores=extracted.get("hand_scores", []),
        duration_sec=float(extracted.get("duration_sec", 0.0)),
    )
    # 为每个切分出的手势片段注入峰值清晰帧的 21/42 点骨骼标注缩略图
    for seg in res.get("segments", []):
        pf = int(seg.get("peak_frame", 0))
        if 0 <= pf < len(frames_bgr) and 0 <= pf < len(two_hand_frames):
            tf = two_hand_frames[pf]
            seg["keyframe_b64"] = render_hand_skeleton_overlay(
                frames_bgr[pf],
                right_lm=tf.get("right"),
                left_lm=tf.get("left"),
                max_side=360,
                jpeg_quality=76,
            )
        else:
            seg["keyframe_b64"] = ""
    res["hand_coverage_pct"] = int(extracted.get("hand_coverage_pct", res.get("hand_coverage_pct", 0)))
    res["source_mode"] = "real_rtmpose_conformer_328"
    return res


# ==============================================================================
# 5. 权威同系列教学课程（强制出处与原址跳转）
# ==============================================================================
@app.get("/api/courses")
def list_courses(category: Optional[str] = None, db: Session = Depends(get_db)) -> Dict:
    all_rows = db.query(CourseEpisode).order_by(CourseEpisode.id.asc()).all()
    done_count = sum(1 for r in all_rows if r.completed)
    counts: Dict[str, int] = {cat: 0 for cat in COURSE_CATEGORIES_ORDER}
    for r in all_rows:
        counts[r.category] = counts.get(r.category, 0) + 1

    rows = [r for r in all_rows if not category or category == "全部" or r.category == category]
    return {
        "series_name": "《国家通用手语》真人实拍体系视频课",
        "completed_count": done_count,
        "total_count": len(all_rows),
        "categories": [{"name": "全部", "count": len(all_rows)}]
        + [{"name": cat, "count": counts.get(cat, 0)} for cat in COURSE_CATEGORIES_ORDER],
        "episodes": [
            {
                "id": r.id,
                "series_name": r.series_name,
                "category": r.category,
                "episode_num": r.episode_num,
                "title": r.title,
                "duration": r.duration,
                "instructor": r.instructor,
                "bvid": r.bvid,
                "cid": r.cid,
                "page_num": r.page_num,
                "source_institution": r.source_institution,
                "source_url": r.source_url,
                "embed_url": r.embed_url,
                "stream_url": f"/api/courses/{r.id}/video-stream",
                "poster_url": f"/api/courses/{r.id}/poster",
                "copyright_notice": r.copyright_notice,
                "focus_gloss": r.focus_gloss,
                "completed": r.completed,
            }
            for r in rows
        ],
    }


@app.get("/api/courses/{course_id}/video-stream")
async def stream_course_video(course_id: int, request: Request, db: Session = Depends(get_db)):
    row = db.query(CourseEpisode).filter(CourseEpisode.id == course_id).first()
    if not row or not row.bvid:
        raise HTTPException(status_code=404, detail="教学视频不存在")
    return await course_video_proxy.stream_video(request, row.bvid, row.cid)


@app.get("/api/courses/{course_id}/poster")
async def get_course_poster(course_id: int, db: Session = Depends(get_db)):
    row = db.query(CourseEpisode).filter(CourseEpisode.id == course_id).first()
    if not row or not row.bvid:
        raise HTTPException(status_code=404, detail="课程封面不存在")
    return await course_video_proxy.fetch_poster(row.bvid)


@app.post("/api/courses/{course_id}/toggle-complete")
def toggle_course_complete(course_id: int, db: Session = Depends(get_db)) -> Dict:
    row = db.query(CourseEpisode).filter(CourseEpisode.id == course_id).first()
    if not row:
        raise HTTPException(status_code=404, detail="课程不存在")
    row.completed = not row.completed
    db.commit()
    return {"id": row.id, "completed": row.completed}


# ==============================================================================
# 6. 安全朋友圈社区（四重违规拦截 + 审核状态 + 举报拉黑）
# ==============================================================================
@app.get("/api/moments")
def list_moments(viewer_id: str = "demo_user", db: Session = Depends(get_db)) -> Dict:
    blocked_ids = {
        b.blocked_user_id
        for b in db.query(BlockedUser).filter(BlockedUser.user_id == viewer_id).all()
    }
    rows = db.query(MomentPost).order_by(MomentPost.id.desc()).all()
    visible = []
    for p in rows:
        if p.author_id in blocked_ids:
            continue
        # 严格门禁：未审核通过的帖子绝不对其他用户公开展示
        if p.moderation_status != "approved" and p.author_id != viewer_id:
            continue
        if p.moderation_status == "rejected":
            continue
        visible.append(
            {
                "id": p.id,
                "author_id": p.author_id,
                "author_name": p.author_name,
                "content": p.content,
                "media_type": p.media_type,
                "media_url": p.media_url,
                "moderation_status": p.moderation_status,
                "likes_count": p.likes_count,
                "created_at": p.created_at.isoformat() if p.created_at else "",
                "comments": [
                    {
                        "id": c.id,
                        "author_name": c.author_name,
                        "content": c.content,
                    }
                    for c in p.comments
                ],
            }
        )
    return {"posts": visible}


@app.post("/api/moments")
def create_moment(req: MomentCreateRequest, db: Session = Depends(get_db)) -> Dict:
    if req.media_type == "video":
        mod, allowed = moderation_gateway.check_video_submission(
            text=req.content,
            filename=req.media_filename,
            duration_sec=req.video_duration_sec,
        )
        if not allowed:
            raise HTTPException(status_code=400, detail={"reason": mod.reason, "matched_terms": mod.matched_terms})
    else:
        mod = moderation_gateway.check_text(req.content)
        if not mod.passed:
            raise HTTPException(status_code=400, detail={"reason": mod.reason, "matched_terms": mod.matched_terms})

    post = MomentPost(
        author_id=req.author_id,
        author_name=req.author_name,
        content=req.content.strip(),
        media_type=req.media_type,
        media_url=req.media_url,
        moderation_status=mod.status,
        moderation_reason=mod.reason,
    )
    db.add(post)
    db.commit()
    db.refresh(post)
    return {
        "id": post.id,
        "moderation_status": post.moderation_status,
        "message": mod.reason,
    }


@app.post("/api/moments/{post_id}/like")
def like_moment(post_id: int, db: Session = Depends(get_db)) -> Dict:
    post = db.query(MomentPost).filter(MomentPost.id == post_id).first()
    if not post:
        raise HTTPException(status_code=404, detail="动态不存在")
    post.likes_count += 1
    db.commit()
    return {"id": post.id, "likes_count": post.likes_count}


@app.post("/api/moments/{post_id}/comments")
def comment_moment(post_id: int, req: CommentCreateRequest, db: Session = Depends(get_db)) -> Dict:
    mod = moderation_gateway.check_text(req.content)
    if not mod.passed:
        raise HTTPException(status_code=400, detail={"reason": mod.reason, "matched_terms": mod.matched_terms})
    post = db.query(MomentPost).filter(MomentPost.id == post_id).first()
    if not post:
        raise HTTPException(status_code=404, detail="动态不存在")
    c = MomentComment(post_id=post_id, author_id=req.author_id, author_name=req.author_name, content=req.content.strip())
    db.add(c)
    db.commit()
    return {"id": c.id, "status": "approved"}


@app.post("/api/moments/{post_id}/report")
def report_moment(post_id: int, db: Session = Depends(get_db)) -> Dict:
    post = db.query(MomentPost).filter(MomentPost.id == post_id).first()
    if not post:
        raise HTTPException(status_code=404, detail="动态不存在")
    post.report_count += 1
    if post.report_count >= 3:
        post.moderation_status = "reviewing_private"
    db.commit()
    return {"id": post.id, "message": "举报已受理，进入内容安全复核队列"}


@app.post("/api/moments/block")
def block_user(req: BlockUserRequest, db: Session = Depends(get_db)) -> Dict:
    exists = (
        db.query(BlockedUser)
        .filter(BlockedUser.user_id == req.user_id, BlockedUser.blocked_user_id == req.blocked_user_id)
        .first()
    )
    if not exists:
        db.add(BlockedUser(user_id=req.user_id, blocked_user_id=req.blocked_user_id))
        db.commit()
    return {"blocked_user_id": req.blocked_user_id, "status": "blocked"}


# ==============================================================================
# 7. 活动一：AI 直播纯手语对话 + 4 维评分 + 电子奖状发布
# ==============================================================================
@app.post("/api/activity/dialogue/start")
def start_dialogue(req: DialogueStartRequest) -> Dict:
    return dialogue_judge_service.start_session(req.user_id, req.nickname, req.scenario)


@app.post("/api/activity/dialogue/submit-round")
async def submit_dialogue_round(req: DialogueRoundRequest, db: Session = Depends(get_db)) -> Dict:
    res = await dialogue_judge_service.submit_round(
        session_id=req.session_id,
        user_gloss_words=req.user_gloss_words,
        user_sentence=req.user_sentence,
        handshape_conf=req.handshape_conf,
        response_seconds=req.response_seconds,
    )
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=res.get("error", "提交失败"))

    if res.get("finished"):
        r = res["result"]
        db.add(
            DialogueRecord(
                id=r["session_id"],
                user_id=r["user_id"],
                nickname=r["nickname"],
                scenario=r["scenario"],
                total_score=r["total_score"],
                handshape_score=r["radar"]["handshape"],
                fluency_score=r["radar"]["fluency"],
                semantics_score=r["radar"]["semantics"],
                coherence_score=r["radar"]["coherence"],
                award_title=r["award_title"],
                certificate_serial=r["certificate_serial"],
                summary_feedback=r["summary_feedback"],
            )
        )
        db.commit()
    return res


# ==============================================================================
# 8. 活动二：100 血 3D 手势回合战斗（PVE / PVP 匹配 / 6 位好友房 / WebSocket）
# ==============================================================================
@app.get("/api/activity/battle/preset-moves")
def get_battle_preset_moves() -> Dict:
    return {"moves": battle_match_service.list_preset_moves()}


@app.post("/api/activity/battle/create")
def create_battle(req: BattleCreateRequest) -> Dict:
    if req.mode == "pvp":
        return battle_match_service.enqueue_pvp(req.user_id, req.name, req.avatar_glb_url)
    if req.mode == "friend":
        room = battle_match_service.create_friend_room(req.user_id, req.name, req.avatar_glb_url)
        return {"matched": False, "room": battle_match_service.serialize_room(room)}
    room = battle_match_service.create_pve_room(req.user_id, req.name, req.avatar_glb_url, req.difficulty)
    return {"matched": True, "room": battle_match_service.serialize_room(room)}


@app.post("/api/activity/battle/join")
def join_battle(req: BattleJoinRequest) -> Dict:
    room, msg = battle_match_service.join_friend_room(req.room_code, req.user_id, req.name, req.avatar_glb_url)
    if not room:
        raise HTTPException(status_code=404, detail=msg)
    return {"matched": True, "message": msg, "room": battle_match_service.serialize_room(room)}


class BattleGestureTurnRequest(BaseModel):
    room_id: str
    actor_user_id: str
    landmarks: List[List[float]] = Field(default_factory=list)


class BattleCoachCheckRequest(BaseModel):
    target_move_id: str = "fire"
    landmarks: List[List[float]] = Field(default_factory=list)


class BattleVfxPreviewRequest(BaseModel):
    sign_word: str = Field(..., min_length=1, max_length=24)


@app.post("/api/activity/battle/coach-check")
def battle_coach_check(req: BattleCoachCheckRequest) -> Dict:
    """AI 手语教练分步五指核验接口：实时对比 21 点手部关键点与目标手势，给出逐指指导。"""
    return slr_context_engine.geom.evaluate_coach_pose(req.landmarks, req.target_move_id)


@app.post("/api/activity/battle/vfx-preview")
def battle_vfx_preview(req: BattleVfxPreviewRequest) -> Dict:
    """实时程序化手语 3D 特效编译预览（覆盖 150+ 中文手语语义与任意创意词）。"""
    from app.services.battle_match_service import compile_sign_to_vfx_recipe

    return {"vfx_recipe": compile_sign_to_vfx_recipe(req.sign_word)}


@app.post("/api/activity/battle/turn")
async def battle_turn(req: BattleTurnRequest) -> Dict:
    res = await battle_match_service.execute_turn(
        room_id=req.room_id,
        actor_user_id=req.actor_user_id,
        preset_move_id=req.preset_move_id,
        free_gesture_meaning=req.free_gesture_meaning,
    )
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=res.get("error", "回合结算失败"))
    return res


@app.post("/api/activity/battle/turn-gesture")
async def battle_turn_from_gesture(req: BattleGestureTurnRequest) -> Dict:
    """活动二纯摄像头手势战斗结算：直接解析 21 点真实手部关节点，严禁文字输入出招。"""
    parsed = slr_context_engine.geom.classify_battle_gesture(req.landmarks)
    res = await battle_match_service.execute_turn(
        room_id=req.room_id,
        actor_user_id=req.actor_user_id,
        preset_move_id=parsed.get("preset_move_id"),
        free_gesture_meaning=parsed.get("free_gesture_meaning"),
    )
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=res.get("error", "手势回合结算失败"))
    res["recognized_gesture"] = parsed
    return res


# 实时 WebSocket 对战房广播管理
_battle_sockets: Dict[str, List[WebSocket]] = {}


@app.websocket("/ws/battle/{room_id}")
async def ws_battle_room(ws: WebSocket, room_id: str) -> None:
    await ws.accept()
    _battle_sockets.setdefault(room_id, []).append(ws)
    try:
        while True:
            payload = await ws.receive_json()
            if payload.get("type") == "cast_move":
                res = await battle_match_service.execute_turn(
                    room_id=room_id,
                    actor_user_id=payload.get("actor_user_id", ""),
                    preset_move_id=payload.get("preset_move_id"),
                    free_gesture_meaning=payload.get("free_gesture_meaning"),
                )
                for peer in list(_battle_sockets.get(room_id, [])):
                    await peer.send_json({"type": "battle_update", "data": res})
    except WebSocketDisconnect:
        if room_id in _battle_sockets and ws in _battle_sockets[room_id]:
            _battle_sockets[room_id].remove(ws)
