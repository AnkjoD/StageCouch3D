"""FastAPI Backend for StageCoach 3D."""

import base64
from dataclasses import dataclass, field
import json
from pathlib import Path
import tempfile
from typing import Optional
import uuid
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel

from app.sample_data.generate_samples import SAMPLE_DIR, generate_all
from app.schemas import (
    CreateSessionResponse,
    DefenseAnswerRequest,
    DefenseAnswerResponse,
    DeliveryMetrics,
    LiveTelemetry,
    SessionMode,
    SessionReport,
    SimulateRequest,
    XAIEvent,
)
from app.services.asr_engine import StreamingASREngine
from app.services.audio_dsp import AudioProsodyAnalyzer
from app.services.content_critic import ContentSubstanceCritic
from app.services.db import StageCoachDB
from app.services.multimodal_fusion import MultimodalFusionScorer
from app.services.slide_alignment import SlideDeckService
from app.services.rvc_engine import scan_local_rvc_models
from app.services.tts_service import (
    DEFAULT_ROSTER,
    VoiceConfig,
    get_voice_config,
    save_voice_config,
    synthesize_speech_b64,
    synthesize_speech_with_meta,
)
from app.services.vision_3d import Vision3DAnalyzer
from app.services.video_ingestor import ingest_video_into_session


@dataclass
class ActiveSession:
    session_id: str
    mode: SessionMode
    language: str
    slides_service: SlideDeckService
    critic: ContentSubstanceCritic
    asr: StreamingASREngine
    audio_dsp: AudioProsodyAnalyzer
    vision: Vision3DAnalyzer
    judge_roster: list[str] = field(default_factory=lambda: list(DEFAULT_ROSTER))
    current_slide_idx: int = 0
    transcript_chunks: list[str] = field(default_factory=list)
    engagement_history: list[float] = field(default_factory=list)
    wpm_history: list[float] = field(default_factory=list)
    gaze_center_hits: int = 0
    gaze_total_hits: int = 0
    total_fillers: int = 0
    xai_events: list[XAIEvent] = field(default_factory=list)
    latest_delivery: DeliveryMetrics = field(default_factory=DeliveryMetrics)
    last_report: Optional[SessionReport] = None
    elapsed_sec: float = 0.0
    user_id: Optional[int] = None


app = FastAPI(title="StageCoach 3D API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).resolve().parents[1] / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

fusion_scorer = MultimodalFusionScorer()
db = StageCoachDB()
SESSIONS: dict[str, ActiveSession] = {}


def _extract_bearer_token(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return authorization.strip()


class AuthRegisterRequest(BaseModel):
    username: str
    password: str
    display_name: str = ""


class AuthLoginRequest(BaseModel):
    username: str
    password: str


@app.post("/api/auth/register")
async def auth_register(req: AuthRegisterRequest):
    try:
        return db.register_user(req.username, req.password, req.display_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/auth/login")
async def auth_login(req: AuthLoginRequest):
    try:
        return db.login_user(req.username, req.password)
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


@app.get("/api/auth/me")
async def auth_me(authorization: Optional[str] = Header(None)):
    user = db.get_user_by_token(_extract_bearer_token(authorization))
    return {"user": user}


@app.get("/api/history")
async def list_session_history(authorization: Optional[str] = Header(None)):
    user = db.get_user_by_token(_extract_bearer_token(authorization))
    uid = user["id"] if user else None
    return {"user": user, "items": db.list_history(uid)}


@app.get("/api/history/{session_id}")
async def get_history_report(session_id: str):
    report_dict = db.get_saved_report(session_id)
    if not report_dict:
        raise HTTPException(status_code=404, detail="Saved session report not found")
    return report_dict


class TestVoiceRequest(BaseModel):
    character_key: str = "doloris"
    text: str = "Xin chào, tôi là Doloris. Hãy trình bày rõ số liệu thực nghiệm của bạn."
    language: str = "vi"


class RosterUpdateRequest(BaseModel):
    judge_roster: list[str]


@app.get("/api/live2d/characters")
async def get_live2d_characters():
    manifest_path = STATIC_DIR / "live2d" / "manifest.json"
    if not manifest_path.exists():
        return []
    return json.loads(manifest_path.read_text(encoding="utf-8"))


@app.get("/api/rvc/status")
async def api_rvc_status():
    return scan_local_rvc_models()


@app.get("/api/voice-config", response_model=VoiceConfig)
async def api_get_voice_config():
    return get_voice_config()


@app.post("/api/voice-config", response_model=VoiceConfig)
async def api_save_voice_config(cfg: VoiceConfig):
    return save_voice_config(cfg)


@app.post("/api/live2d/test-voice")
async def api_test_voice(req: TestVoiceRequest):
    audio_b64, fallback, engine_used = await synthesize_speech_with_meta(
        req.text, judge_index=0, language=req.language, character_key=req.character_key
    )
    return {"audio_b64": audio_b64, "use_browser_tts_fallback": fallback, "engine_used": engine_used}


@app.post("/api/sessions/{session_id}/roster")
async def update_session_roster(session_id: str, req: RosterUpdateRequest):
    sess = SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")
    if req.judge_roster:
        sess.judge_roster = req.judge_roster[:3]
    return {"judge_roster": sess.judge_roster}


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "service": "StageCoach 3D",
        "benchmark_loaded": bool(fusion_scorer.load_benchmark_metrics()),
    }


@app.get("/api/research-metrics")
async def research_metrics():
    return fusion_scorer.load_benchmark_metrics()


@app.post("/api/sessions", response_model=CreateSessionResponse)
async def create_session(
    mode: SessionMode = Form("defense_hall"),
    language: str = Form("vi"),
    use_sample: bool = Form(False),
    slides_pdf: Optional[UploadFile] = File(None),
    report_pdf: Optional[UploadFile] = File(None),
    authorization: Optional[str] = Header(None),
):
    current_user = db.get_user_by_token(_extract_bearer_token(authorization))
    session_id = uuid.uuid4().hex[:10]
    slides_svc = SlideDeckService()
    critic = ContentSubstanceCritic()
    slide_warnings: list[str] = []
    has_report = False

    if use_sample:
        s_path = SAMPLE_DIR / "sample_slides.pdf"
        r_path = SAMPLE_DIR / "sample_report.pdf"
        if not s_path.exists() or not r_path.exists():
            generate_all()
        slide_warnings = slides_svc.load_pdf_file(s_path)
        critic.load_report_file(r_path)
        has_report = True
    else:
        if slides_pdf is not None:
            slide_warnings = slides_svc.load_pdf_bytes(await slides_pdf.read())
        if report_pdf is not None:
            critic.load_report_bytes(await report_pdf.read())
            has_report = True

    sess = ActiveSession(
        session_id=session_id,
        mode=mode,
        language=language,
        slides_service=slides_svc,
        critic=critic,
        asr=StreamingASREngine(language=language),
        audio_dsp=AudioProsodyAnalyzer(),
        vision=Vision3DAnalyzer(),
        user_id=current_user["id"] if current_user else None,
    )
    SESSIONS[session_id] = sess

    slide_urls = [f"/api/sessions/{session_id}/slides/{i}.png" for i in range(len(slides_svc.slides))]
    return CreateSessionResponse(
        session_id=session_id,
        mode=mode,
        language=language,
        slide_count=len(slides_svc.slides),
        slide_urls=slide_urls,
        has_report=has_report,
        slide_warnings=slide_warnings,
    )


@app.get("/api/sessions/{session_id}/slides/{slide_idx}.png")
async def get_slide_image(session_id: str, slide_idx: int):
    sess = SESSIONS.get(session_id)
    if not sess or slide_idx < 0 or slide_idx >= len(sess.slides_service.slides):
        raise HTTPException(status_code=404, detail="Slide not found")
    return Response(content=sess.slides_service.slides[slide_idx].png_bytes, media_type="image/png")


@app.websocket("/ws/session/{session_id}")
async def session_ws(websocket: WebSocket, session_id: str):
    sess = SESSIONS.get(session_id)
    if not sess:
        await websocket.close(code=4004)
        return
    await websocket.accept()
    try:
        while True:
            msg = await websocket.receive_json()
            mtype = msg.get("type")
            live_alerts: list[str] = []
            transcript_chunk = ""

            if mtype == "slide_change":
                sess.current_slide_idx = int(msg.get("slide_idx", 0))
            elif mtype == "video_frame":
                vres = sess.vision.analyze_frame_b64(msg.get("jpeg_b64", ""))
                sess.latest_delivery.gaze_zone = vres.gaze_zone
                sess.latest_delivery.head_yaw_deg = vres.head_yaw_deg
                sess.latest_delivery.head_pitch_deg = vres.head_pitch_deg
                sess.latest_delivery.head_roll_deg = vres.head_roll_deg
                sess.latest_delivery.gesture_state = vres.gesture_state
                sess.latest_delivery.gesture_energy = vres.gesture_energy
                sess.gaze_total_hits += 1
                if vres.gaze_zone in ("AUDIENCE_CENTER", "AUDIENCE_SIDES"):
                    sess.gaze_center_hits += 1
                live_alerts.extend(vres.alerts)
            elif mtype == "audio_pcm":
                raw = base64.b64decode(msg.get("pcm_b64", ""))
                pcm = np.frombuffer(raw, dtype=np.int16)
                sr = int(msg.get("sample_rate", 16000))
                dur = pcm.size / float(max(sr, 1))
                sess.elapsed_sec += dur

                pros = sess.audio_dsp.analyze(pcm)
                sess.latest_delivery.f0_mean_hz = pros.f0_mean_hz
                sess.latest_delivery.f0_std_hz = pros.f0_std_hz
                sess.latest_delivery.pitch_expressiveness = pros.pitch_expressiveness
                sess.latest_delivery.rms_db = pros.rms_db
                sess.latest_delivery.jitter_pct = pros.jitter_pct
                sess.latest_delivery.shimmer_pct = pros.shimmer_pct
                sess.latest_delivery.pause_ratio = pros.pause_ratio
                live_alerts.extend(pros.alerts)

                slide_hint = None
                if sess.slides_service.slides and 0 <= sess.current_slide_idx < len(sess.slides_service.slides):
                    slide_hint = sess.slides_service.slides[sess.current_slide_idx].text[:200]
                asr_res = sess.asr.transcribe_chunk(pcm, dur, sess.language, context_keywords=slide_hint)
                if asr_res.text:
                    transcript_chunk = asr_res.text
                    sess.transcript_chunks.append(asr_res.text)
                    sess.latest_delivery.wpm = asr_res.wpm
                    sess.latest_delivery.filler_count += asr_res.filler_count
                    sess.latest_delivery.recent_fillers = asr_res.fillers_found
                    sess.total_fillers += asr_res.filler_count
                    sess.wpm_history.append(asr_res.wpm)
                    live_alerts.extend(asr_res.alerts)
            elif mtype == "transcript_override":
                text = str(msg.get("text", "")).strip()
                dur = float(msg.get("duration_sec", 4.0))
                sess.elapsed_sec += dur
                if text:
                    asr_res = sess.asr.analyze_text(text, dur)
                    transcript_chunk = asr_res.text
                    sess.transcript_chunks.append(asr_res.text)
                    sess.latest_delivery.wpm = asr_res.wpm
                    sess.latest_delivery.filler_count += asr_res.filler_count
                    sess.latest_delivery.recent_fillers = asr_res.fillers_found
                    sess.total_fillers += asr_res.filler_count
                    sess.wpm_history.append(asr_res.wpm)
                    live_alerts.extend(asr_res.alerts)

            recent_text = " ".join(sess.transcript_chunks[-3:])
            align = sess.slides_service.evaluate_alignment(recent_text, sess.current_slide_idx)
            if align.status == "PARROT_READING":
                live_alerts.append("PARROT_READING")
                sess.xai_events.append(
                    XAIEvent(
                        timestamp_sec=round(sess.elapsed_sec, 1),
                        category="PARROT_READING",
                        severity="high",
                        title="Đọc vẹt nguyên chữ trên Slide",
                        transcript_excerpt=recent_text[:120],
                        observation=f"Độ trùng khớp câu chữ với Slide {sess.current_slide_idx + 1} đạt {int(align.rouge_l_overlap * 100)}%.",
                        impact="Khán giả tự đọc slide nhanh hơn bạn nói, làm giảm uy tín thuyết trình.",
                        suggestion="Chỉ giữ từ khóa trên slide và dùng ngôn ngữ tự nhiên để giải thích ví dụ thực tế.",
                    )
                )
            elif align.status == "OFF_SLIDE_DRIFT":
                live_alerts.append("OFF_SLIDE_DRIFT")

            eng, aud_state = fusion_scorer.score_live_engagement(
                pitch_expressiveness=sess.latest_delivery.pitch_expressiveness,
                wpm=sess.latest_delivery.wpm,
                filler_count=sess.latest_delivery.filler_count,
                gaze_zone=sess.latest_delivery.gaze_zone,
                gesture_energy=sess.latest_delivery.gesture_energy,
                alignment_status=align.status,
                recent_history=sess.engagement_history[-5:],
            )
            sess.engagement_history.append(eng)

            telemetry = LiveTelemetry(
                timestamp_sec=round(sess.elapsed_sec, 1),
                engagement=eng,
                audience_state=aud_state,
                transcript_chunk=transcript_chunk,
                full_transcript=" ".join(sess.transcript_chunks),
                delivery=sess.latest_delivery,
                alignment=align,
                live_alerts=list(dict.fromkeys(live_alerts)),
            )
            await websocket.send_json(telemetry.model_dump())
    except (WebSocketDisconnect, RuntimeError):
        pass


@app.post("/api/sessions/{session_id}/finalize", response_model=SessionReport)
async def finalize_session(session_id: str):
    sess = SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")

    real_vid = getattr(sess, "real_talk_video_path", None)
    if real_vid and Path(real_vid).exists() and len(" ".join(sess.transcript_chunks).split()) < 15:
        import subprocess
        with tempfile.NamedTemporaryFile(suffix=".raw", delete=False) as tf:
            raw_p = Path(tf.name)
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(real_vid), "-ac", "1", "-ar", "16000", "-f", "s16le", str(raw_p)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            pcm = np.frombuffer(raw_p.read_bytes(), dtype=np.int16)
            if pcm.size > 8000:
                asr_res = sess.asr.transcribe_chunk(pcm, pcm.size / 16000.0)
                if asr_res.text.strip():
                    sess.transcript_chunks = [asr_res.text.strip()]
                if asr_res.wpm > 0:
                    sess.wpm_history.append(asr_res.wpm)
                sess.elapsed_sec = max(sess.elapsed_sec, round(pcm.size / 16000.0, 1))
        finally:
            raw_p.unlink(missing_ok=True)

    full_transcript = " ".join(sess.transcript_chunks).strip()
    critic_res = sess.critic.analyze(full_transcript, duration_sec=max(sess.elapsed_sec, 60.0))

    avg_eng = float(np.mean(sess.engagement_history)) if sess.engagement_history else 0.7
    delivery_score = round(min(98.0, max(15.0, avg_eng * 100.0)), 1)
    content_score = critic_res.content_score
    overall_score = round(0.45 * delivery_score + 0.55 * content_score, 1)

    quadrant, q_label, q_summary = fusion_scorer.classify_quadrant(delivery_score, content_score)
    avg_wpm = round(float(np.mean(sess.wpm_history)), 1) if sess.wpm_history else 0.0
    eye_pct = round((sess.gaze_center_hits / max(sess.gaze_total_hits, 1)) * 100.0, 1) if sess.gaze_total_hits else 75.0

    has_parrot = any(e.category == "PARROT_READING" for e in sess.xai_events)
    eff_pitch = (
        sess.latest_delivery.pitch_expressiveness
        if sess.wpm_history and sess.latest_delivery.f0_mean_hz > 0
        else (0.82 if avg_eng >= 0.75 else 0.32)
    )
    eff_gest = (
        sess.latest_delivery.gesture_energy
        if sess.gaze_total_hits > 0 and sess.latest_delivery.gesture_state != "UNKNOWN"
        else (0.74 if avg_eng >= 0.75 else 0.35)
    )
    eff_gaze = "AUDIENCE_CENTER" if eye_pct >= 60.0 else "LOOKING_DOWN_NOTES"
    eff_align = "PARROT_READING" if has_parrot else "GOOD_ELABORATION"
    channel_contributions = fusion_scorer.explain_channel_contributions(
        eff_pitch, avg_wpm, sess.total_fillers, eff_gaze, eff_gest, eff_align
    )

    # Return report immediately; defense question audio is synthesized on-demand when user clicks 'Nghe 3D Hỏi'
    for q in critic_res.questions:
        q.audio_b64 = None
        q.use_browser_tts_fallback = False

    all_events = sorted(sess.xai_events + critic_res.events, key=lambda e: e.timestamp_sec)
    report = SessionReport(
        session_id=session_id,
        mode=sess.mode,
        delivery_score=delivery_score,
        content_score=content_score,
        overall_score=overall_score,
        quadrant=quadrant,
        quadrant_label=q_label,
        quadrant_summary=q_summary,
        evidence_to_claim_ratio=critic_res.evidence_to_claim_ratio,
        claim_count=critic_res.claim_count,
        evidence_count=critic_res.evidence_count,
        fluff_count=critic_res.fluff_count,
        contradiction_count=critic_res.contradiction_count,
        total_wpm=avg_wpm,
        total_fillers=sess.total_fillers,
        audience_eye_contact_pct=eye_pct,
        xai_timeline=all_events,
        claim_evidence_graph=critic_res.graph,
        defense_questions=critic_res.questions,
        channel_contributions=channel_contributions,
        full_transcript=full_transcript,
        report_coverage_ratio=critic_res.report_coverage_ratio,
        missing_report_points=critic_res.missing_report_points,
        content_rubric=critic_res.content_rubric,
    )
    sess.last_report = report
    db.save_session_report(session_id, sess.user_id, len(sess.slides_service.slides), report.model_dump())
    return report


@app.get("/api/unity/live-state")
async def get_unity_live_state():
    """Lightweight live-state endpoint for external 3D / Unity viewers."""
    if not SESSIONS:
        return {"active": False}
    latest_id = list(SESSIONS.keys())[-1]
    sess = SESSIONS[latest_id]
    slide_count = len(sess.slides_service.slides)
    slide_url = f"/api/sessions/{latest_id}/slides/{sess.current_slide_idx}" if slide_count > 0 else None
    return {
        "active": True,
        "session_id": latest_id,
        "mode": sess.mode,
        "current_slide_idx": sess.current_slide_idx,
        "slide_count": slide_count,
        "slide_image_url": slide_url,
        "engagement": sess.engagement_history[-1] if sess.engagement_history else 0.72,
        "wpm": sess.latest_delivery.wpm,
        "gaze_zone": sess.latest_delivery.gaze_zone,
    }


@app.post("/api/sessions/{session_id}/simulate", response_model=SessionReport)
async def simulate_session(session_id: str, req: SimulateRequest):
    sess = SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")

    sess.transcript_chunks.clear()
    sess.engagement_history.clear()
    sess.wpm_history.clear()
    sess.xai_events.clear()
    sess.total_fillers = 0

    if req.scenario == "good_defense":
        sess.elapsed_sec = 95.0
        sess.engagement_history = [0.82, 0.85, 0.88, 0.84]
        sess.wpm_history = [128.0, 134.0, 130.0]
        sess.gaze_center_hits = 18
        sess.gaze_total_hits = 20
        sess.transcript_chunks = [
            "Xin chào Hội đồng, nhóm em trình bày hệ thống EcoPulse AI nhằm tối ưu điện năng tiêu thụ cho tòa nhà văn phòng.",
            "Nhóm sử dụng thuật toán Cross-Attention kết hợp YOLOv11-nano để phát hiện vùng phòng trống vẫn bật điều hòa.",
            "Trên tập dữ liệu chuẩn gồm 2,400 mẫu đo thực tế, mô hình đạt độ chính xác F1-score = 84.5% và giúp giảm 18% chi phí điện hàng tháng.",
            "Sản phẩm triển khai dạng phần mềm SaaS thuần túy với gói thuê bao 399,000 VND/tháng cho doanh nghiệp vừa và nhỏ.",
        ]
    else:
        sess.elapsed_sec = 90.0
        sess.engagement_history = [0.68, 0.49, 0.42, 0.45]
        sess.wpm_history = [182.0, 178.0, 185.0]
        sess.total_fillers = 6
        sess.gaze_center_hits = 6
        sess.gaze_total_hits = 20
        sess.transcript_chunks = [
            "Ờ thì là hệ thống của tụi em kết hợp AI, Deep Learning, Big Data, Blockchain và Cloud cực kỳ đột phá và tối ưu vượt trội.",
            "Huan luyen va kiem thu tren tap du lieu chuan gom 2,400 mau do thuc te. Mo hinh dat F1-score = 84.5% trong bai toan phat hien lang phi dien.",
            "Thực tế mô hình của tụi em đạt độ chính xác F1-score = 96% và giúp tiết kiệm rất nhiều tiền điện cho mọi doanh nghiệp.",
        ]
        sess.xai_events.append(
            XAIEvent(
                timestamp_sec=32.0,
                category="PARROT_READING",
                severity="high",
                title="Đọc vẹt nguyên chữ trên Slide 4",
                transcript_excerpt=sess.transcript_chunks[1],
                observation="Độ trùng khớp câu chữ với Slide 4 đạt 94%.",
                impact="Khán giả 3D mất tập trung và giảm điểm phong thái.",
                suggestion="Tóm tắt ý chính bằng lời nói tự nhiên thay vì đọc nguyên văn.",
            )
        )
        sess.xai_events.append(
            XAIEvent(
                timestamp_sec=50.0,
                category="MONOTONE_VOICE",
                severity="medium",
                title="Giọng nói đều đều & Nói quá nhanh (182 WPM)",
                transcript_excerpt=sess.transcript_chunks[0],
                observation="Độ biến thiên cao độ F0 thấp (< 11 Hz) kèm 6 từ đệm ('ờ', 'thì là').",
                impact="Người nghe khó nắm bắt từ khóa trọng tâm.",
                suggestion="Ngắt nghỉ 1 giây sau mỗi số liệu quan trọng và hạ tốc độ về 130 WPM.",
            )
        )

    return await finalize_session(session_id)


@app.post("/api/sessions/{session_id}/answer-defense", response_model=DefenseAnswerResponse)
async def answer_defense(session_id: str, req: DefenseAnswerRequest):
    sess = SESSIONS.get(session_id)
    if not sess or not sess.last_report:
        raise HTTPException(status_code=404, detail="Session or finalized report not found")

    question = next((q for q in sess.last_report.defense_questions if q.question_id == req.question_id), None)
    if not question:
        raise HTTPException(status_code=404, detail="Question not found")

    res = sess.critic.evaluate_defense_answer(question, req.answer_text)
    char_key = sess.judge_roster[question.judge_index % len(sess.judge_roster)] if sess.judge_roster else None
    audio_b64, fallback = await synthesize_speech_b64(
        res.feedback_text, judge_index=question.judge_index, language=sess.language, character_key=char_key
    )
    res.audio_b64 = audio_b64
    res.use_browser_tts_fallback = fallback
    db.save_qa_answer(session_id, sess.user_id, req.question_id, req.answer_text, res.score, res.feedback_text)
    return res


@app.post("/api/sessions/{session_id}/upload-video", response_model=SessionReport)
async def upload_session_video(
    session_id: str,
    video_file: UploadFile = File(...),
    start_sec: float = Form(0.0),
    max_duration_sec: float = Form(75.0),
):
    sess = SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")

    suffix = Path(video_file.filename or "talk.mp4").suffix or ".mp4"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp.write(await video_file.read())
        tmp.close()
        ingest_video_into_session(
            sess,
            Path(tmp.name),
            fusion_scorer,
            start_sec=start_sec,
            max_duration_sec=max_duration_sec,
        )
    finally:
        Path(tmp.name).unlink(missing_ok=True)

    return await finalize_session(session_id)


@app.post("/api/sessions/evaluate-real-sample")
async def evaluate_real_sample():
    real_dir = Path(__file__).resolve().parent / "sample_data" / "real_talk"
    slides_path = real_dir / "fosdem_slides.pdf"
    report_path = real_dir / "fosdem_report.pdf"
    video_path = real_dir / "fosdem_talk.webm"
    cached_json = real_dir / "last_evaluation_report.json"

    if not slides_path.exists() or not report_path.exists():
        raise HTTPException(status_code=404, detail="Real talk assets not downloaded yet. Run scripts/evaluate_real_video.py first.")

    session_id = uuid.uuid4().hex[:10]
    slides_svc = SlideDeckService()
    slide_warnings = slides_svc.load_pdf_file(slides_path)
    critic = ContentSubstanceCritic()
    critic.load_report_file(report_path)

    sess = ActiveSession(
        session_id=session_id,
        mode="defense_hall",
        language="en",
        slides_service=slides_svc,
        critic=critic,
        asr=StreamingASREngine(language="en"),
        audio_dsp=AudioProsodyAnalyzer(),
        vision=Vision3DAnalyzer(),
    )
    setattr(sess, "real_talk_video_path", sample["video_path"])
    SESSIONS[session_id] = sess

    slide_urls = [f"/api/sessions/{session_id}/slides/{i}.png" for i in range(len(slides_svc.slides))]
    sess_resp = CreateSessionResponse(
        session_id=session_id,
        mode="defense_hall",
        language="en",
        slide_count=len(slides_svc.slides),
        slide_urls=slide_urls,
        has_report=True,
        slide_warnings=slide_warnings,
    )

    if cached_json.exists():
        rep_data = json.loads(cached_json.read_text(encoding="utf-8"))
        rep_data["session_id"] = session_id
        rep = SessionReport(**rep_data)
        sess.last_report = rep
    elif video_path.exists():
        ingest_video_into_session(sess, video_path, fusion_scorer, start_sec=15.0, max_duration_sec=75.0)
        rep = await finalize_session(session_id)
    else:
        raise HTTPException(status_code=404, detail="Cached report and video not found.")

    return {"session": sess_resp.model_dump(), "report": rep.model_dump()}


def _get_real_talk_samples() -> list[dict]:
    import fitz

    real_dir = Path(__file__).resolve().parent / "sample_data" / "real_talk"
    catalog = [
        {
            "id": "vn_ecopulse_good",
            "title": "🇻🇳 EcoPulse AI — Thuyết trình Tiếng Việt (Bài Tốt)",
            "subtitle": "5 slide tiếng Việt • Có bằng chứng & Đồ thị Luận điểm",
            "language": "vi",
            "slides_path": real_dir / "vn_ecopulse_good" / "slides.pdf",
            "report_path": real_dir / "vn_ecopulse_good" / "report.pdf",
            "video_path": real_dir / "vn_ecopulse_good" / "clip.mp4",
        },
        {
            "id": "vn_medvision_error",
            "title": "🇻🇳 MedVision AI — Thuyết trình Tiếng Việt (Bắt lỗi Sai số)",
            "subtitle": "5 slide tiếng Việt • Cố tình nói sai số liệu 98.5% vs 86.4%",
            "language": "vi",
            "slides_path": real_dir / "vn_medvision_error" / "slides.pdf",
            "report_path": real_dir / "vn_medvision_error" / "report.pdf",
            "video_path": real_dir / "vn_medvision_error" / "clip.mp4",
        },
        {
            "id": "fosdem_security",
            "title": "🇬🇧 FOSDEM 2025 — Supply Chain Security (Tiếng Anh)",
            "subtitle": "18 slide hội nghị thật • Video diễn giả quốc tế",
            "language": "en",
            "slides_path": real_dir / "fosdem_slides.pdf",
            "report_path": real_dir / "fosdem_report.pdf",
            "video_path": real_dir / "fosdem_clip.mp4",
        },
    ]
    available = []
    for item in catalog:
        if item["slides_path"].exists() and item["report_path"].exists() and item["video_path"].exists():
            doc = fitz.open(str(item["slides_path"]))
            slide_count = len(doc)
            doc.close()
            available.append({**item, "slide_count": slide_count, "video_url": f"/api/real-talks/{item['id']}/video.mp4"})
    return available


@app.get("/api/real-talks")
async def list_real_talks():
    return [
        {
            "id": s["id"],
            "title": s["title"],
            "subtitle": s["subtitle"],
            "language": s["language"],
            "slide_count": s["slide_count"],
            "video_url": s["video_url"],
        }
        for s in _get_real_talk_samples()
    ]


@app.get("/api/real-talks/{sample_id}/video.mp4")
async def get_real_talk_sample_video(sample_id: str):
    sample = next((s for s in _get_real_talk_samples() if s["id"] == sample_id), None)
    if not sample:
        raise HTTPException(status_code=404, detail=f"Sample {sample_id} not found")
    return FileResponse(
        path=str(sample["video_path"]),
        media_type="video/mp4",
        headers={"Access-Control-Allow-Origin": "*"},
    )


@app.post("/api/sessions/init-real-talk/{sample_id}", response_model=CreateSessionResponse)
async def init_real_talk_sample_session(sample_id: str):
    sample = next((s for s in _get_real_talk_samples() if s["id"] == sample_id), None)
    if not sample:
        raise HTTPException(status_code=404, detail=f"Sample {sample_id} not found")

    session_id = uuid.uuid4().hex[:10]
    slides_svc = SlideDeckService()
    slide_warnings = slides_svc.load_pdf_file(sample["slides_path"])
    critic = ContentSubstanceCritic()
    critic.load_report_file(sample["report_path"])

    lang = sample["language"]
    sess = ActiveSession(
        session_id=session_id,
        mode="defense_hall",
        language=lang,
        slides_service=slides_svc,
        critic=critic,
        asr=StreamingASREngine(language=lang),
        audio_dsp=AudioProsodyAnalyzer(),
        vision=Vision3DAnalyzer(),
    )
    setattr(sess, "real_talk_video_path", sample["video_path"])
    SESSIONS[session_id] = sess

    slide_urls = [f"/api/sessions/{session_id}/slides/{i}.png" for i in range(len(slides_svc.slides))]
    return CreateSessionResponse(
        session_id=session_id,
        mode="defense_hall",
        language=lang,
        slide_count=len(slides_svc.slides),
        slide_urls=slide_urls,
        has_report=True,
        slide_warnings=slide_warnings,
    )


@app.get("/api/real-talk/video.mp4")
async def get_real_talk_video():
    return await get_real_talk_sample_video("fosdem_security")


@app.post("/api/sessions/init-real-talk", response_model=CreateSessionResponse)
async def init_real_talk_session():
    return await init_real_talk_sample_session("fosdem_security")
