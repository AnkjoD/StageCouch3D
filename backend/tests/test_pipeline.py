"""Automated pytest suite for StageCoach 3D AI pipeline & FastAPI endpoints."""

from fastapi.testclient import TestClient
import numpy as np

from app.main import app
from app.sample_data.generate_samples import SAMPLE_DIR, generate_all
from app.services.audio_dsp import AudioProsodyAnalyzer
from app.services.content_critic import ContentSubstanceCritic
from app.services.slide_alignment import SlideDeckService


def test_audio_dsp_monotone_vs_expressive():
    sr = 16000
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False)
    # Flat 150 Hz sine wave -> monotone
    flat_wave = (0.3 * np.sin(2 * np.pi * 150.0 * t) * 32767).astype(np.int16)
    # Frequency-modulated wave (120 Hz to 240 Hz) -> expressive
    freq_sweep = 180.0 + 55.0 * np.sin(2 * np.pi * 2.5 * t)
    phase = 2 * np.pi * np.cumsum(freq_sweep) / sr
    mod_wave = (0.3 * np.sin(phase) * 32767).astype(np.int16)

    analyzer = AudioProsodyAnalyzer(sample_rate=sr)
    flat_res = analyzer.analyze(flat_wave)
    mod_res = analyzer.analyze(mod_wave)

    assert "MONOTONE_VOICE" in flat_res.alerts
    assert mod_res.f0_std_hz > flat_res.f0_std_hz
    assert mod_res.pitch_expressiveness > flat_res.pitch_expressiveness


def test_slide_alignment_parrot_and_drift():
    s_path, _ = generate_all()
    svc = SlideDeckService()
    svc.load_pdf_file(s_path)
    assert len(svc.slides) == 5

    # Verbatim reading of Slide 4
    verbatim = "Huan luyen va kiem thu tren tap du lieu chuan gom 2,400 mau do thuc te. Mo hinh dat F1-score = 84.5% trong bai toan phat hien lang phi dien."
    res_parrot = svc.evaluate_alignment(verbatim, current_slide_idx=3)
    assert res_parrot.status == "PARROT_READING"

    # Good elaboration
    elaboration = "O phan thuc nghiem nay, nhom da kiem thu ky luong va nhan thay mo hinh hoat dong rat on dinh khi trien khai."
    res_good = svc.evaluate_alignment(elaboration, current_slide_idx=3)
    assert res_good.status in ("GOOD_ELABORATION", "OFF_SLIDE_DRIFT")

    # Completely off-topic drift
    drift = "Hom nay troi mua to qua nen em di an bun bo hue voi ban o quan Go Vap."
    res_drift = svc.evaluate_alignment(drift, current_slide_idx=3)
    assert res_drift.status == "OFF_SLIDE_DRIFT"


def test_content_critic_contradiction_and_fluff():
    _, r_path = generate_all()
    critic = ContentSubstanceCritic()
    critic.load_report_file(r_path)

    # Spoken transcript with buzzword fluff + 96% vs 84.5% contradiction
    bad_transcript = (
        "He thong cua tui em ket hop AI, Deep Learning, Big Data, Blockchain va Cloud cuc ky dot pha va toi uu vuot troi. "
        "Ket qua thuc nghiem cho thay mo hinh dat do chinh xac F1-score = 96% trong viec phat hien trang thai lang phi dien nang."
    )
    res = critic.analyze(bad_transcript, duration_sec=60.0)
    assert res.contradiction_count >= 1
    assert any(e.category == "FACT_CONTRADICTION" for e in res.events)
    assert res.fluff_count >= 1


def test_semantic_contradiction_without_numbers_and_graph_fields():
    critic = ContentSubstanceCritic()
    critic.set_report_sentences([
        "Hệ thống chạy rất chậm và còn hạn chế khi mất kết nối mạng.",
        "Tập dữ liệu thử nghiệm gồm 2,400 mẫu thu thập thực tế.",
    ])

    spoken = "Hệ thống của nhóm chạy cực mượt và ổn định trong mọi điều kiện mất kết nối mạng."
    res = critic.analyze(spoken, duration_sec=45.0)
    assert res.contradiction_count >= 1
    contradiction_nodes = [n for n in res.graph.nodes if n.node_type == "CONTRADICTION"]
    assert len(contradiction_nodes) >= 1
    assert contradiction_nodes[0].full_text == spoken
    assert contradiction_nodes[0].report_ref == "Hệ thống chạy rất chậm và còn hạn chế khi mất kết nối mạng."


def test_multimodal_temporal_smoothing_and_channel_xai():
    from app.services.multimodal_fusion import MultimodalFusionScorer

    scorer = MultimodalFusionScorer()
    eng1, _ = scorer.score_live_engagement(0.85, 130.0, 0, "AUDIENCE_CENTER", 0.75, "GOOD_ELABORATION")
    eng2, _ = scorer.score_live_engagement(0.20, 195.0, 4, "LOOKING_DOWN_NOTES", 0.15, "PARROT_READING")
    # Temporal smoothing prevents instant cliff-drop in a single noisy frame
    assert 0.15 <= eng2 < eng1

    contrib = scorer.explain_channel_contributions(0.85, 130.0, 2, "LOOKING_DOWN_NOTES", 0.7, "GOOD_ELABORATION")
    assert contrib["prosody"] > 0.0
    assert contrib["gaze"] < 0.0
    assert contrib["fluency"] < 0.0


def test_diagram_slide_visual_alignment():
    import fitz

    doc = fitz.open()
    page = doc.new_page(width=640, height=360)
    page.insert_text((40, 40), "Pipeline Architecture", fontsize=18)
    for x in (60, 240, 420):
        page.draw_rect(fitz.Rect(x, 120, x + 120, 200), color=(0.2, 0.4, 0.8))
    page.draw_line(fitz.Point(180, 160), fitz.Point(240, 160))
    page.draw_line(fitz.Point(360, 160), fitz.Point(420, 160))
    pdf_bytes = doc.tobytes()
    doc.close()

    svc = SlideDeckService()
    svc.load_pdf_bytes(pdf_bytes)
    assert svc.slides[0].visual is not None
    assert svc.slides[0].visual.visual_type == "CHART_OR_DIAGRAM"

    good = svc.evaluate_alignment("Sơ đồ kiến trúc pipeline gồm ba khối xử lý nối tiếp nhau.", 0)
    assert good.status == "GOOD_ELABORATION"

    drift = svc.evaluate_alignment("Hôm nay trời mưa nên tôi đi ăn phở ngoài phố.", 0)
    assert drift.status == "OFF_SLIDE_DRIFT"


def test_trained_argument_classifier_natural_vietnamese():
    from app.services.content_critic import ContentSubstanceCritic

    critic = ContentSubstanceCritic()
    assert critic._classify_sentence("Hệ thống của nhóm giúp tự động hóa quy trình kiểm tra bài thuyết trình cho sinh viên.") == "CLAIM"
    assert critic._classify_sentence("Trên tập dữ liệu gồm 2,400 mẫu đo thực tế, mô hình đạt F1-score = 84.5%.") == "EVIDENCE"
    assert critic._classify_sentence("Công nghệ lõi siêu việt giúp giải quyết triệt để mọi vấn đề của xã hội hiện đại.") == "FLUFF"
    assert critic._classify_sentence("Bây giờ mời thầy nhìn vào sơ đồ tổng quan ở trang slide tiếp theo.") == "NEUTRAL"


def test_fastapi_end_to_end_and_ws():
    client = TestClient(app)
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    create_res = client.post("/api/sessions", data={"mode": "defense_hall", "language": "vi", "use_sample": "true"})
    assert create_res.status_code == 200
    data = create_res.json()
    sid = data["session_id"]
    assert data["slide_count"] == 5
    assert data["has_report"] is True

    # WebSocket telemetry round-trip
    with client.websocket_connect(f"/ws/session/{sid}") as ws:
        ws.send_json({"type": "slide_change", "slide_idx": 3})
        ws.send_json({"type": "transcript_override", "text": "Nhom em dung Cross-Attention dat F1-score 84.5% tren 2,400 mau.", "duration_sec": 4.0})
        msg = ws.receive_json()
        assert msg["type"] == "telemetry"
        msg2 = ws.receive_json()
        assert msg2["type"] == "telemetry"
        assert 0.0 <= msg2["engagement"] <= 1.0

    # Simulation endpoint
    sim_res = client.post(f"/api/sessions/{sid}/simulate", json={"scenario": "parrot_and_bs"})
    assert sim_res.status_code == 200
    report = sim_res.json()
    assert report["contradiction_count"] >= 1
    assert len(report["defense_questions"]) == 3
    assert "channel_contributions" in report and len(report["channel_contributions"]) == 6

    # Defense Q&A evaluation
    q_id = report["defense_questions"][0]["question_id"]
    ans_res = client.post(
        f"/api/sessions/{sid}/answer-defense",
        json={"question_id": q_id, "answer_text": "Da em xin dinh chinh lai la 84.5% tren tap 2,400 mau theo bang 3 trong bao cao."},
    )
    assert ans_res.status_code == 200
    assert ans_res.json()["score"] >= 80.0


def test_ave_mujica_live2d_assets_and_voice_endpoints():
    client = TestClient(app)
    res = client.get("/api/live2d/characters")
    assert res.status_code == 200
    chars = res.json()
    assert len(chars) == 5
    keys = {c["key"] for c in chars}
    assert keys == {"oblivionis", "doloris", "mortis", "timoris", "amoris"}

    m_res = client.get("/static/live2d/doloris/model.json")
    assert m_res.status_code == 200
    assert m_res.json()["model"].endswith(".moc")

    vc_res = client.get("/api/voice-config")
    assert vc_res.status_code == 200
    assert vc_res.json()["provider"] in ("rvc_local", "edge_persona", "fish_audio", "gpt_sovits")


def test_rvc_local_strict_load_and_conversion():
    from app.services.rvc_engine import LocalRVCEngine, scan_local_rvc_models
    import base64
    import io
    import wave

    status = scan_local_rvc_models()
    assert len(status) == 5
    if not all(v["available"] for v in status.values()):
        import pytest
        pytest.skip("Local RVC .pth voice weights not present in CI")

    # Synthesize a 0.6s voiced test WAV and run through RVC v2 (doloris / uika.pth)
    sr = 16000
    t = np.linspace(0, 0.6, int(sr * 0.6), endpoint=False)
    sig = (0.35 * np.sin(2 * np.pi * 220.0 * t) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(sig.tobytes())

    wav_out = LocalRVCEngine.get().convert_audio_bytes(buf.getvalue(), "doloris", f0_up_key=0, index_rate=0.5)
    assert wav_out is not None
    assert wav_out[:4] == b"RIFF"
    assert len(wav_out) > 10000


def test_defense_answer_relevance_and_offtopic_rejection():
    from app.services.content_critic import ContentSubstanceCritic

    critic = ContentSubstanceCritic()
    critic.set_report_sentences(
        [
            "Mô hình nhận diện giọng nói đạt độ chính xác 84.5% trên tập 2,400 mẫu thử nghiệm.",
            "Độ trễ suy luận trung bình là 18ms trên GPU và chi phí vận hành thực tế thấp.",
        ]
    )
    analysis = critic.analyze(
        "Hệ thống của chúng em đạt độ chính xác 84.5% trên tập 2,400 mẫu với độ trễ 18ms khi triển khai thực tế.",
        duration_sec=15.0,
    )
    assert len(analysis.questions) == 3
    # Q3 must be grounded in report/transcript context rather than static business subscription text
    assert "thuê bao hàng tháng" not in analysis.questions[2].question_text.lower()

    q = analysis.questions[0]
    off_topic = critic.evaluate_defense_answer(
        q,
        "Hôm nay trời mưa to quá nên em đi ăn 15% tô bún bò ở quận Gò Vấp rất ngon.",
    )
    assert off_topic.score < 35.0
    assert off_topic.has_concrete_evidence is False
    assert "lạc đề" in off_topic.feedback_text.lower()

    on_topic = critic.evaluate_defense_answer(
        q,
        "Phương pháp dùng cơ chế trích xuất đặc trưng đa tầng giúp đạt 84.5% trên tập 2,400 mẫu và độ trễ 18ms theo thực nghiệm trong báo cáo.",
    )
    assert on_topic.score >= 80.0
    assert on_topic.has_concrete_evidence is True


def test_asr_silence_gate_and_hallucination_filter():
    from app.services.asr_engine import StreamingASREngine

    asr = StreamingASREngine(model_size="tiny", language="vi")
    silent_pcm = np.full(16000, 5, dtype=np.int16)
    res_silent = asr.transcribe_chunk(silent_pcm, 1.0)
    assert res_silent.text == ""
    assert res_silent.wpm == 0.0

    res_hallu = asr.analyze_text("Cảm ơn các bạn đã xem video và hãy đăng ký kênh!", 3.0)
    assert res_hallu.text == ""

    res_ok = asr.analyze_text("Hệ thống đạt độ chính xác tám mươi tư phần trăm trên tập kiểm thử.", 4.0)
    assert len(res_ok.text) > 0
    assert res_ok.wpm > 0.0


def test_report_coverage_and_smart_jury_omitted_points():
    from app.services.content_critic import ContentSubstanceCritic

    critic = ContentSubstanceCritic()
    critic.set_report_sentences(
        [
            "Mô hình nhận diện đạt độ chính xác 84.5% trên tập dữ liệu 2,400 mẫu.",
            "Độ trễ suy luận trung bình là 18ms khi chạy trên phần cứng CPU phổ thông.",
            "Hệ thống mã hóa dữ liệu đầu cuối bằng AES-256 để đảm bảo bảo mật.",
            "Chi phí vận hành hàng tháng dưới 20 USD cho quy mô phòng lab.",
        ]
    )
    analysis = critic.analyze(
        "Mô hình nhận diện đạt độ chính xác 84.5% trên tập dữ liệu 2,400 mẫu.",
        duration_sec=12.0,
    )
    assert analysis.report_coverage_ratio < 0.6
    assert len(analysis.missing_report_points) >= 2
    assert analysis.questions[2].target_issue == "OMITTED_REPORT_POINT"


def test_slide_auto_tracking_wrong_slide_and_full_talk_coverage():
    from app.services.slide_alignment import SlideDeckService, SlidePage

    deck = SlideDeckService()
    texts = [
        "Giới thiệu đề tài hệ thống nhận diện giọng nói thông minh.",
        "Kiến trúc mô hình Transformer và tập dữ liệu 2,400 mẫu kiểm thử.",
        "Chi phí triển khai thực tế thấp và bảo mật dữ liệu bằng AES-256.",
    ]
    deck.slides = [
        SlidePage(index=i, text=t, word_count=len(t.split()), too_dense=False, png_bytes=b"")
        for i, t in enumerate(texts)
    ]
    emb = deck._get_embedder()
    if emb is not None:
        deck._slide_embeddings = emb.encode(texts, normalize_embeddings=True)

    # Speaker is talking about Slide 3 while UI is still on Slide 1 (idx 0)
    res = deck.evaluate_alignment(
        "Chi phí triển khai thực tế thấp và hệ thống mã hóa bảo mật dữ liệu bằng AES-256.",
        current_slide_idx=0,
    )
    assert res.best_matching_slide == 2
    assert res.slide_mismatch is True

    full_cov = deck.evaluate_full_talk_against_slides(
        "Giới thiệu đề tài hệ thống nhận diện giọng nói thông minh. "
        "Chi phí triển khai thực tế thấp và bảo mật dữ liệu bằng AES-256."
    )
    assert 2 in full_cov["covered_slide_indices"]
    assert len(full_cov["sentences"]) >= 2


def test_content_rubric_four_criteria_breakdown():
    from app.services.content_critic import ContentSubstanceCritic

    critic = ContentSubstanceCritic()
    critic.set_report_sentences(["Mô hình đạt độ chính xác 84.5% trên tập 2,400 mẫu."])
    res = critic.analyze(
        "Hệ thống đạt hiệu quả cao. Thực nghiệm trên tập 2,400 mẫu đạt 84.5%.",
        duration_sec=15.0,
    )
    assert set(res.content_rubric.keys()) == {
        "evidence_strength",
        "report_coverage",
        "factual_consistency",
        "conciseness_clarity",
    }
    assert all(0.0 <= v <= 100.0 for v in res.content_rubric.values())


def test_slide_vlm_visual_analysis_and_pdf_integration():
    import fitz
    from app.services.slide_alignment import SlideDeckService

    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text((50, 50), "Ket qua thuc nghiem")
    for i in range(20):
        p1.draw_rect(fitz.Rect(60 + i * 15, 120, 70 + i * 15, 220))

    p2 = doc.new_page()
    p2.insert_text((50, 50), "Day la trang tom tat noi dung bang van ban thuan tuy.")
    pdf_bytes = doc.tobytes()
    doc.close()

    deck = SlideDeckService()
    deck.load_pdf_bytes(pdf_bytes)
    assert len(deck.slides) == 2
    assert deck.slides[0].visual is not None
    assert deck.slides[0].visual.drawing_count >= 18
    assert deck.slides[0].visual.visual_type == "CHART_OR_DIAGRAM"
    assert deck.slides[0].visual.vlm_backend == "local_layout_cv"
    assert deck.slides[1].visual is not None
    assert deck.slides[1].visual.visual_type in ("TEXT_ONLY", "MINIMAL_TITLE")


def test_academic_text_preprocessor_and_offtopic_report_cap():
    from app.services.text_preprocessor import clean_academic_text, clean_for_embedding

    dirty = (
        "Mô hình đạt độ chính xác 84.5% trên tập 2,400 mẫu.\n"
        "x <latexit sha1_base64=\"abc\">AAAB53icb</latexit> log x\n"
        "1 1 0 1 0 0 1 1 0 1\n"
        "The KL-divergence DKL(q(z |x)||p(z)) is minimized for sequen-\nce-to-sequence."
    )
    cleaned = clean_academic_text(dirty)
    assert "<latexit" not in cleaned
    assert "AAAB53icb" not in cleaned
    assert "1 1 0 1 0 0 1 1" not in cleaned
    assert "84.5%" in cleaned
    assert "2,400 mẫu" in cleaned

    emb_ready = clean_for_embedding(dirty)
    assert "DKL(q(z |x)||p(z))" not in emb_ready

    emb = SlideDeckService._get_embedder()
    if emb is not None:
        assert emb.max_seq_length == 256

    critic = ContentSubstanceCritic()
    critic.set_report_sentences(
        [
            "Hệ thống nhận diện giọng nói đạt 84.5% trên 2,400 mẫu.",
            "Độ trễ suy luận là 18ms trên CPU phổ thông.",
            "Dữ liệu được mã hóa đầu cuối bằng AES-256.",
            "Chi phí vận hành dưới 20 USD mỗi tháng.",
        ]
    )
    off_topic = critic.analyze(
        "Hôm nay trời mưa to quá nên em đi ăn 15% tô bún bò ở quận Gò Vấp rất ngon.",
        duration_sec=20.0,
    )
    assert off_topic.report_coverage_ratio < 0.30
    assert off_topic.content_score < 48.0


def test_strict_evidence_grounding_and_contextual_asr_and_vision3d():
    from app.services.asr_engine import StreamingASREngine
    from app.services.vision_3d import Vision3DAnalyzer

    # 1. Strict EVIDENCE: generic "phuong phap" without numbers must NOT be EVIDENCE
    critic = ContentSubstanceCritic()
    critic.set_report_sentences(["Mô hình đạt độ chính xác 84.5% trên tập 2,400 mẫu."])
    assert critic._classify_sentence("Hệ thống dùng phương pháp học sâu rất hay.") != "EVIDENCE"
    assert critic._classify_sentence("Thực nghiệm đạt độ chính xác 84.5% trên 2,400 mẫu.") == "EVIDENCE"

    # 2. Contextual ASR accepts context_keywords without breaking silence gate
    asr = StreamingASREngine(model_size="tiny", language="vi")
    silent = np.zeros(16000, dtype=np.int16)
    assert asr.transcribe_chunk(silent, 1.0, context_keywords="F1-score BLEU AES-256").text == ""

    # 3. Vision3D MediaPipe must be available after protobuf 4.25.x pin
    vis = Vision3DAnalyzer()
    assert vis._mp_available is True
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    vres = vis.analyze_frame(blank)
    assert vres.gaze_zone == "AUDIENCE_CENTER"


def test_semitone_gender_fairness_articulation_pause_and_conformal_fusion():
    from app.services.asr_engine import StreamingASREngine
    from app.services.multimodal_fusion import MultimodalFusionScorer

    sr = 16000
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False)
    # Male (105 Hz) and Female (225 Hz) both modulated by +/- 2.5 semitones
    male_f0 = 105.0 * (2.0 ** ((2.5 * np.sin(2 * np.pi * 2.2 * t)) / 12.0))
    female_f0 = 225.0 * (2.0 ** ((2.5 * np.sin(2 * np.pi * 2.2 * t)) / 12.0))
    male_pcm = (0.3 * np.sin(2 * np.pi * np.cumsum(male_f0) / sr) * 32767).astype(np.int16)
    female_pcm = (0.3 * np.sin(2 * np.pi * np.cumsum(female_f0) / sr) * 32767).astype(np.int16)

    dsp = AudioProsodyAnalyzer(sample_rate=sr)
    m_res = dsp.analyze(male_pcm)
    f_res = dsp.analyze(female_pcm)
    assert "MONOTONE_VOICE" not in m_res.alerts
    assert "MONOTONE_VOICE" not in f_res.alerts
    assert abs(m_res.f0_semitone_std - f_res.f0_semitone_std) < 0.40

    # Dramatic pause: 6 words over 5.0s (72 WPM raw) with 50% pause -> 144 articulation WPM -> NOT slow
    asr = StreamingASREngine(model_size="tiny", language="vi")
    a_res = asr.analyze_text("Hệ thống đạt kết quả rất tốt", duration_sec=5.0, pause_ratio=0.50)
    assert a_res.articulation_wpm > 130.0
    assert "SPEAKING_TOO_SLOW" not in a_res.alerts

    scorer = MultimodalFusionScorer()
    eng, low, high, _ = scorer.predict_with_uncertainty(0.85, 130.0, 0, "AUDIENCE_CENTER", 0.75, "GOOD_ELABORATION")
    assert low < eng < high
    contrib = scorer.explain_channel_contributions(0.85, 130.0, 0, "AUDIENCE_CENTER", 0.75, "GOOD_ELABORATION")
    assert len(contrib) == 6
