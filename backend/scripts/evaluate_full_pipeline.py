"""Full-Pipeline Quantitative Accuracy Benchmark for StageCoach 3D.

Evaluates all 6 stages (ASR, Slide+VLM, Graph+Coverage, Q&A vs. Human Ground-Truth,
Audio DSP, and Multimodal Fusion) and saves a JSON report to backend/data/pipeline_eval_report.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import fitz
import numpy as np

from app.services.asr_engine import StreamingASREngine
from app.services.audio_dsp import AudioProsodyAnalyzer
from app.services.content_critic import ContentSubstanceCritic
from app.services.multimodal_fusion import MultimodalFusionScorer
from app.services.slide_alignment import SlideDeckService


REPORT_OUT = BACKEND_DIR / "data" / "pipeline_eval_report.json"


def _build_synthetic_slide_pdf() -> bytes:
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text((50, 50), "Ket qua thuc nghiem")
    for i in range(20):
        p1.draw_rect(fitz.Rect(60 + i * 15, 120, 70 + i * 15, 220))

    p2 = doc.new_page()
    p2.insert_text(
        (50, 50),
        "Kien truc mo hinh Transformer huan luyen tren tap du lieu 2,400 mau thu nghiem thuc te.",
    )

    p3 = doc.new_page()
    p3.insert_text(
        (50, 50),
        "Chi phi trien khai thuc te thap va he thong ma hoa bao mat du lieu bang AES-256.",
    )
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def run_full_pipeline_evaluation() -> dict:
    stages: list[dict] = []

    # 1. ASR Silence Gate & Anti-Hallucination
    t0 = time.perf_counter()
    asr = StreamingASREngine(model_size="tiny", language="vi")
    asr_checks = [
        asr.transcribe_chunk(np.zeros(16000, dtype=np.int16), 1.0).text == "",
        asr.transcribe_chunk(np.full(16000, 5, dtype=np.int16), 1.0).text == "",
        asr.analyze_text("Cảm ơn các bạn đã xem video và hãy đăng ký kênh!", 3.0).text == "",
        asr.analyze_text("Thank you for watching and subscribe!", 2.5).text == "",
        len(asr.analyze_text("Hệ thống đạt độ chính xác tám mươi tư phần trăm.", 3.5).text) > 0,
        asr.analyze_text("Mô hình xử lý thời gian thực với độ trễ thấp.", 3.0).wpm > 0.0,
    ]
    asr_passed = sum(1 for x in asr_checks if x)
    stages.append(
        {
            "stage": "1. ASR Silence Gate & Anti-Hallucination",
            "passed": asr_passed,
            "total": len(asr_checks),
            "accuracy_pct": round(asr_passed / len(asr_checks) * 100.0, 1),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
    )

    # 2. Slide-Speech Alignment & VLM Visual Classifier
    t0 = time.perf_counter()
    deck = SlideDeckService()
    deck.load_pdf_bytes(_build_synthetic_slide_pdf())
    parrot_res = deck.evaluate_alignment(
        "Kien truc mo hinh Transformer huan luyen tren tap du lieu 2,400 mau thu nghiem thuc te.",
        current_slide_idx=1,
    )
    drift_res = deck.evaluate_alignment(
        "Hom nay troi mua to qua nen em di an to bun bo o quan Go Vap.",
        current_slide_idx=1,
    )
    mismatch_res = deck.evaluate_alignment(
        "Chi phi trien khai thuc te thap va he thong ma hoa bao mat du lieu bang AES-256.",
        current_slide_idx=0,
    )
    slide_checks = [
        deck.slides[0].visual is not None and deck.slides[0].visual.visual_type == "CHART_OR_DIAGRAM",
        deck.slides[1].visual is not None and deck.slides[1].visual.visual_type in ("TEXT_ONLY", "MINIMAL_TITLE"),
        parrot_res.status == "PARROT_READING",
        drift_res.status == "OFF_SLIDE_DRIFT",
        mismatch_res.slide_mismatch is True and mismatch_res.best_matching_slide == 2,
    ]
    slide_passed = sum(1 for x in slide_checks if x)
    stages.append(
        {
            "stage": "2. Slide Alignment & VLM Visuals",
            "passed": slide_passed,
            "total": len(slide_checks),
            "accuracy_pct": round(slide_passed / len(slide_checks) * 100.0, 1),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
    )

    # 3. Claim-Evidence Graph, Contradiction & Report Coverage
    t0 = time.perf_counter()
    critic = ContentSubstanceCritic()

    critic.set_report_sentences(["Độ chính xác của mô hình đạt 84.5% trên tập 2,400 mẫu."])
    g1 = critic.analyze("Hệ thống đạt hiệu quả rất cao. Thực nghiệm trên tập dữ liệu 2,400 mẫu cho thấy độ chính xác 84.5%.", 30.0)
    g2 = critic.analyze("Giải pháp của nhóm tối ưu vượt trội và hoàn toàn tự động cho mọi doanh nghiệp.", 30.0)
    g3 = critic.analyze("Hệ thống đạt độ chính xác vượt trội lên tới 96% trên tập dữ liệu thực tế.", 30.0)

    critic.set_report_sentences(["Hệ thống chạy rất chậm và còn hạn chế khi mất kết nối mạng."])
    g4 = critic.analyze("Hệ thống của nhóm chạy cực mượt và ổn định trong mọi điều kiện mất kết nối mạng.", 30.0)
    g5 = critic.analyze("Chúng em ứng dụng AI, blockchain, metaverse và cloud big data thế hệ mới.", 30.0)

    critic.set_report_sentences(
        [
            "Mô hình nhận diện đạt độ chính xác 84.5% trên tập dữ liệu 2,400 mẫu.",
            "Độ trễ suy luận trung bình là 18ms khi chạy trên CPU phổ thông.",
            "Hệ thống mã hóa dữ liệu đầu cuối bằng AES-256 để đảm bảo bảo mật.",
            "Chi phí vận hành hàng tháng dưới 20 USD cho quy mô phòng lab.",
        ]
    )
    g6 = critic.analyze("Mô hình nhận diện đạt độ chính xác 84.5% trên tập dữ liệu 2,400 mẫu.", 15.0)

    graph_checks = [
        {"CLAIM", "EVIDENCE"}.issubset({n.node_type for n in g1.graph.nodes}) and "SUPPORTS" in {e.relation for e in g1.graph.edges},
        {"CLAIM", "GAP"}.issubset({n.node_type for n in g2.graph.nodes}) and "MISSING_EVIDENCE" in {e.relation for e in g2.graph.edges},
        "CONTRADICTION" in {n.node_type for n in g3.graph.nodes} and g3.contradiction_count >= 1,
        "CONTRADICTION" in {n.node_type for n in g4.graph.nodes} and g4.contradiction_count >= 1,
        "FLUFF" in {n.node_type for n in g5.graph.nodes},
        g6.report_coverage_ratio < 0.6 and g6.questions[2].target_issue == "OMITTED_REPORT_POINT" and len(g6.content_rubric) == 4,
    ]
    graph_passed = sum(1 for x in graph_checks if x)
    stages.append(
        {
            "stage": "3. Claim-Evidence Graph & Coverage",
            "passed": graph_passed,
            "total": len(graph_checks),
            "accuracy_pct": round(graph_passed / len(graph_checks) * 100.0, 1),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
    )

    # 4. Defense Q&A Grading vs. Human Ground-Truth
    t0 = time.perf_counter()
    critic.set_report_sentences(
        [
            "Mô hình nhận diện giọng nói đạt độ chính xác 84.5% trên tập 2,400 mẫu tại Bảng 3.",
            "Độ trễ suy luận trung bình là 18ms trên GPU và chi phí vận hành thực tế thấp.",
        ]
    )
    qa_analysis = critic.analyze(
        "Hệ thống đạt độ chính xác 84.5% trên tập 2,400 mẫu với độ trễ 18ms.",
        duration_sec=20.0,
    )
    q0 = qa_analysis.questions[0]
    qa_cases = [
        ("Lạc đề có % giả (Bún bò)", "Hôm nay trời mưa to quá nên em đi ăn 15% tô bún bò ở quận Gò Vấp rất ngon.", 20.0),
        ("Quá ngắn (<6 từ)", "Dạ đúng rồi ạ.", 30.0),
        ("Mâu thuẫn với báo cáo", "Dạ độ chính xác đạt 84.5% nhưng thực ra hệ thống rất chậm và thất bại hoàn toàn.", 38.0),
        ("Có liên quan nhưng ngắn", "Phương pháp dùng mạng nơ-ron sâu để xử lý.", 52.0),
        ("Đúng trọng tâm, thiếu số liệu", "Phương pháp của nhóm sử dụng cơ chế trích xuất đặc trưng đa tầng giúp tăng độ chính xác.", 68.0),
        ("Chuẩn + Dẫn chứng thực nghiệm", "Phương pháp dùng cơ chế trích xuất đặc trưng đa tầng giúp đạt 84.5% trên tập 2,400 mẫu và độ trễ 18ms theo bảng 3.", 88.0),
    ]
    qa_rows = []
    human_scores = []
    ai_scores = []
    within_12 = 0
    for label, ans, h_score in qa_cases:
        res = critic.evaluate_defense_answer(q0, ans)
        q_sim = critic._semantic_similarity(ans, q0.question_text)
        ref_m = critic._find_closest_report_sentence(ans)
        ref_sim = ref_m[1] if ref_m else 0.0
        abs_err = abs(res.score - h_score)
        if abs_err <= 12.0:
            within_12 += 1
        human_scores.append(h_score)
        ai_scores.append(res.score)
        qa_rows.append(
            {
                "case": label,
                "human_score": h_score,
                "ai_score": res.score,
                "abs_err": round(abs_err, 1),
                "q_sim": round(q_sim, 3),
                "ref_sim": round(ref_sim, 3),
            }
        )

    mae = round(float(np.mean(np.abs(np.array(ai_scores) - np.array(human_scores)))), 2)
    pearson_r = round(float(np.corrcoef(human_scores, ai_scores)[0, 1]), 3)
    stages.append(
        {
            "stage": "4. Defense Q&A Grading (±12đ vs Human)",
            "passed": within_12,
            "total": len(qa_cases),
            "accuracy_pct": round(within_12 / len(qa_cases) * 100.0, 1),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
    )

    # 5. Audio DSP Prosody
    t0 = time.perf_counter()
    dsp = AudioProsodyAnalyzer(sample_rate=16000)
    sr = 16000
    t_arr = np.linspace(0, 2.0, sr * 2, endpoint=False)
    mono_pcm = (0.35 * np.sin(2 * np.pi * 140.0 * t_arr) * 32767).astype(np.int16)
    f0 = 170.0 + 55.0 * np.sin(2 * np.pi * 2.2 * t_arr)
    expr_pcm = (0.40 * np.where((t_arr % 0.8) < 0.65, 1.0, 0.02) * np.sin(2 * np.pi * np.cumsum(f0) / sr) * 32767).astype(np.int16)
    mono_res = dsp.analyze(mono_pcm)
    expr_res = dsp.analyze(expr_pcm)
    dsp_checks = [
        "MONOTONE_VOICE" in mono_res.alerts,
        "MONOTONE_VOICE" not in expr_res.alerts,
        expr_res.pitch_expressiveness > mono_res.pitch_expressiveness,
    ]
    dsp_passed = sum(1 for x in dsp_checks if x)
    stages.append(
        {
            "stage": "5. Audio DSP Prosody",
            "passed": dsp_passed,
            "total": len(dsp_checks),
            "accuracy_pct": round(dsp_passed / len(dsp_checks) * 100.0, 1),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
    )

    # 6. Multimodal Fusion
    t0 = time.perf_counter()
    fusion = MultimodalFusionScorer()
    high_eng, _ = fusion.score_live_engagement(0.88, 132.0, 0, "AUDIENCE_CENTER", 0.72, "GOOD_ELABORATION")
    low_eng, _ = fusion.score_live_engagement(0.15, 210.0, 4, "LOOKING_DOWN_NOTES", 0.10, "PARROT_READING")
    xai_contrib = fusion.explain_channel_contributions(0.88, 132.0, 0, "AUDIENCE_CENTER", 0.72, "GOOD_ELABORATION")
    fusion_checks = [
        high_eng > low_eng + 0.2,
        len(xai_contrib) == 6,
    ]
    fusion_passed = sum(1 for x in fusion_checks if x)
    stages.append(
        {
            "stage": "6. Multimodal Fusion & XAI",
            "passed": fusion_passed,
            "total": len(fusion_checks),
            "accuracy_pct": round(fusion_passed / len(fusion_checks) * 100.0, 1),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
    )

    total_passed = sum(s["passed"] for s in stages)
    total_checks = sum(s["total"] for s in stages)
    overall_acc = round(total_passed / float(max(total_checks, 1)) * 100.0, 1)
    total_latency_ms = round(sum(s["latency_ms"] for s in stages), 1)

    report = {
        "overall_accuracy_pct": overall_acc,
        "total_passed": total_passed,
        "total_checks": total_checks,
        "qa_mae_vs_human": mae,
        "qa_pearson_r": pearson_r,
        "total_latency_ms": total_latency_ms,
        "stages": stages,
        "qa_details": qa_rows,
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_full_pipeline_evaluation()
    print(f"OVERALL ACCURACY: {res['overall_accuracy_pct']}% ({res['total_passed']}/{res['total_checks']})")
    print(f"Q&A MAE vs Human: {res['qa_mae_vs_human']} | Pearson r: {res['qa_pearson_r']}")
    for st_row in res["stages"]:
        print(f"  - {st_row['stage']}: {st_row['passed']}/{st_row['total']} ({st_row['accuracy_pct']}%) [{st_row['latency_ms']} ms]")
