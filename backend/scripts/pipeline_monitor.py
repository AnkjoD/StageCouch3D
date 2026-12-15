"""StageCoach 3D — Interactive Real-Data Pipeline & Code Observatory (Streamlit).

Lets the user:
1. Test the FULL pipeline with their OWN real inputs (PDF report, PDF slides,
   live microphone recording via st.audio_input or uploaded .wav, and live Q&A answer).
2. Inspect the exact call-chain (preprocessing -> helper functions -> main function)
   and live Python source code (via inspect.getsource) at every stage.
3. Run standalone stage tests for Graph Nodes, Audio DSP + RVC v2 Voice, A/B Benchmarks, and Pytest.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
import inspect
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import wave

os.environ.setdefault("HF_HUB_OFFLINE", "1")

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import numpy as np
import pandas as pd
import streamlit as st

from app.services.asr_engine import StreamingASREngine
from app.services.audio_dsp import AudioProsodyAnalyzer
from app.services.content_critic import (
    BUZZWORD_PATTERNS,
    CLAIM_PATTERNS,
    EVIDENCE_PATTERNS,
    ContentSubstanceCritic,
)
from app.services.rvc_engine import LocalRVCEngine, scan_local_rvc_models
from app.services.slide_alignment import SlideDeckService
from app.services.slide_vlm import SlideVisualAnalyzer
from app.services.text_preprocessor import clean_academic_text, clean_for_embedding
from app.services.tts_service import (
    EDGE_PERSONA_PROFILES,
    _generate_base_tts_mp3,
    get_voice_config,
    synthesize_speech_with_meta,
)

HISTORY_PATH = BACKEND_DIR / "data" / "upgrade_history.jsonl"


st.set_page_config(
    page_title="StageCoach 3D — Pipeline & Code Observatory",
    page_icon="🎭",
    layout="wide",
)


@st.cache_resource
def get_critic() -> ContentSubstanceCritic:
    return ContentSubstanceCritic()


@st.cache_resource
def get_asr() -> StreamingASREngine:
    return StreamingASREngine(model_size="tiny", language="vi")


def show_code_chain(title: str, call_chain: list[str], callables: list[tuple[str, object]]) -> None:
    """Render the exact function call chain and live Python source via inspect.getsource."""
    with st.expander(f"📜 {title} — Chuỗi hàm & Code thật đang chạy"):
        st.markdown("**Chuỗi thực thi (Tiền xử lý → Hàm phụ → Hàm chính):**")
        st.code("  →  ".join(call_chain), language="text")
        for label, fn in callables:
            try:
                src_file = inspect.getsourcefile(fn) or ""
                _, start_line = inspect.getsourcelines(fn)
                src = inspect.getsource(fn)
                rel = Path(src_file).name if src_file else "unknown"
                st.caption(f"**`{label}`** (`{rel}:{start_line}`)")
                st.code(src, language="python")
            except Exception as exc:
                st.warning(f"Không đọc được source của `{label}`: {exc}")


def decode_wav_bytes_to_16k_mono(wav_bytes: bytes) -> tuple[np.ndarray, float]:
    """Decode WAV bytes to 16kHz mono int16 PCM and duration_sec."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        arr = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 128.0 - 1.0

    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1)

    duration_sec = len(arr) / float(max(sr, 1))
    if sr != 16000 and len(arr) > 0:
        new_len = int(round(len(arr) * (16000.0 / sr)))
        arr = np.interp(
            np.linspace(0, len(arr) - 1, new_len),
            np.arange(len(arr)),
            arr,
        )
    pcm16 = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
    return pcm16, duration_sec


def legacy_evaluate_defense_answer(answer_text: str) -> tuple[float, bool, str]:
    """Exact pre-Upgrade-1 heuristic (for Before vs. After comparison)."""
    low = answer_text.lower().strip()
    has_evidence = any(re.search(p, low, re.UNICODE) for p in EVIDENCE_PATTERNS)
    word_count = len(low.split())
    if word_count < 6:
        return 35.0, has_evidence, "Quá ngắn (<6 từ)"
    if has_evidence and word_count >= 14:
        return 88.0, has_evidence, "Cũ: >=14 từ + regex số/đơn vị -> auto 88!"
    if word_count >= 12:
        return 68.0, has_evidence, "Cũ: >=12 từ, thiếu số liệu -> 68"
    return 52.0, has_evidence, "Cũ: chung chung -> 52"


PRESETS = {
    "1. Lạc đề có % giả (Bún bò Gò Vấp)": {
        "report": [
            "Mô hình nhận diện giọng nói đạt độ chính xác 84.5% trên tập 2,400 mẫu thử nghiệm.",
            "Độ trễ suy luận trung bình là 18ms trên GPU và chi phí vận hành thực tế thấp.",
        ],
        "transcript": (
            "Hệ thống của chúng em đạt độ chính xác 84.5% trên tập 2,400 mẫu với độ trễ 18ms "
            "khi triển khai thực tế."
        ),
        "answer": "Hôm nay trời mưa to quá nên em đi ăn 15% tô bún bò ở quận Gò Vấp rất ngon.",
    },
    "2. Trả lời chuẩn + Dẫn chứng thực nghiệm": {
        "report": [
            "Mô hình nhận diện giọng nói đạt độ chính xác 84.5% trên tập 2,400 mẫu thử nghiệm.",
            "Độ trễ suy luận trung bình là 18ms trên GPU và chi phí vận hành thực tế thấp.",
        ],
        "transcript": (
            "Hệ thống của chúng em đạt độ chính xác 84.5% trên tập 2,400 mẫu với độ trễ 18ms "
            "khi triển khai thực tế."
        ),
        "answer": (
            "Phương pháp dùng cơ chế trích xuất đặc trưng đa tầng giúp đạt 84.5% trên tập 2,400 mẫu "
            "và độ trễ 18ms theo thực nghiệm trong báo cáo."
        ),
    },
    "3. Mâu thuẫn ngữ nghĩa không cần số (Chậm vs Cực mượt)": {
        "report": [
            "Hệ thống chạy rất chậm và còn hạn chế khi mất kết nối mạng.",
            "Tập dữ liệu thử nghiệm gồm 2,400 mẫu thu thập thực tế.",
        ],
        "transcript": "Hệ thống của nhóm chạy cực mượt và ổn định trong mọi điều kiện mất kết nối mạng.",
        "answer": "Dạ hệ thống chạy hoàn toàn ổn định không có lỗi gì khi mất mạng ạ.",
    },
    "4. Mâu thuẫn số liệu (Nói 96% vs Báo cáo 84.5%)": {
        "report": [
            "Độ chính xác của mô hình đạt 84.5% trên tập 2,400 mẫu tại Bảng 3.",
            "Giải pháp hướng tới triển khai cục bộ không cần GPU đắt tiền.",
        ],
        "transcript": "Mô hình của em đạt độ chính xác tới 96% trên tập dữ liệu thực nghiệm.",
        "answer": "Dạ em xin đính chính lại là 84.5% trên tập 2,400 mẫu theo bảng 3 trong báo cáo.",
    },
}

GRAPH_BENCHMARK_CASES = [
    {
        "name": "Supported Claim (Claim + Evidence)",
        "report": ["Độ chính xác của mô hình đạt 84.5% trên tập 2,400 mẫu."],
        "transcript": "Hệ thống đạt hiệu quả rất cao. Thực nghiệm trên tập dữ liệu 2,400 mẫu cho thấy độ chính xác 84.5%.",
        "expected_nodes": {"CLAIM", "EVIDENCE"},
        "expected_edges": {"SUPPORTS"},
    },
    {
        "name": "Unsupported Claim -> GAP",
        "report": ["Độ chính xác của mô hình đạt 84.5% trên tập 2,400 mẫu."],
        "transcript": "Giải pháp của nhóm tối ưu vượt trội và hoàn toàn tự động cho mọi doanh nghiệp.",
        "expected_nodes": {"CLAIM", "GAP"},
        "expected_edges": {"MISSING_EVIDENCE"},
    },
    {
        "name": "Numeric Contradiction -> CONTRADICTS",
        "report": ["Độ chính xác của mô hình đạt 84.5% trên tập 2,400 mẫu."],
        "transcript": "Hệ thống đạt độ chính xác vượt trội lên tới 96% trên tập dữ liệu thực tế.",
        "expected_nodes": {"CONTRADICTION"},
        "expected_edges": {"CONTRADICTS"},
    },
    {
        "name": "Semantic Contradiction (No Numbers) -> CONTRADICTS",
        "report": ["Hệ thống chạy rất chậm và còn hạn chế khi mất kết nối mạng."],
        "transcript": "Hệ thống của nhóm chạy cực mượt và ổn định trong mọi điều kiện mất kết nối mạng.",
        "expected_nodes": {"CONTRADICTION"},
        "expected_edges": {"CONTRADICTS"},
    },
    {
        "name": "Buzzword Fluff -> FLUFF",
        "report": ["Độ chính xác của mô hình đạt 84.5% trên tập 2,400 mẫu."],
        "transcript": "Chúng em ứng dụng AI, blockchain, metaverse và cloud big data thế hệ mới.",
        "expected_nodes": {"FLUFF"},
        "expected_edges": set(),
    },
]


def inspect_sentence_classification(critic: ContentSubstanceCritic, sent: str) -> dict:
    low = sent.lower()
    ev_hits = [p for p in EVIDENCE_PATTERNS if re.search(p, low, re.UNICODE)]
    cl_hits = [p for p in CLAIM_PATTERNS if re.search(p, low, re.UNICODE)]
    bz_hits = sum(len(re.findall(p, low, re.UNICODE)) for p in BUZZWORD_PATTERNS)
    label = critic._classify_sentence(sent)
    closest = critic._find_closest_report_sentence(sent)
    contradiction = critic._find_contradiction(sent)
    return {
        "Câu nói": sent,
        "Nhãn": label,
        "Regex Evidence": len(ev_hits),
        "Regex Claim": len(cl_hits),
        "Buzzword": bz_hits,
        "Câu khớp nhất (Report)": closest[0] if closest else "—",
        "RAG Sim": round(closest[1], 3) if closest else 0.0,
        "Pol (Nói / Báo cáo)": f"{critic._polarity_score(sent)} / {critic._polarity_score(closest[0])}" if closest else "—",
        "Mâu thuẫn": contradiction[0] if contradiction else "Không",
    }


def build_graphviz_dot(nodes, edges) -> str:
    colors = {
        "CLAIM": ("#1e3a8a", "#93c5fd"),
        "EVIDENCE": ("#14532d", "#86efac"),
        "CONTRADICTION": ("#7f1d1d", "#fca5a5"),
        "GAP": ("#78350f", "#fcd34d"),
        "FLUFF": ("#374151", "#d1d5db"),
    }
    lines = [
        "digraph G {",
        "  rankdir=LR;",
        '  bgcolor="transparent";',
        '  node [shape=box, style="rounded,filled", fontname="Arial", fontsize=11, fontcolor="white"];',
        '  edge [fontname="Arial", fontsize=10, color="#d4af37", fontcolor="#f3e5ab"];',
    ]
    for n in nodes:
        fill, border = colors.get(n.node_type, ("#1f2937", "#9ca3af"))
        safe_lbl = n.label.replace('"', "'")
        lines.append(f'  "{n.id}" [label="[{n.node_type}]\\n{safe_lbl}", fillcolor="{fill}", color="{border}"];')
    for e in edges:
        lines.append(f'  "{e.source}" -> "{e.target}" [label="{e.relation}"];')
    lines.append("}")
    return "\n".join(lines)


def pcm_to_wav_bytes(pcm: np.ndarray, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.astype(np.int16).tobytes())
    return buf.getvalue()


def synthesize_test_pcm(kind: str, sr: int = 16000, duration_sec: float = 2.4) -> np.ndarray:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    if kind == "monotone":
        sig = 0.35 * np.sin(2 * np.pi * 140.0 * t)
    else:
        f0 = 170.0 + 55.0 * np.sin(2 * np.pi * 2.2 * t)
        phase = 2 * np.pi * np.cumsum(f0) / sr
        env = np.where((t % 0.8) < 0.65, 1.0, 0.02)
        sig = 0.40 * env * np.sin(phase)
    return (sig * 32767).astype(np.int16)


def append_history(entry: dict) -> None:
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(HISTORY_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def load_history() -> list[dict]:
    if not HISTORY_PATH.exists():
        return []
    rows = []
    for line in HISTORY_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


st.title("🎭 StageCoach 3D — Interactive Pipeline & Code Observatory")
st.caption(
    "Tự test bằng file PDF / Micro / File ghi âm thật của chính bạn — xem từng hàm tiền xử lý → hàm phụ → hàm chính "
    "và đọc trực tiếp source code Python đang chạy ở mỗi bước."
)

critic = get_critic()
embedder_loaded = SlideDeckService._get_embedder() is not None

with st.sidebar:
    st.header("⚙️ Trạng thái Model Thực Tế")
    st.success("MiniLM-L12-v2: Đã tải (Offline)" if embedder_loaded else "MiniLM: Fallback TF-IDF")
    st.info(f"NLI CrossEncoder: {'Bật' if os.getenv('STAGECOACH_ENABLE_NLI') == '1' else 'Tắt (dùng Polarity + RAG)'}")
    ollama_model = os.getenv("STAGECOACH_OLLAMA_MODEL", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if ollama_model:
        st.info(f"LLM Q&A: Ollama ({ollama_model})")
    elif gemini_key:
        st.info("LLM Q&A: Gemini 2.0 Flash")
    else:
        st.info("LLM Q&A: Offline Extractive + MiniLM")

    preset_name = st.selectbox("Kịch bản mẫu (cho Tab 2-5)", list(PRESETS.keys()))
    preset = PRESETS[preset_name]


tab_live, tab_nlp, tab_graph, tab_voice, tab_bench = st.tabs(
    [
        "🚀 1. Tự Test Dữ Liệu Thật (Của Bạn)",
        "🔬 2. Soi Code & Dòng Chảy NLP",
        "🕸️ 3. Test Graph Nodes",
        "🎙️ 4. Test Audio & Voice RVC",
        "📊 5. Benchmark A/B & Pytest",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: REAL USER DATA END-TO-END PLAYGROUND WITH CODE INSPECTION
# ---------------------------------------------------------------------------
with tab_live:
    st.subheader("Test trực tiếp bằng tài liệu PDF, Slide và Giọng nói thật của bạn")
    st.write(
        "Mọi kết quả dưới đây được tính **trực tiếp từ file/giọng nói bạn đưa vào**, "
        "không dùng dữ liệu mẫu ghi sẵn. Bạn có thể bấm **`📜 Xem chuỗi hàm & Code thật`** ở từng bước."
    )

    col_u1, col_u2 = st.columns(2)
    with col_u1:
        up_report = st.file_uploader("📄 1. Upload Báo cáo gốc (report.pdf)", type=["pdf"], key="live_pdf")
        manual_report = st.text_area(
            "Hoặc dán trực tiếp nội dung báo cáo của bạn (nếu chưa có PDF):",
            value="",
            height=100,
            placeholder="Ví dụ: Đề tài xây dựng hệ thống nhận diện... Độ chính xác đạt 89% trên 1,000 mẫu...",
        )
    with col_u2:
        up_slides = st.file_uploader("🖼️ 2. Upload Slide thuyết trình (slides.pdf — tùy chọn)", type=["pdf"], key="live_slides")
        mic_audio = st.audio_input("🎙️ 3A. Thu âm trực tiếp bằng Micro của bạn")
        up_wav = st.file_uploader("🎧 3B. Hoặc Upload file ghi âm (.wav)", type=["wav"], key="live_wav")

    manual_transcript = st.text_area(
        "✍️ Hoặc gõ/chỉnh sửa lời bạn nói (nếu dùng micro/wav, Whisper ASR sẽ tự điền bên dưới):",
        value="",
        height=85,
        placeholder="Nhập câu bạn tự thuyết trình để test ngay cả khi không bật micro...",
    )

    # Step 1: Parse Report
    st.markdown("---")
    st.markdown("### Bước 1 — Tiền xử lý Báo cáo gốc (`load_report_bytes` → `_split_sentences` → `_encode_texts`)")
    live_critic = ContentSubstanceCritic()
    if up_report is not None:
        live_critic.load_report_bytes(up_report.read())
        st.success(f"Đã đọc PDF `{up_report.name}` → tách được **{len(live_critic.report_sentences)}** câu hợp lệ (>= 4 từ).")
    elif manual_report.strip():
        live_critic.set_report_sentences(live_critic._split_sentences(manual_report))
        st.success(f"Đã tách từ text bạn dán → **{len(live_critic.report_sentences)}** câu hợp lệ.")
    else:
        st.info("Chưa có báo cáo của bạn. Hãy upload `report.pdf` hoặc dán vài câu báo cáo ở trên.")

    if live_critic.report_sentences:
        emb_shape = tuple(live_critic.report_embeddings.shape) if live_critic.report_embeddings is not None else "TF-IDF fallback"
        st.write(f"**Embedding Matrix Shape:** `{emb_shape}`")
        st.dataframe(
            pd.DataFrame({"STT": range(1, len(live_critic.report_sentences) + 1), "Câu trong báo cáo": live_critic.report_sentences}),
            width="stretch",
            hide_index=True,
        )

    show_code_chain(
        "Bước 1: Tiền xử lý PDF & Vector hóa Báo cáo",
        [
            "load_report_bytes(pdf_bytes) [fitz]",
            "clean_academic_text(full_text) -> clean_for_embedding()",
            "_split_sentences(full_text)",
            "set_report_sentences(sentences)",
            "_encode_texts(sentences) [MiniLM-L12-v2, max_seq_length=256]",
        ],
        [
            ("text_preprocessor.clean_academic_text", clean_academic_text),
            ("text_preprocessor.clean_for_embedding", clean_for_embedding),
            ("ContentSubstanceCritic.load_report_bytes", ContentSubstanceCritic.load_report_bytes),
            ("ContentSubstanceCritic._split_sentences", ContentSubstanceCritic._split_sentences),
            ("ContentSubstanceCritic.set_report_sentences", ContentSubstanceCritic.set_report_sentences),
            ("ContentSubstanceCritic._encode_texts", ContentSubstanceCritic._encode_texts),
        ],
    )

    # Step 2: Audio -> ASR + DSP
    st.markdown("### Bước 2 — Xử lý Giọng nói thật (`ASR Whisper` + `AudioProsodyAnalyzer`) & Slide Alignment")
    audio_source = mic_audio if mic_audio is not None else up_wav
    spoken_text = manual_transcript.strip()
    duration_sec = max(10.0, len(spoken_text.split()) / 2.2) if spoken_text else 15.0

    if audio_source is not None:
        raw_wav = audio_source.getvalue()
        pcm16, dur = decode_wav_bytes_to_16k_mono(raw_wav)
        duration_sec = max(dur, 0.5)
        asr = get_asr()
        dsp = AudioProsodyAnalyzer(sample_rate=16000)
        with st.spinner("Đang chạy Faster-Whisper ASR & Audio DSP trên giọng nói thật của bạn..."):
            asr_res = asr.transcribe_chunk(pcm16, duration_sec)
            prosody_res = dsp.analyze(pcm16)

        c_a1, c_a2, c_a3, c_a4, c_a5 = st.columns(5)
        c_a1.metric("Thời lượng", f"{duration_sec:.1f}s")
        c_a2.metric("Tốc độ nói (WPM)", f"{asr_res.wpm:.0f}")
        c_a3.metric("F0 Mean / Std (Hz)", f"{prosody_res.f0_mean_hz:.0f} / {prosody_res.f0_std_hz:.1f}")
        c_a4.metric("Biểu cảm giọng", f"{prosody_res.pitch_expressiveness:.2f}")
        c_a5.metric("Từ đệm (Fillers)", f"{asr_res.filler_count}")

        st.write(f"**Transcript Faster-Whisper gỡ băng được:** `{asr_res.text or '(Không nghe rõ tiếng nói)'}`")
        if asr_res.alerts or prosody_res.alerts:
            st.warning(f"Cảnh báo Audio/ASR: {asr_res.alerts + prosody_res.alerts}")
        if not spoken_text and asr_res.text:
            spoken_text = asr_res.text

    show_code_chain(
        "Bước 2: Giải mã Audio → ASR Whisper & Phân tích Cao độ F0",
        [
            "decode_wav_bytes_to_16k_mono(wav)",
            "StreamingASREngine.transcribe_chunk(pcm)",
            "AudioProsodyAnalyzer.analyze(pcm)",
        ],
        [
            ("StreamingASREngine.transcribe_chunk", StreamingASREngine.transcribe_chunk),
            ("AudioProsodyAnalyzer.analyze", AudioProsodyAnalyzer.analyze),
        ],
    )

    if up_slides is not None and spoken_text:
        deck = SlideDeckService()
        warnings = deck.load_pdf_bytes(up_slides.read())
        align = deck.evaluate_alignment(spoken_text, 0)
        full_slide_eval = deck.evaluate_full_talk_against_slides(spoken_text)
        mismatch_note = f" (⚠️ Lệch slide: đang nói giống Slide #{align.best_matching_slide + 1})" if align.slide_mismatch else ""
        st.info(
            f"**Slide Alignment (`{up_slides.name}`, {len(deck.slides)} trang):** "
            f"Trạng thái `{align.status}`, Slide `#{align.slide_idx + 1}`{mismatch_note}, "
            f"Độ phủ Slide = `{int(full_slide_eval['slide_coverage_ratio'] * 100)}%`"
        )
        if full_slide_eval["sentences"]:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Câu nói": r["sentence"],
                            "Slide khớp nhất": f"Slide #{r['best_slide_idx'] + 1}",
                            "Sim": r["best_sim"],
                            "ROUGE-L": r["rouge_l"],
                            "Trạng thái": r["status"],
                        }
                        for r in full_slide_eval["sentences"]
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        if warnings:
            st.warning("Cảnh báo mật độ chữ Slide: " + " | ".join(warnings))
        vlm_rows = [
            {
                "Trang": f"Slide #{s.index + 1}",
                "Loại trực quan": s.visual.visual_type if s.visual else "—",
                "Ảnh": s.visual.image_count if s.visual else 0,
                "Bảng": s.visual.table_count if s.visual else 0,
                "Nét vẽ": s.visual.drawing_count if s.visual else 0,
                "Khoảng trắng": f"{int(s.visual.whitespace_ratio * 100)}%" if s.visual else "—",
                "Backend VLM": s.visual.vlm_backend if s.visual else "—",
                "Mô tả VLM": s.visual.visual_caption if s.visual else "—",
            }
            for s in deck.slides
        ]
        st.dataframe(pd.DataFrame(vlm_rows), width="stretch", hide_index=True)
        if deck.slides:
            prev_cols = st.columns(min(3, len(deck.slides)))
            for idx, col in enumerate(prev_cols):
                col.image(deck.slides[idx].png_bytes, caption=f"Slide #{idx + 1} ({deck.slides[idx].visual.visual_type if deck.slides[idx].visual else ''})", width="stretch")

    # Step 3: Critic + Graph + Q&A
    st.markdown("### Bước 3 — Phân tích Lập luận, Độ phủ Báo cáo, Graph & Tự Trả Lời Hội Đồng")
    if spoken_text:
        live_analysis = live_critic.analyze(spoken_text, duration_sec=duration_sec)
        l1, l2, l3, l4, l5 = st.columns(5)
        l1.metric("Content Score", f"{live_analysis.content_score}/100")
        l2.metric("Độ phủ Báo cáo", f"{int(live_analysis.report_coverage_ratio * 100)}%")
        l3.metric("Claims / Evidence", f"{live_analysis.claim_count} / {live_analysis.evidence_count}")
        l4.metric("Mâu thuẫn", live_analysis.contradiction_count)
        l5.metric("Graph Nodes / Edges", f"{len(live_analysis.graph.nodes)} / {len(live_analysis.graph.edges)}")
        if live_analysis.missing_report_points:
            st.warning("Ý quan trọng trong báo cáo bị bỏ sót: " + " | ".join(live_analysis.missing_report_points[:3]))
        if live_analysis.content_rubric:
            st.write("**Rubric 4 tiêu chí (0–100):**")
            r_cols = st.columns(4)
            r_cols[0].metric("Sức mạnh dẫn chứng", f"{live_analysis.content_rubric.get('evidence_strength', 0)}/100")
            r_cols[1].metric("Độ phủ báo cáo", f"{live_analysis.content_rubric.get('report_coverage', 0)}/100")
            r_cols[2].metric("Nhất quán số liệu", f"{live_analysis.content_rubric.get('factual_consistency', 0)}/100")
            r_cols[3].metric("Súc tích & Rõ ràng", f"{live_analysis.content_rubric.get('conciseness_clarity', 0)}/100")

        spoken_sents = live_critic._split_sentences(spoken_text)
        if spoken_sents:
            st.dataframe(
                pd.DataFrame([inspect_sentence_classification(live_critic, s) for s in spoken_sents]),
                width="stretch",
                hide_index=True,
            )
        if live_analysis.graph.nodes:
            st.graphviz_chart(build_graphviz_dot(live_analysis.graph.nodes, live_analysis.graph.edges))

        st.write("**3 Câu hỏi Hội đồng sinh ra từ chính bài của bạn:**")
        st.dataframe(
            pd.DataFrame(
                [
                    {"ID": q.question_id, "Giám khảo": q.judge_role, "Mục tiêu": q.target_issue, "Câu hỏi": q.question_text}
                    for q in live_analysis.questions
                ]
            ),
            width="stretch",
            hide_index=True,
        )

        pick_q_id = st.selectbox("Chọn câu hỏi bạn muốn trả lời thử:", [q.question_id for q in live_analysis.questions], key="live_qid")
        pick_q = next(q for q in live_analysis.questions if q.question_id == pick_q_id)
        your_ans = st.text_area("Câu trả lời của chính bạn:", key="live_ans", placeholder="Nhập câu trả lời phản biện của bạn...")
        if st.button("🎯 Chấm điểm câu trả lời của tôi", key="live_grade_btn") and your_ans.strip():
            res = live_critic.evaluate_defense_answer(pick_q, your_ans)
            q_sim = live_critic._semantic_similarity(your_ans, pick_q.question_text)
            ref_m = live_critic._find_closest_report_sentence(your_ans)
            ref_s = ref_m[1] if ref_m else 0.0
            st.success(f"**Điểm của bạn: {res.score}/100** | `q_sim={q_sim:.3f}` | `ref_sim={ref_s:.3f}` | Bằng chứng hợp lệ: `{res.has_concrete_evidence}`")
            st.write(f"**Nhận xét Hội đồng ({res.judge_role}):** {res.feedback_text}")
    else:
        st.info("Hãy ghi âm/upload audio hoặc gõ transcript bài nói của bạn ở trên để hệ thống phân tích và hỏi đáp.")

    show_code_chain(
        "Bước 3: Chuỗi hàm Phân tích Nội dung, Sinh Graph & Chấm điểm Hỏi đáp",
        [
            "analyze(full_transcript)",
            "_classify_sentence(sent)",
            "_find_contradiction(sent) -> _find_closest_report_sentence() + _check_semantic_contradiction()",
            "_build_questions()",
            "evaluate_defense_answer(question, answer_text)",
        ],
        [
            ("SlideVisualAnalyzer.analyze_slide", SlideVisualAnalyzer.analyze_slide),
            ("SlideDeckService.evaluate_alignment", SlideDeckService.evaluate_alignment),
            ("SlideDeckService.evaluate_full_talk_against_slides", SlideDeckService.evaluate_full_talk_against_slides),
            ("ContentSubstanceCritic._classify_sentence", ContentSubstanceCritic._classify_sentence),
            ("ContentSubstanceCritic._compute_report_coverage", ContentSubstanceCritic._compute_report_coverage),
            ("ContentSubstanceCritic._compute_content_rubric", ContentSubstanceCritic._compute_content_rubric),
            ("ContentSubstanceCritic._find_closest_report_sentence", ContentSubstanceCritic._find_closest_report_sentence),
            ("ContentSubstanceCritic._find_contradiction", ContentSubstanceCritic._find_contradiction),
            ("ContentSubstanceCritic._build_questions", ContentSubstanceCritic._build_questions),
            ("ContentSubstanceCritic.evaluate_defense_answer", ContentSubstanceCritic.evaluate_defense_answer),
        ],
    )


# ---------------------------------------------------------------------------
# TAB 2: STEP-BY-STEP NLP FLOW & FULL CODE INSPECTION
# ---------------------------------------------------------------------------
with tab_nlp:
    st.subheader("Soi dữ liệu trung gian & Code thật ở từng tầng xử lý NLP")
    col_in1, col_in2 = st.columns(2)
    with col_in1:
        report_text = st.text_area(
            "📄 Nội dung Báo cáo gốc (mỗi dòng 1 câu)",
            value="\n".join(preset["report"]),
            height=120,
        )
    with col_in2:
        transcript_text = st.text_area(
            "🎤 Transcript bài thuyết trình",
            value=preset["transcript"],
            height=120,
        )

    answer_text = st.text_input("💬 Câu trả lời phản biện", value=preset["answer"])

    report_sents = [line.strip() for line in report_text.splitlines() if line.strip()]
    critic.set_report_sentences(report_sents)
    t0 = time.perf_counter()
    analysis = critic.analyze(transcript_text, duration_sec=30.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Content Score", f"{analysis.content_score}/100")
    m2.metric("Độ phủ Báo cáo", f"{int(analysis.report_coverage_ratio * 100)}%")
    m3.metric("Claims / Evidence", f"{analysis.claim_count} / {analysis.evidence_count}")
    m4.metric("Mâu thuẫn", analysis.contradiction_count)
    m5.metric("Nodes / Edges", f"{len(analysis.graph.nodes)} / {len(analysis.graph.edges)}")
    m6.metric("Thời gian xử lý", f"{elapsed_ms:.1f} ms")
    if analysis.missing_report_points:
        st.warning("Ý trong báo cáo chưa được nhắc tới: " + " | ".join(analysis.missing_report_points[:3]))

    spoken_sents = critic._split_sentences(transcript_text)
    if spoken_sents:
        st.dataframe(pd.DataFrame([inspect_sentence_classification(critic, s) for s in spoken_sents]), width="stretch", hide_index=True)

    selected_qid = st.selectbox("Chọn câu hỏi để chấm thử:", [q.question_id for q in analysis.questions])
    selected_q = next(q for q in analysis.questions if q.question_id == selected_qid)

    old_s, old_ev, old_note = legacy_evaluate_defense_answer(answer_text)
    new_res = critic.evaluate_defense_answer(selected_q, answer_text)
    q_sim = critic._semantic_similarity(answer_text, selected_q.question_text)
    ref_match = critic._find_closest_report_sentence(answer_text)
    ref_sent, ref_sim = ref_match if ref_match else ("(Không khớp câu nào >= 0.32)", 0.0)
    conflict = critic._check_semantic_contradiction(answer_text, ref_sent) if ref_match else None

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Điểm CŨ", f"{old_s}/100")
    c2.metric("Điểm MỚI", f"{new_res.score}/100", delta=f"{new_res.score - old_s:+.1f}")
    c3.metric("q_sim (Bám câu hỏi)", f"{q_sim:.3f}", delta="Ngưỡng >= 0.24")
    c4.metric("ref_sim (Bám báo cáo)", f"{ref_sim:.3f}", delta="Ngưỡng >= 0.28")

    st.json(
        {
            "word_count": len(answer_text.split()),
            "regex_has_evidence_raw": old_ev,
            "final_has_concrete_evidence": new_res.has_concrete_evidence,
            "closest_report_sentence": ref_sent,
            "contradiction_with_report": conflict,
            "feedback_text": new_res.feedback_text,
        }
    )

    show_code_chain(
        "Toàn bộ hàm phụ & hàm chính của ContentSubstanceCritic",
        [
            "_split_sentences()",
            "_classify_sentence()",
            "_polarity_score()",
            "_check_semantic_contradiction()",
            "_pick_salient_context_sentence()",
            "_semantic_similarity()",
        ],
        [
            ("ContentSubstanceCritic._polarity_score", ContentSubstanceCritic._polarity_score),
            ("ContentSubstanceCritic._check_semantic_contradiction", ContentSubstanceCritic._check_semantic_contradiction),
            ("ContentSubstanceCritic._pick_salient_context_sentence", ContentSubstanceCritic._pick_salient_context_sentence),
            ("ContentSubstanceCritic._semantic_similarity", ContentSubstanceCritic._semantic_similarity),
        ],
    )


# ---------------------------------------------------------------------------
# TAB 3: GRAPH NODES & EDGES BENCHMARK + VISUALIZER
# ---------------------------------------------------------------------------
with tab_graph:
    st.subheader("Kiểm chứng hiệu quả Claim-Evidence Graph (Nodes & Edges)")
    gb_rows = []
    passed_cases = 0
    for case in GRAPH_BENCHMARK_CASES:
        c = ContentSubstanceCritic()
        c.set_report_sentences(case["report"])
        res = c.analyze(case["transcript"], duration_sec=30.0)
        got_nodes = {n.node_type for n in res.graph.nodes}
        got_edges = {e.relation for e in res.graph.edges}
        ok = case["expected_nodes"].issubset(got_nodes) and case["expected_edges"].issubset(got_edges)
        if ok:
            passed_cases += 1
        gb_rows.append(
            {
                "Kịch bản kiểm thử": case["name"],
                "Node kỳ vọng": ", ".join(sorted(case["expected_nodes"])),
                "Node sinh ra": ", ".join(sorted(got_nodes)) or "—",
                "Edge kỳ vọng": ", ".join(sorted(case["expected_edges"])) or "—",
                "Edge sinh ra": ", ".join(sorted(got_edges)) or "—",
                "Kết quả": "✅ ĐẠT" if ok else "❌ LỆCH",
            }
        )

    g1, g2, g3 = st.columns(3)
    g1.metric("Độ chính xác Graph Benchmark", f"{passed_cases}/{len(GRAPH_BENCHMARK_CASES)} ({int(passed_cases/len(GRAPH_BENCHMARK_CASES)*100)}%)")
    g2.metric("Tổng kịch bản đạt Node & Edge", f"{passed_cases}")
    g3.metric("Kịch bản sai lệch", f"{len(GRAPH_BENCHMARK_CASES) - passed_cases}")
    st.dataframe(pd.DataFrame(gb_rows), width="stretch", hide_index=True)

    st.divider()
    gc1, gc2 = st.columns(2)
    with gc1:
        g_report = st.text_area("Báo cáo gốc (Graph Test)", value="\n".join(preset["report"]), height=100, key="g_rep")
    with gc2:
        g_spoken = st.text_area("Bài nói (Graph Test)", value=preset["transcript"], height=100, key="g_spk")

    critic.set_report_sentences([l.strip() for l in g_report.splitlines() if l.strip()])
    g_res = critic.analyze(g_spoken, duration_sec=30.0)
    if g_res.graph.nodes:
        st.graphviz_chart(build_graphviz_dot(g_res.graph.nodes, g_res.graph.edges))
        n_col, e_col = st.columns(2)
        with n_col:
            st.dataframe(pd.DataFrame([n.model_dump() for n in g_res.graph.nodes]), width="stretch", hide_index=True)
        with e_col:
            st.dataframe(pd.DataFrame([e.model_dump() for e in g_res.graph.edges]) if g_res.graph.edges else pd.DataFrame(), width="stretch", hide_index=True)

    show_code_chain(
        "Hàm dựng Graph Nodes & Edges (analyze)",
        ["analyze() -> phân loại câu -> tạo GraphNode(CLAIM/EVIDENCE/CONTRADICTION/FLUFF/GAP) & GraphEdge"],
        [("ContentSubstanceCritic.analyze", ContentSubstanceCritic.analyze)],
    )


# ---------------------------------------------------------------------------
# TAB 4: AUDIO DSP & VOICE RVC
# ---------------------------------------------------------------------------
with tab_voice:
    st.subheader("Kiểm chứng Audio DSP (giọng của bạn hoặc mẫu) & RVC v2 Local")
    dsp = AudioProsodyAnalyzer(sample_rate=16000)

    v_mic = st.audio_input("🎙️ Thu âm trực tiếp giọng của bạn để test DSP", key="dsp_mic")
    v_wav = st.file_uploader("Hoặc upload file .wav của bạn để test DSP", type=["wav"], key="dsp_wav")
    user_audio = v_mic if v_mic is not None else v_wav

    mono_pcm = synthesize_test_pcm("monotone")
    expr_pcm = synthesize_test_pcm("expressive")
    dsp_rows = []
    for label, pcm in [("Mẫu 1: Giọng đều đều (Monotone 140Hz)", mono_pcm), ("Mẫu 2: Giọng biểu cảm + ngắt nhịp", expr_pcm)]:
        r = dsp.analyze(pcm)
        dsp_rows.append(
            {
                "Mẫu âm thanh": label,
                "F0 Mean (Hz)": round(r.f0_mean_hz, 1),
                "F0 Std (Hz)": round(r.f0_std_hz, 2),
                "Biểu cảm (0-1)": round(r.pitch_expressiveness, 2),
                "Pause Ratio": round(r.pause_ratio, 2),
                "Cảnh báo DSP": ", ".join(r.alerts) or "Không",
            }
        )
    if user_audio is not None:
        u_pcm, u_dur = decode_wav_bytes_to_16k_mono(user_audio.getvalue())
        ur = dsp.analyze(u_pcm)
        dsp_rows.insert(
            0,
            {
                "Mẫu âm thanh": f"🎤 GIỌNG CỦA BẠN ({u_dur:.1f}s)",
                "F0 Mean (Hz)": round(ur.f0_mean_hz, 1),
                "F0 Std (Hz)": round(ur.f0_std_hz, 2),
                "Biểu cảm (0-1)": round(ur.pitch_expressiveness, 2),
                "Pause Ratio": round(ur.pause_ratio, 2),
                "Cảnh báo DSP": ", ".join(ur.alerts) or "Không",
            },
        )
    st.dataframe(pd.DataFrame(dsp_rows), width="stretch", hide_index=True)

    st.divider()
    rvc_status = scan_local_rvc_models()
    st.dataframe(
        pd.DataFrame(
            [
                {"Nhân vật": k, "Sẵn sàng": "✅" if v.get("available") else "❌", "File .pth": v.get("pth_file") or "—", "File .index": v.get("index_file") or "—"}
                for k, v in rvc_status.items()
            ]
        ),
        width="stretch",
        hide_index=True,
    )

    vc1, vc2, vc3 = st.columns([1, 1, 2])
    with vc1:
        char_key = st.selectbox("Chọn nhân vật RVC", list(rvc_status.keys()), index=1)
    with vc2:
        lang = st.selectbox("Ngôn ngữ", ["vi", "en"], index=0)
    with vc3:
        test_line = st.text_input("Câu nói kiểm tra giọng", value="Trong báo cáo ghi 84.5% nhưng bạn lại trình bày 96%, bạn giải thích thế nào?")

    if st.button("🔊 Chạy Base TTS + RVC v2 & So sánh"):
        prof = EDGE_PERSONA_PROFILES.get(char_key, EDGE_PERSONA_PROFILES["oblivionis"])
        voice, rate, _ = prof.get(lang, prof["vi"])
        cfg = get_voice_config()
        char_prof = cfg.characters.get(char_key)
        f0_up = char_prof.rvc_f0_up_key if char_prof else 2
        idx_rate = char_prof.rvc_index_rate if char_prof else 0.75

        with st.spinner("Đang tổng hợp Edge-TTS và chuyển đổi qua RVC v2..."):
            t_tts0 = time.perf_counter()
            mp3_bytes = asyncio.run(_generate_base_tts_mp3(test_line, voice, rate, ""))
            tts_ms = (time.perf_counter() - t_tts0) * 1000.0
            wav_rvc = None
            rvc_ms = 0.0
            if mp3_bytes:
                t_rvc0 = time.perf_counter()
                wav_rvc = LocalRVCEngine.get().convert_audio_bytes(mp3_bytes, char_key, f0_up, idx_rate)
                rvc_ms = (time.perf_counter() - t_rvc0) * 1000.0

        if mp3_bytes:
            r1, r2 = st.columns(2)
            with r1:
                st.write(f"**1. Giọng gốc Edge-TTS** ({tts_ms:.0f} ms)")
                st.audio(mp3_bytes, format="audio/mp3")
            with r2:
                if wav_rvc:
                    st.write(f"**2. Sau khi qua RVC v2 (`{char_key}`, pitch {f0_up:+d})** ({rvc_ms:.0f} ms)")
                    st.audio(wav_rvc, format="audio/wav")
                else:
                    st.warning("RVC v2 không chuyển đổi được (kiểm tra file .pth hoặc log).")
        else:
            st.error("Không gọi được Edge-TTS (kiểm tra kết nối mạng).")

    st.divider()
    st.markdown("### 🧪 Test ASR Silence Gate & Anti-Hallucination (Chống Whisper bịa chữ khi im lặng)")
    asr_test = get_asr()
    silent_pcm = np.full(16000, 5, dtype=np.int16)
    silent_db = asr_test._rms_db(silent_pcm.astype(np.float32) / 32768.0)
    silent_out = asr_test.transcribe_chunk(silent_pcm, 1.0)
    hallu_out = asr_test.analyze_text("Cảm ơn các bạn đã xem video và hãy đăng ký kênh!", 3.0)
    st.dataframe(
        pd.DataFrame(
            [
                {"Test": "Audio im lặng (amp=5)", "Chi tiết": f"RMS = {silent_db:.1f} dB (< -42 dB)", "Output": repr(silent_out.text), "Kết quả": "✅ Chặn thành công" if silent_out.text == "" else "❌ Lọt"},
                {"Test": "Câu ảo giác Whisper", "Chi tiết": "'Cảm ơn các bạn đã xem...'", "Output": repr(hallu_out.text), "Kết quả": "✅ Chặn thành công" if hallu_out.text == "" else "❌ Lọt"},
            ]
        ),
        width="stretch",
        hide_index=True,
    )

    show_code_chain(
        "Chuỗi hàm Audio DSP, ASR Anti-Hallucination & Voice RVC",
        [
            "StreamingASREngine._rms_db() -> _is_hallucination() -> transcribe_chunk()",
            "AudioProsodyAnalyzer.analyze(pcm)",
            "synthesize_speech_with_meta() -> _generate_base_tts_mp3() -> LocalRVCEngine.convert_audio_bytes()",
        ],
        [
            ("StreamingASREngine._rms_db", StreamingASREngine._rms_db),
            ("StreamingASREngine._is_hallucination", StreamingASREngine._is_hallucination),
            ("AudioProsodyAnalyzer.analyze", AudioProsodyAnalyzer.analyze),
            ("tts_service.synthesize_speech_with_meta", synthesize_speech_with_meta),
            ("LocalRVCEngine.convert_audio_bytes", LocalRVCEngine.convert_audio_bytes),
        ],
    )


# ---------------------------------------------------------------------------
# TAB 5: A/B BENCHMARK + PYTEST + HISTORY
# ---------------------------------------------------------------------------
with tab_bench:
    st.subheader("Benchmark A/B (Trước vs. Sau Nâng cấp 1) & Pytest Runner")
    ab_rows = []
    for name, data in PRESETS.items():
        c = ContentSubstanceCritic()
        c.set_report_sentences(data["report"])
        analysis = c.analyze(data["transcript"], duration_sec=30.0)
        q0 = analysis.questions[0]
        old_score, old_ev, _ = legacy_evaluate_defense_answer(data["answer"])
        new_res = c.evaluate_defense_answer(q0, data["answer"])
        q_sim = c._semantic_similarity(data["answer"], q0.question_text)
        ref_match = c._find_closest_report_sentence(data["answer"])
        ref_sim = ref_match[1] if ref_match else 0.0
        ab_rows.append(
            {
                "Kịch bản": name,
                "Điểm CŨ": old_score,
                "Điểm MỚI (Nâng cấp 1)": new_res.score,
                "Chênh lệch": round(new_res.score - old_score, 1),
                "q_sim": round(q_sim, 3),
                "ref_sim": round(ref_sim, 3),
                "Bằng chứng hợp lệ (MỚI)": "✅" if new_res.has_concrete_evidence else "❌",
                "Nhận xét MỚI": new_res.feedback_text,
            }
        )

    df_ab = pd.DataFrame(ab_rows)
    st.dataframe(df_ab, width="stretch", hide_index=True)
    st.bar_chart(df_ab.set_index("Kịch bản")[["Điểm CŨ", "Điểm MỚI (Nâng cấp 1)"]])

    c_b1, c_b2, c_b3 = st.columns(3)
    with c_b1:
        if st.button("💾 Lưu Snapshot Benchmark vào lịch sử"):
            append_history(
                {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "stage": "Upgrade 1-4 (Full Pipeline)",
                    "offtopic_score": float(df_ab.iloc[0]["Điểm MỚI (Nâng cấp 1)"]),
                    "ontopic_score": float(df_ab.iloc[1]["Điểm MỚI (Nâng cấp 1)"]),
                    "semantic_conflict_score": float(df_ab.iloc[2]["Điểm MỚI (Nâng cấp 1)"]),
                    "correction_score": float(df_ab.iloc[3]["Điểm MỚI (Nâng cấp 1)"]),
                }
            )
            st.success(f"Đã lưu snapshot vào `{HISTORY_PATH}`!")
    with c_b2:
        if st.button("▶️ Chạy Pytest (13 core tests, Offline HF)"):
            with st.spinner("Đang chạy pytest (khoảng 30-50s)..."):
                env = os.environ.copy()
                env["HF_HUB_OFFLINE"] = "1"
                proc = subprocess.run(
                    [sys.executable, "-m", "pytest", "tests/test_pipeline.py", "-k", "not test_rvc_local_strict_load_and_conversion", "-v"],
                    cwd=str(BACKEND_DIR),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
            if proc.returncode == 0:
                st.success("✅ Pytest PASSED (13/13 tests)")
            else:
                st.error(f"❌ Pytest FAILED (exit code {proc.returncode})")
            st.code(proc.stdout + "\n" + proc.stderr, language="text")
    with c_b3:
        if st.button("🏆 Đánh giá Toàn bộ Pipeline (6 Giai đoạn)"):
            from scripts.evaluate_full_pipeline import run_full_pipeline_evaluation

            with st.spinner("Đang chấm độ chính xác cả 6 giai đoạn + MAE vs Human..."):
                eval_res = run_full_pipeline_evaluation()
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Độ chính xác tổng thể", f"{eval_res['overall_accuracy_pct']}%", delta=f"{eval_res['total_passed']}/{eval_res['total_checks']} checks")
            k2.metric("MAE Q&A vs Người chấm", f"{eval_res['qa_mae_vs_human']} điểm")
            k3.metric("Tương quan Pearson r", f"{eval_res['qa_pearson_r']}")
            k4.metric("Tổng thời gian", f"{eval_res['total_latency_ms']:.0f} ms")
            st.dataframe(pd.DataFrame(eval_res["stages"]), width="stretch", hide_index=True)
            st.write("**Chi tiết Chấm Hỏi-Đáp vs. Điểm chuẩn Người chấm:**")
            st.dataframe(pd.DataFrame(eval_res["qa_details"]), width="stretch", hide_index=True)

    st.divider()
    st.subheader("🎓 Teacher-Slide Benchmark (Chỉ cần Slide thật, không cần report.pdf)")
    from scripts.teacher_slide_eval import DEFAULT_REAL_SLIDES, evaluate_slides_with_teacher

    t_col1, t_col2 = st.columns([1.2, 1])
    with t_col1:
        t_upload = st.file_uploader("Upload bất kỳ file slides.pdf nào để Teacher thuyết trình thử", type=["pdf"], key="teacher_pdf")
    with t_col2:
        use_fosdem = st.checkbox("Dùng Slide thật FOSDEM 2025 (fosdem_slides.pdf)", value=DEFAULT_REAL_SLIDES.exists())

    if st.button("🎓 Chạy Teacher-Slide Benchmark"):
        pdf_bytes = t_upload.read() if t_upload is not None else (DEFAULT_REAL_SLIDES.read_bytes() if use_fosdem and DEFAULT_REAL_SLIDES.exists() else None)
        if pdf_bytes is None:
            st.warning("Hãy upload 1 file slides.pdf hoặc tick chọn fosdem_slides.pdf.")
        else:
            with st.spinner("Teacher đang tạo 3 bài thuyết trình (Expert / Parrot / Drift) và chấm ngược lại Slide..."):
                t_res = evaluate_slides_with_teacher(pdf_bytes)
            tk1, tk2, tk3 = st.columns(3)
            tk1.metric("Số trang Slide", t_res["slide_count"])
            tk2.metric("Teacher Backend", t_res["teacher_backend"])
            tk3.metric("Độ chính xác phân biệt", f"{t_res['accuracy_pct']}%", delta=f"{t_res['checks_passed']}/{t_res['checks_total']} checks")
            st.dataframe(pd.DataFrame(t_res["personas"]), width="stretch", hide_index=True)
            with st.expander("📜 Xem 3 Transcript mà Teacher đã sinh ra từ Slide"):
                for p_name, p_txt in t_res["transcripts"].items():
                    st.markdown(f"**{p_name}:**")
                    st.write(p_txt)

    st.divider()
    st.subheader("🎬 Benchmark Talk thật FOSDEM 2025 (Video thật → Whisper ASR → Slide thật + Biểu đồ)")
    if st.button("🎬 Chạy Benchmark Video & Slide thật FOSDEM 2025"):
        from scripts.real_talk_visual_benchmark import run_real_fosdem_benchmark

        with st.spinner("Đang trích xuất âm thanh thật từ fosdem_talk.webm → Whisper ASR → đối chiếu 18 trang slide & vẽ biểu đồ..."):
            r_res = run_real_fosdem_benchmark(max_sec=120.0)
        rs = r_res["real_stats"]
        rk1, rk2, rk3, rk4 = st.columns(4)
        rk1.metric("Số từ Whisper gỡ băng", f"{r_res['word_count']} từ")
        rk2.metric("Good Elaboration", f"{rs['Good (%)']}%")
        rk3.metric("Parrot / Drift", f"{rs['Parrot (%)']}% / {rs['Drift (%)']}%")
        rk4.metric("Slide Coverage", f"{rs['Slide Coverage (%)']}%")
        st.image(r_res["chart_path"], caption="Biểu đồ 4 góc nhìn: Real FOSDEM Speaker vs. Teacher Personas & 6-Stage Pipeline", width="stretch")
        with st.expander("📜 Xem Transcript thật từ Video FOSDEM & Bảng khớp từng câu"):
            st.write(r_res["transcript"])
            st.dataframe(pd.DataFrame(r_res["slide_eval"]["sentences"]), width="stretch", hide_index=True)

    st.divider()
    st.subheader("📚 Benchmark Bộ dữ liệu chuẩn GEM/SciDuet (6 Bài báo ACL + Slide thật)")
    sciduet_chart = BACKEND_DIR / "data" / "sciduet_real_benchmark.png"
    sciduet_json = BACKEND_DIR / "data" / "public_bench" / "sciduet_eval_results.json"
    if sciduet_chart.exists():
        st.image(str(sciduet_chart), caption="Kết quả Benchmark trên 6 bài báo ACL thật (GEM/SciDuet)", width="stretch")
    if sciduet_json.exists():
        s_data = json.loads(sciduet_json.read_text(encoding="utf-8"))
        st.dataframe(pd.DataFrame(s_data.get("paper_results", [])), width="stretch", hide_index=True)
    if st.button("🔄 Chạy lại Benchmark GEM/SciDuet"):
        from scripts.benchmark_sciduet import run_sciduet_benchmark

        with st.spinner("Đang chạy benchmark GEM/SciDuet..."):
            run_sciduet_benchmark()
        st.rerun()

    hist = load_history()
    if hist:
        st.dataframe(pd.DataFrame(hist), width="stretch", hide_index=True)
