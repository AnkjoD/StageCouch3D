"""Real FOSDEM 2025 Talk Visual Benchmark (Real Video Audio -> Whisper ASR -> Real Slides).

Extracts real audio from fosdem_talk.webm, transcribes via Faster-Whisper, aligns
against the 18-page fosdem_slides.pdf, compares against Teacher personas, and renders
a 2x2 visual benchmark chart PNG.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import wave

os.environ.setdefault("HF_HUB_OFFLINE", "1")

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from app.services.asr_engine import StreamingASREngine
from app.services.content_critic import ContentSubstanceCritic
from app.services.slide_alignment import SlideDeckService
from scripts.evaluate_full_pipeline import run_full_pipeline_evaluation
from scripts.teacher_slide_eval import evaluate_slides_with_teacher


REAL_TALK_DIR = BACKEND_DIR / "app" / "sample_data" / "real_talk"
VIDEO_PATH = REAL_TALK_DIR / "fosdem_talk.webm"
SLIDES_PATH = REAL_TALK_DIR / "fosdem_slides.pdf"
TRANSCRIPT_CACHE = REAL_TALK_DIR / "fosdem_transcript.txt"
CHART_OUT = BACKEND_DIR / "data" / "real_fosdem_benchmark_charts.png"


def _find_ffmpeg() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def _extract_real_transcript(max_sec: float = 120.0) -> str:
    if TRANSCRIPT_CACHE.exists():
        cached = TRANSCRIPT_CACHE.read_text(encoding="utf-8").strip()
        if len(cached.split()) >= 20:
            return cached

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Missing real talk video: {VIDEO_PATH}")

    ffmpeg_bin = _find_ffmpeg()
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "fosdem_16k.wav"
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(VIDEO_PATH),
                "-t",
                str(int(max_sec)),
                "-ac",
                "1",
                "-ar",
                "16000",
                "-vn",
                str(wav_path),
            ],
            check=True,
            capture_output=True,
        )
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)

    asr = StreamingASREngine(model_size="tiny", language="en")
    chunk_samples = sr * 15
    parts: list[str] = []
    for start in range(0, len(pcm), chunk_samples):
        chunk = pcm[start : start + chunk_samples]
        dur = len(chunk) / float(sr)
        if dur < 1.0:
            continue
        res = asr.transcribe_chunk(chunk, dur, language="en")
        if res.text:
            parts.append(res.text)

    transcript = " ".join(parts).strip()
    if len(transcript.split()) >= 20:
        TRANSCRIPT_CACHE.write_text(transcript, encoding="utf-8")
    return transcript


def _render_charts(
    slide_eval: dict,
    real_stats: dict,
    teacher_res: dict,
    full_eval: dict,
) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#0f1117",
            "axes.facecolor": "#171b24",
            "axes.edgecolor": "#3b4252",
            "axes.labelcolor": "#e5e9f0",
            "text.color": "#e5e9f0",
            "xtick.color": "#d8dee9",
            "ytick.color": "#d8dee9",
            "grid.color": "#2e3440",
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=140)
    sents = slide_eval["sentences"]
    xs = list(range(1, len(sents) + 1))

    # 1. Real Speaker Timeline: Sentence # vs Matched Slide #
    ax1 = axes[0, 0]
    if sents:
        ys = [r["best_slide_idx"] + 1 for r in sents]
        colors = [
            "#4ade80" if r["status"] == "GOOD_ELABORATION" else ("#fbbf24" if r["status"] == "PARROT_READING" else "#f87171")
            for r in sents
        ]
        ax1.plot(xs, ys, color="#d4af37", linewidth=1.4, alpha=0.7)
        ax1.scatter(xs, ys, c=colors, s=55, zorder=3)
    ax1.set_title("1. Real FOSDEM Speaker: Sentence vs. Matched Slide #", fontweight="bold", color="#f3e5ab")
    ax1.set_xlabel("Spoken Sentence Index")
    ax1.set_ylabel("Matched Slide # (1..18)")
    ax1.grid(True, linestyle="--", alpha=0.4)

    # 2. Semantic Sim vs ROUGE-L per Sentence
    ax2 = axes[0, 1]
    if sents:
        sims = [r["best_sim"] for r in sents]
        rouges = [r["rouge_l"] for r in sents]
        ax2.plot(xs, sims, marker="o", label="Semantic Sim (MiniLM)", color="#60a5fa", linewidth=2)
        ax2.plot(xs, rouges, marker="s", label="ROUGE-L (Verbatim)", color="#fb923c", linewidth=2)
        ax2.axhline(0.72, color="#f87171", linestyle="--", linewidth=1, label="Parrot Threshold (0.72)")
        ax2.axhline(0.30, color="#9ca3af", linestyle=":", linewidth=1, label="Drift Threshold (0.30)")
        ax2.legend(fontsize=8, loc="upper right")
    ax2.set_title("2. Real Speaker: Semantic Sim vs. ROUGE-L", fontweight="bold", color="#f3e5ab")
    ax2.set_xlabel("Spoken Sentence Index")
    ax2.set_ylabel("Score (0.0 - 1.0)")
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, linestyle="--", alpha=0.4)

    # 3. Real Speaker vs Teacher Personas
    ax3 = axes[1, 0]
    personas = [real_stats] + teacher_res["personas"]
    labels = [p["Teacher Persona"].split(" (")[0].replace("Teacher_", "T_") for p in personas]
    good_vals = [p["Good (%)"] for p in personas]
    parrot_vals = [p["Parrot (%)"] for p in personas]
    drift_vals = [p["Drift (%)"] for p in personas]
    x_pos = np.arange(len(labels))
    w = 0.25
    ax3.bar(x_pos - w, good_vals, width=w, label="Good %", color="#4ade80")
    ax3.bar(x_pos, parrot_vals, width=w, label="Parrot %", color="#fbbf24")
    ax3.bar(x_pos + w, drift_vals, width=w, label="Drift %", color="#f87171")
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(labels, fontsize=9)
    ax3.set_ylim(0, 110)
    ax3.set_title("3. Real FOSDEM Speaker vs. Teacher Personas", fontweight="bold", color="#f3e5ab")
    ax3.set_ylabel("Percentage (%)")
    ax3.legend(fontsize=8)
    ax3.grid(True, axis="y", linestyle="--", alpha=0.4)

    # 4. Full 6-Stage Pipeline Accuracy
    ax4 = axes[1, 1]
    st_names = [s["stage"].split(". ")[1][:24] for s in full_eval["stages"]]
    st_accs = [s["accuracy_pct"] for s in full_eval["stages"]]
    y_pos = np.arange(len(st_names))
    bars = ax4.barh(y_pos, st_accs, color="#d4af37", height=0.55)
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(st_names, fontsize=8.5)
    ax4.set_xlim(0, 112)
    ax4.invert_yaxis()
    for bar, val in zip(bars, st_accs):
        ax4.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.5, color="#f3e5ab")
    ax4.set_title(
        f"4. 6-Stage Pipeline Accuracy (Overall: {full_eval['overall_accuracy_pct']}%)",
        fontweight="bold",
        color="#f3e5ab",
    )
    ax4.set_xlabel("Accuracy (%)")
    ax4.grid(True, axis="x", linestyle="--", alpha=0.4)

    fig.tight_layout(pad=2.0)
    CHART_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_OUT, dpi=140)
    plt.close(fig)


def run_real_fosdem_benchmark(max_sec: float = 120.0) -> dict:
    real_transcript = _extract_real_transcript(max_sec=max_sec)
    pdf_bytes = SLIDES_PATH.read_bytes()

    deck = SlideDeckService()
    deck.load_pdf_bytes(pdf_bytes)
    slide_eval = deck.evaluate_full_talk_against_slides(real_transcript)

    ref_sentences = [re.sub(r"\s+", " ", s.text).strip() for s in deck.slides if len(s.text.split()) >= 5]
    critic = ContentSubstanceCritic()
    critic.set_report_sentences(ref_sentences)
    c_res = critic.analyze(real_transcript, duration_sec=max_sec)

    sents = slide_eval["sentences"]
    n_sents = max(len(sents), 1)
    real_stats = {
        "Teacher Persona": "Real_FOSDEM_Speaker",
        "Content Score": c_res.content_score,
        "Slide Coverage (%)": round(slide_eval["slide_coverage_ratio"] * 100.0, 1),
        "Report Coverage (%)": round(c_res.report_coverage_ratio * 100.0, 1),
        "Good (%)": round(sum(1 for r in sents if r["status"] == "GOOD_ELABORATION") / n_sents * 100.0, 1),
        "Parrot (%)": round(sum(1 for r in sents if r["status"] == "PARROT_READING") / n_sents * 100.0, 1),
        "Drift (%)": round(sum(1 for r in sents if r["status"] == "OFF_SLIDE_DRIFT") / n_sents * 100.0, 1),
    }

    teacher_res = evaluate_slides_with_teacher(pdf_bytes)
    full_eval = run_full_pipeline_evaluation()
    _render_charts(slide_eval, real_stats, teacher_res, full_eval)

    return {
        "word_count": len(real_transcript.split()),
        "sentence_count": len(sents),
        "transcript": real_transcript,
        "real_stats": real_stats,
        "slide_eval": slide_eval,
        "teacher_res": teacher_res,
        "full_eval": full_eval,
        "chart_path": str(CHART_OUT),
    }


if __name__ == "__main__":
    out = run_real_fosdem_benchmark(max_sec=120.0)
    rs = out["real_stats"]
    print(f"REAL FOSDEM TRANSCRIPT: {out['word_count']} words, {out['sentence_count']} sentences")
    print(
        f"REAL SPEAKER: Content={rs['Content Score']}, SlideCov={rs['Slide Coverage (%)']}%, "
        f"Good={rs['Good (%)']}%, Parrot={rs['Parrot (%)']}%, Drift={rs['Drift (%)']}%"
    )
    print(f"CHART SAVED: {out['chart_path']}")
