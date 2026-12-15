"""Real Public Dataset Benchmark on GEM/SciDuet (ACL Papers + Real Slides, Zero Whisper Noise).

Fetches and caches real ACL papers + slide decks from Hugging Face Datasets Server
(GEM/SciDuet), runs SlideDeckService + ContentSubstanceCritic without ASR noise,
renders a 2x2 visual benchmark chart, and prints quantitative + critical metrics.
"""

from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
import sys
import urllib.request

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from app.services.content_critic import ContentSubstanceCritic
from app.services.slide_alignment import SlideDeckService, SlidePage
from app.services.text_preprocessor import clean_academic_text


CACHE_PATH = BACKEND_DIR / "data" / "public_bench" / "sciduet_sample.json"
RESULTS_PATH = BACKEND_DIR / "data" / "public_bench" / "sciduet_eval_results.json"
CHART_PATH = BACKEND_DIR / "data" / "sciduet_real_benchmark.png"


def _fetch_sciduet_rows(length: int = 80) -> list[dict]:
    if CACHE_PATH.exists():
        data = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        if isinstance(data, list) and len(data) >= 40:
            return data

    url = f"https://datasets-server.huggingface.co/rows?dataset=GEM/SciDuet&config=default&split=test&offset=0&length={length}"
    with urllib.request.urlopen(url, timeout=20.0) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    rows = [item["row"] for item in payload.get("rows", []) if "row" in item]
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


def _group_papers(rows: list[dict], max_papers: int = 6) -> list[dict]:
    grouped: dict[str, dict] = {}
    for r in rows:
        pid = str(r.get("paper_id", "")).strip()
        if not pid:
            continue
        if pid not in grouped:
            raw_abs = r.get("paper_abstract") or ""
            abs_str = " ".join(raw_abs) if isinstance(raw_abs, list) else str(raw_abs)
            raw_pc = r.get("paper_content") or ""
            if isinstance(raw_pc, dict):
                pc_list = raw_pc.get("paper_content_text") or []
                pc_str = " ".join(str(x) for x in pc_list)
            elif isinstance(raw_pc, list):
                pc_str = " ".join(str(x) for x in raw_pc)
            else:
                pc_str = str(raw_pc)
            grouped[pid] = {
                "paper_id": pid,
                "paper_title": str(r.get("paper_title", "")).strip(),
                "paper_abstract": clean_academic_text(abs_str),
                "paper_content": clean_academic_text(pc_str),
                "slides": [],
            }
        s_title = str(r.get("slide_title") or "").strip()
        s_body = " ".join(r.get("slide_content_text") or []) if isinstance(r.get("slide_content_text"), list) else str(r.get("slide_content_text") or "")
        s_text = clean_academic_text(f"{s_title}. {s_body}".strip())
        if len(s_text.split()) >= 5:
            grouped[pid]["slides"].append(s_text)

    valid = [p for p in grouped.values() if len(p["slides"]) >= 4 and len(p["paper_abstract"].split()) >= 30]
    return valid[:max_papers]


def _render_charts(paper_results: list[dict], mode_summary: dict, rubric_avg: dict) -> None:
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

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5), dpi=140)
    pids = [f"P{i+1}" for i in range(len(paper_results))]
    x = np.arange(len(pids))
    w = 0.35

    # 1. Per-paper Content Score: Real Paper vs Cross-Paper Drift
    ax1 = axes[0, 0]
    real_scores = [p["real_content_score"] for p in paper_results]
    drift_scores = [p["drift_content_score"] for p in paper_results]
    ax1.bar(x - w / 2, real_scores, width=w, label="Real Paper Talk", color="#4ade80")
    ax1.bar(x + w / 2, drift_scores, width=w, label="Cross-Paper Drift", color="#f87171")
    ax1.set_xticks(x)
    ax1.set_xticklabels(pids)
    ax1.set_ylim(0, 105)
    ax1.set_title("1. Content Score: Real ACL Paper vs. Cross-Paper Drift", fontweight="bold", color="#f3e5ab")
    ax1.set_ylabel("Content Score (0-100)")
    ax1.legend(fontsize=8.5)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)

    # 2. Slide Alignment Classification (%) across 3 Modes
    ax2 = axes[0, 1]
    modes = ["Real_Elaboration", "Verbatim_Parrot", "Cross_Paper_Drift"]
    xm = np.arange(len(modes))
    wm = 0.25
    ax2.bar(xm - wm, [mode_summary[m]["good"] for m in modes], width=wm, label="Good %", color="#4ade80")
    ax2.bar(xm, [mode_summary[m]["parrot"] for m in modes], width=wm, label="Parrot %", color="#fbbf24")
    ax2.bar(xm + wm, [mode_summary[m]["drift"] for m in modes], width=wm, label="Drift %", color="#f87171")
    ax2.set_xticks(xm)
    ax2.set_xticklabels(["Real Paper", "Verbatim Parrot", "Cross-Paper Drift"], fontsize=9)
    ax2.set_ylim(0, 110)
    ax2.set_title("2. Slide Alignment Classification Across 3 Modes", fontweight="bold", color="#f3e5ab")
    ax2.set_ylabel("Percentage (%)")
    ax2.legend(fontsize=8.5)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)

    # 3. 4-Criteria Rubric Comparison
    ax3 = axes[1, 0]
    r_keys = ["evidence_strength", "report_coverage", "factual_consistency", "conciseness_clarity"]
    r_labels = ["Evidence", "Coverage", "Consistency", "Clarity"]
    xr = np.arange(len(r_keys))
    ax3.bar(xr - w / 2, [rubric_avg["real"][k] for k in r_keys], width=w, label="Real Paper Talk", color="#60a5fa")
    ax3.bar(xr + w / 2, [rubric_avg["drift"][k] for k in r_keys], width=w, label="Cross-Paper Drift", color="#fb923c")
    ax3.set_xticks(xr)
    ax3.set_xticklabels(r_labels, fontsize=9)
    ax3.set_ylim(0, 110)
    ax3.set_title("3. 4-Criteria Rubric: Real Paper vs. Cross-Paper Drift", fontweight="bold", color="#f3e5ab")
    ax3.set_ylabel("Rubric Score (0-100)")
    ax3.legend(fontsize=8.5)
    ax3.grid(True, axis="y", linestyle="--", alpha=0.4)

    # 4. Slide Coverage % & Mean Semantic Sim per Paper
    ax4 = axes[1, 1]
    covs = [p["real_slide_cov_pct"] for p in paper_results]
    sims = [p["real_mean_sim"] * 100.0 for p in paper_results]
    ax4.bar(x - w / 2, covs, width=w, label="Slide Coverage (%)", color="#d4af37")
    ax4.bar(x + w / 2, sims, width=w, label="Mean Semantic Sim (x100)", color="#a78bfa")
    ax4.set_xticks(x)
    ax4.set_xticklabels(pids)
    ax4.set_ylim(0, 105)
    ax4.set_title("4. Real Paper: Slide Coverage & Semantic Similarity", fontweight="bold", color="#f3e5ab")
    ax4.set_ylabel("Percentage / Score")
    ax4.legend(fontsize=8.5)
    ax4.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout(pad=2.0)
    CHART_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_PATH, dpi=140)
    plt.close(fig)


def run_sciduet_benchmark() -> dict:
    rows = _fetch_sciduet_rows(length=80)
    papers = _group_papers(rows, max_papers=6)
    if len(papers) < 2:
        raise RuntimeError(f"Expected >=2 multi-slide papers in SciDuet sample, got {len(papers)}")

    embedder = SlideDeckService._get_embedder()
    paper_results: list[dict] = []
    mode_acc = defaultdict(lambda: {"good": [], "parrot": [], "drift": []})
    rubric_real = defaultdict(list)
    rubric_drift = defaultdict(list)

    for idx, p in enumerate(papers):
        deck = SlideDeckService()
        deck.slides = [
            SlidePage(index=i, text=txt, word_count=len(txt.split()), too_dense=len(txt.split()) > 65, png_bytes=b"")
            for i, txt in enumerate(p["slides"])
        ]
        if embedder is not None:
            deck._slide_embeddings = embedder.encode(p["slides"], normalize_embeddings=True)

        other = papers[(idx + 1) % len(papers)]
        real_talk = p["paper_abstract"]
        parrot_talk = " ".join(p["slides"][:4])
        drift_talk = other["paper_abstract"]

        for mode_key, talk_txt in [
            ("Real_Elaboration", real_talk),
            ("Verbatim_Parrot", parrot_talk),
            ("Cross_Paper_Drift", drift_talk),
        ]:
            ev = deck.evaluate_full_talk_against_slides(talk_txt)
            sents = ev["sentences"]
            n = max(len(sents), 1)
            mode_acc[mode_key]["good"].append(sum(1 for r in sents if r["status"] == "GOOD_ELABORATION") / n * 100.0)
            mode_acc[mode_key]["parrot"].append(sum(1 for r in sents if r["status"] == "PARROT_READING") / n * 100.0)
            mode_acc[mode_key]["drift"].append(sum(1 for r in sents if r["status"] == "OFF_SLIDE_DRIFT") / n * 100.0)

        real_ev = deck.evaluate_full_talk_against_slides(real_talk)
        real_mean_sim = float(np.mean([r["best_sim"] for r in real_ev["sentences"]])) if real_ev["sentences"] else 0.0

        critic = ContentSubstanceCritic()
        # No data leakage: ground-truth report uses paper_content only (excluding paper_abstract)
        rep_sents = critic._split_sentences(p["paper_content"][:3500])[:16]
        if len(rep_sents) < 4:
            rep_sents = critic._split_sentences(p["paper_title"] + ". " + " ".join(p["slides"][:5]))[:14]
        critic.set_report_sentences(rep_sents)
        c_real = critic.analyze(real_talk, duration_sec=60.0)
        shallow_talk = (
            f"Our system addresses {p['paper_title']} with a very good neural framework. "
            "The proposed architecture is optimal, superior, and achieves great improvements across tasks. "
            "Our method is fast, effective, and works well for users in practice."
        )
        c_shallow = critic.analyze(shallow_talk, duration_sec=60.0)
        c_drift = critic.analyze(drift_talk, duration_sec=60.0)

        for k, v in c_real.content_rubric.items():
            rubric_real[k].append(v)
        for k, v in c_drift.content_rubric.items():
            rubric_drift[k].append(v)

        paper_results.append(
            {
                "paper_id": p["paper_id"],
                "title": p["paper_title"][:60],
                "num_slides": len(p["slides"]),
                "real_content_score": c_real.content_score,
                "shallow_content_score": c_shallow.content_score,
                "drift_content_score": c_drift.content_score,
                "real_report_cov_pct": round(c_real.report_coverage_ratio * 100.0, 1),
                "drift_report_cov_pct": round(c_drift.report_coverage_ratio * 100.0, 1),
                "real_slide_cov_pct": round(real_ev["slide_coverage_ratio"] * 100.0, 1),
                "real_mean_sim": round(real_mean_sim, 3),
            }
        )

    mode_summary = {
        m: {k: round(float(np.mean(vals)), 1) for k, vals in d.items()}
        for m, d in mode_acc.items()
    }
    rubric_avg = {
        "real": {k: round(float(np.mean(v)), 1) for k, v in rubric_real.items()},
        "drift": {k: round(float(np.mean(v)), 1) for k, v in rubric_drift.items()},
    }

    _render_charts(paper_results, mode_summary, rubric_avg)

    out = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "cuda_available": torch.cuda.is_available(),
        "papers_evaluated": len(paper_results),
        "paper_results": paper_results,
        "mode_summary": mode_summary,
        "rubric_avg": rubric_avg,
        "chart_path": str(CHART_PATH),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_sciduet_benchmark()
    print(f"DEVICE: {res['device']} (cuda={res['cuda_available']}) | PAPERS: {res['papers_evaluated']}")
    print("MODE SUMMARY:", json.dumps(res["mode_summary"]))
    print("RUBRIC AVG:", json.dumps(res["rubric_avg"]))
    for idx, pr in enumerate(res["paper_results"], 1):
        print(
            f"  P{idx} ({pr['num_slides']} slides) '{pr['title']}': "
            f"RealScore={pr['real_content_score']} | ShallowScore={pr['shallow_content_score']} | DriftScore={pr['drift_content_score']} | "
            f"SlideCov={pr['real_slide_cov_pct']}% | MeanSim={pr['real_mean_sim']}"
        )
    print(f"CHART: {res['chart_path']}")
