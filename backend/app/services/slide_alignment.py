"""Slide Deck Parser, Renderer, and Cross-Modal Slide-Speech Alignment."""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Optional
import fitz  # PyMuPDF
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.schemas import AlignmentMetrics, AlignmentStatus
from app.services.slide_vlm import SlideVisualAnalysis, SlideVisualAnalyzer
from app.services.text_preprocessor import clean_academic_text, clean_for_embedding


@dataclass
class SlidePage:
    index: int
    text: str
    word_count: int
    too_dense: bool
    png_bytes: bytes
    visual: Optional[SlideVisualAnalysis] = None


VISUAL_EXPLANATION_CUES = (
    "biểu đồ", "sơ đồ", "kiến trúc", "luồng", "pipeline", "bảng", "trục", "tăng", "giảm",
    "cao hơn", "thấp hơn", "so sánh", "chart", "diagram", "figure", "table", "flow", "architecture", "compared",
)


def _has_visual_cue(text: str) -> bool:
    low = text.lower()
    return any(cue in low for cue in VISUAL_EXPLANATION_CUES)


def _is_visual_heavy_slide(slide: SlidePage) -> bool:
    return bool(
        slide.visual
        and slide.visual.visual_type in ("CHART_OR_DIAGRAM", "IMAGE_HEAVY", "TABLE_SLIDE")
        and slide.word_count < 25
    )


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def _rouge_l_precision(reference_text: str, spoken_text: str) -> float:
    """Compute LCS-based ROUGE-L precision of spoken_text against slide text."""
    ref_tokens = _tokenize(reference_text)
    hyp_tokens = _tokenize(spoken_text)
    if not ref_tokens or not hyp_tokens:
        return 0.0
    m, n = len(ref_tokens), len(hyp_tokens)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            temp = dp[j]
            if ref_tokens[i - 1] == hyp_tokens[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp
    lcs = dp[n]
    return lcs / float(n)


class SlideDeckService:
    """Parses PDF slide decks and evaluates real-time Speech-to-Slide alignment."""

    _shared_embedder = None
    _embedder_attempted = False

    def __init__(self) -> None:
        self.slides: list[SlidePage] = []
        self._slide_embeddings: Optional[np.ndarray] = None
        self._vlm = SlideVisualAnalyzer()

    @classmethod
    def _get_embedder(cls):
        if cls._embedder_attempted:
            return cls._shared_embedder
        cls._embedder_attempted = True
        try:
            from sentence_transformers import SentenceTransformer

            cls._shared_embedder = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
            cls._shared_embedder.max_seq_length = 256
        except Exception:
            cls._shared_embedder = None
        return cls._shared_embedder

    def load_pdf_bytes(self, pdf_bytes: bytes) -> list[str]:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        self.slides = []
        warnings: list[str] = []

        for idx, page in enumerate(doc):
            text = clean_academic_text(page.get_text("text")).strip()
            words = _tokenize(text)
            too_dense = len(words) > 65
            if too_dense:
                warnings.append(f"Slide {idx + 1} có {len(words)} từ (>65 từ) — dễ gây rối mắt khán giả.")
            pix = page.get_pixmap(dpi=150)
            png_bytes = pix.tobytes("png")
            image_count = len(page.get_images())
            drawing_count = len(page.get_drawings())
            try:
                table_count = len(page.find_tables().tables)
            except Exception:
                table_count = 0
            visual = self._vlm.analyze_slide(
                png_bytes,
                text,
                image_count=image_count,
                drawing_count=drawing_count,
                table_count=table_count,
            )
            self.slides.append(
                SlidePage(
                    index=idx,
                    text=text,
                    word_count=len(words),
                    too_dense=too_dense,
                    png_bytes=png_bytes,
                    visual=visual,
                )
            )
        doc.close()

        embedder = self._get_embedder()
        if embedder is not None and self.slides:
            try:
                rich_texts = [
                    f"{clean_for_embedding(s.text)}\n{s.visual.visual_caption}" if s.visual else clean_for_embedding(s.text)
                    for s in self.slides
                ]
                self._slide_embeddings = embedder.encode(rich_texts, normalize_embeddings=True)
            except Exception:
                self._slide_embeddings = None
        return warnings

    def load_pdf_file(self, path: Path) -> list[str]:
        return self.load_pdf_bytes(path.read_bytes())

    def _compute_all_slide_sims(self, spoken_text: str) -> list[float]:
        """Compute semantic similarity between spoken_text and every slide in the deck."""
        if not self.slides:
            return []
        embedder = self._get_embedder()
        if embedder is not None and self._slide_embeddings is not None:
            try:
                q_emb = embedder.encode([clean_for_embedding(spoken_text)], normalize_embeddings=True)
                sims = np.dot(self._slide_embeddings, q_emb[0])
                return [float(np.clip(s, 0.0, 1.0)) for s in sims]
            except Exception:
                pass
        try:
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
            mat = vec.fit_transform([spoken_text] + [s.text for s in self.slides])
            sims = cosine_similarity(mat[0:1], mat[1:])[0]
            return [float(np.clip(s, 0.0, 1.0)) for s in sims]
        except Exception:
            return [0.35 for _ in self.slides]

    def evaluate_alignment(self, spoken_text: str, current_slide_idx: int) -> AlignmentMetrics:
        if not self.slides or current_slide_idx < 0 or current_slide_idx >= len(self.slides):
            return AlignmentMetrics(slide_idx=current_slide_idx, status="NO_SLIDE")

        slide = self.slides[current_slide_idx]
        spoken_tokens = _tokenize(spoken_text)
        if len(spoken_tokens) < 4:
            return AlignmentMetrics(
                slide_idx=current_slide_idx,
                status="GOOD_ELABORATION",
                semantic_similarity=0.5,
                rouge_l_overlap=0.0,
                slide_word_count=slide.word_count,
                slide_too_dense=slide.too_dense,
                best_matching_slide=current_slide_idx,
                slide_mismatch=False,
            )

        rouge_l = _rouge_l_precision(slide.text, spoken_text)
        all_sims = self._compute_all_slide_sims(spoken_text)
        sem_sim = all_sims[current_slide_idx] if all_sims else self._compute_semantic_sim(slide.text, spoken_text, current_slide_idx)
        clip_sim = self._vlm.compute_clip_similarity(slide.png_bytes, spoken_text)
        if clip_sim is not None:
            sem_sim = 0.7 * sem_sim + 0.3 * clip_sim
        best_idx = int(np.argmax(all_sims)) if all_sims else current_slide_idx
        best_sim = all_sims[best_idx] if all_sims else sem_sim
        slide_mismatch = (best_idx != current_slide_idx) and (best_sim >= 0.42) and ((best_sim - sem_sim) >= 0.10)

        status: AlignmentStatus = "GOOD_ELABORATION"
        visual_heavy = _is_visual_heavy_slide(slide)
        if rouge_l >= 0.72 and len(spoken_tokens) >= 5:
            status = "PARROT_READING"
        elif visual_heavy:
            if _has_visual_cue(spoken_text) and sem_sim >= 0.18:
                status = "GOOD_ELABORATION"
            elif sem_sim < 0.22 and rouge_l < 0.15:
                status = "OFF_SLIDE_DRIFT"
        elif sem_sim < 0.36 and rouge_l < 0.20:
            status = "OFF_SLIDE_DRIFT"

        return AlignmentMetrics(
            slide_idx=current_slide_idx,
            status=status,
            semantic_similarity=round(sem_sim, 3),
            rouge_l_overlap=round(rouge_l, 3),
            slide_word_count=slide.word_count,
            slide_too_dense=slide.too_dense,
            best_matching_slide=best_idx,
            slide_mismatch=slide_mismatch,
        )

    def evaluate_full_talk_against_slides(self, full_transcript: str) -> dict:
        """Align every spoken sentence to its best matching slide and compute slide deck coverage."""
        if not self.slides or not full_transcript.strip():
            return {"sentences": [], "covered_slide_indices": [], "uncovered_slide_indices": list(range(len(self.slides))), "slide_coverage_ratio": 0.0}

        parts = re.split(r"(?<=[.!?])\s+|\n+", full_transcript.strip())
        sentences = [p.strip() for p in parts if len(_tokenize(p)) >= 4]
        rows: list[dict] = []
        for sent in sentences:
            all_sims = self._compute_all_slide_sims(sent)
            best_idx = int(np.argmax(all_sims)) if all_sims else 0
            best_sim = round(all_sims[best_idx], 3) if all_sims else 0.0
            rouge_l = round(_rouge_l_precision(self.slides[best_idx].text, sent), 3)
            tokens = _tokenize(sent)
            status = "GOOD_ELABORATION"
            visual_heavy = _is_visual_heavy_slide(self.slides[best_idx])
            if rouge_l >= 0.72 and len(tokens) >= 5:
                status = "PARROT_READING"
            elif visual_heavy:
                if _has_visual_cue(sent) and best_sim >= 0.18:
                    status = "GOOD_ELABORATION"
                elif best_sim < 0.22 and rouge_l < 0.15:
                    status = "OFF_SLIDE_DRIFT"
            elif best_sim < 0.36 and rouge_l < 0.20:
                status = "OFF_SLIDE_DRIFT"
            rows.append(
                {
                    "sentence": sent,
                    "best_slide_idx": best_idx,
                    "best_sim": best_sim,
                    "rouge_l": rouge_l,
                    "status": status,
                }
            )

        covered = sorted({r["best_slide_idx"] for r in rows if r["best_sim"] >= 0.38})
        uncovered = [i for i in range(len(self.slides)) if i not in covered]
        return {
            "sentences": rows,
            "covered_slide_indices": covered,
            "uncovered_slide_indices": uncovered,
            "slide_coverage_ratio": round(len(covered) / float(max(len(self.slides), 1)), 2),
        }

    def _compute_semantic_sim(self, slide_text: str, spoken_text: str, slide_idx: int) -> float:
        embedder = self._get_embedder()
        if embedder is not None and self._slide_embeddings is not None:
            try:
                q_emb = embedder.encode([clean_for_embedding(spoken_text)], normalize_embeddings=True)
                return float(np.clip(np.dot(q_emb[0], self._slide_embeddings[slide_idx]), 0.0, 1.0))
            except Exception:
                pass

        # Fast char/word TF-IDF fallback
        try:
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
            mat = vec.fit_transform([slide_text, spoken_text])
            sim = float(cosine_similarity(mat[0:1], mat[1:2])[0][0])
            return float(np.clip(sim, 0.0, 1.0))
        except Exception:
            return 0.35
