"""Content Substance Critic: Argumentation Mining, RAG Fact/Contradiction Checker & Graph Q&A."""

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
from typing import Optional
import urllib.request
import fitz  # PyMuPDF
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.schemas import (
    ClaimEvidenceGraph,
    DefenseAnswerResponse,
    DefenseQuestion,
    GraphEdge,
    GraphNode,
    XAIEvent,
)
from app.services.slide_alignment import SlideDeckService
from app.services.text_preprocessor import clean_academic_text, clean_for_embedding


EVIDENCE_PATTERNS = [
    r"\d+(?:[.,]\d+)?\s*%",
    r"\b\d+(?:[.,]\d+)?\s*(?:ms|fps|hz|kwh|vnd|usd|triệu|tỷ|mẫu|samples|giây|phút|lần|bleu|f1|mae|rmse|auc)\b",
    r"[+\-]\d+(?:[.,]\d+)?\s*(?:bleu|f1|%|điểm|points?)\b",
    r"\b(?:f1|mae|rmse|accuracy|precision|recall|r2|auc|bleu)\s*(?:=|đạt|là|:)?\s*\d+(?:[.,]\d+)?",
    r"\b(?:bảng|hình|biểu đồ|table|figure|fig\.)\s*\d+",
    r"\b(?:arxiv|ieee|acm)\b",
]

CLAIM_PATTERNS = [
    r"\b(?:tối ưu|vượt trội|hiệu quả cao|nhanh nhất|tiết kiệm|hoàn toàn tự động|chính xác|đột phá|tốt nhất|rất cao|giảm mạnh|cực kỳ|cải thiện|giảm thiểu|nâng cao|chứng minh|vượt qua)\b",
    r"\b(?:optimal|superior|huge|fastest|revolutionary|state-of-the-art|dramatically|outperforms?|improves?|achieves?|demonstrates?|reduces?|significant(?:ly)?)\b",
]

BUZZWORD_PATTERNS = [
    r"\b(?:ai|deep learning|blockchain|big data|cloud|metaverse|iot|llm)\b",
]

NUMBER_EXTRACT_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(%|triệu|tỷ|mẫu|samples|ms|fps|vnd)?", re.IGNORECASE | re.UNICODE)

# Semantic prototypes for natural phrasing outside rigid regex keyword lists
PROTOTYPE_SENTENCES: dict[str, list[str]] = {
    "CLAIM": [
        "Hệ thống của chúng em hoạt động hiệu quả và mang lại nhiều lợi ích cho người dùng.",
        "Giải pháp mới giúp cải thiện đáng kể trải nghiệm và tiết kiệm thời gian.",
        "Our proposed method achieves strong performance and generalizes well across scenarios.",
    ],
    "EVIDENCE": [
        "Thực nghiệm trên tập dữ liệu kiểm thử cho thấy độ chính xác và các chỉ số đo lường cụ thể.",
        "Kết quả thực tế chứng minh phương pháp đạt thông số định lượng rõ ràng.",
        "Experiments on the benchmark dataset demonstrate measurable precision and latency.",
    ],
    "FLUFF": [
        "Ứng dụng công nghệ tiên tiến chuyển đổi số toàn diện thế hệ mới mang tính cách mạng.",
        "Kết hợp đa nền tảng thông minh hiện đại bậc nhất hiện nay.",
    ],
}

DOUBLE_NEGATION_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("không có lỗi", "ổn định"),
    ("không bị lỗi", "ổn định"),
    ("không lỗi", "ổn định"),
    ("không bị chậm", "nhanh"),
    ("không chậm", "nhanh"),
    ("không giảm", "tăng"),
    ("không kém", "tốt"),
    ("no error", "stable"),
    ("not slow", "fast"),
)

LIMITATION_WORDS: set[str] = {
    "chưa", "không", "hạn chế", "nhược điểm", "chậm", "kém", "thấp",
    "yếu", "lỗi", "quá khớp", "overfit", "thất bại", "khó", "gián đoạn",
    "slow", "fail", "fails", "failed", "weak", "limited", "poor",
}

POSITIVE_OVERCLAIM_WORDS: set[str] = {
    "mượt", "nhanh", "tốt nhất", "vượt trội", "hoàn toàn", "mọi",
    "ổn định", "thành công", "tối ưu", "chính xác", "trơn tru",
    "smooth", "fast", "best", "optimal", "always", "stable", "perfect",
}


@dataclass
class CriticAnalysis:
    content_score: float
    evidence_to_claim_ratio: float
    claim_count: int
    evidence_count: int
    fluff_count: int
    contradiction_count: int
    events: list[XAIEvent]
    graph: ClaimEvidenceGraph
    questions: list[DefenseQuestion]
    report_coverage_ratio: float = 1.0
    missing_report_points: list[str] = field(default_factory=list)
    content_rubric: dict[str, float] = field(default_factory=dict)


class ContentSubstanceCritic:
    """Detects unsupported claims, buzzword fluff, circular rambling, and report contradictions."""

    _shared_prototype_vecs: Optional[dict[str, np.ndarray]] = None
    _prototype_attempted = False
    _shared_nli_model = None
    _nli_attempted = False
    _shared_arg_clf = None
    _arg_clf_attempted = False

    def __init__(self) -> None:
        self.report_sentences: list[str] = []
        self.report_embeddings: Optional[np.ndarray] = None

    @staticmethod
    def _encode_texts(texts: list[str]) -> Optional[np.ndarray]:
        if not texts:
            return None
        embedder = SlideDeckService._get_embedder()
        if embedder is None:
            return None
        try:
            cleaned = [clean_for_embedding(t) for t in texts]
            vecs = embedder.encode(cleaned, normalize_embeddings=True)
            return np.asarray(vecs, dtype=np.float32)
        except Exception:
            return None

    @classmethod
    def _get_prototype_vecs(cls) -> Optional[dict[str, np.ndarray]]:
        if cls._prototype_attempted:
            return cls._shared_prototype_vecs
        cls._prototype_attempted = True
        embedder = SlideDeckService._get_embedder()
        if embedder is None:
            return None
        try:
            cls._shared_prototype_vecs = {
                label: np.asarray(embedder.encode(sents, normalize_embeddings=True), dtype=np.float32)
                for label, sents in PROTOTYPE_SENTENCES.items()
            }
        except Exception:
            cls._shared_prototype_vecs = None
        return cls._shared_prototype_vecs

    @classmethod
    def _get_nli_model(cls):
        if cls._nli_attempted:
            return cls._shared_nli_model
        cls._nli_attempted = True
        if os.getenv("STAGECOACH_ENABLE_NLI") == "0":
            return None
        try:
            from sentence_transformers import CrossEncoder

            local_only = os.getenv("STAGECOACH_ENABLE_NLI") != "1"
            cls._shared_nli_model = CrossEncoder(
                "MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli",
                local_files_only=local_only,
            )
        except Exception:
            cls._shared_nli_model = None
        return cls._shared_nli_model

    def set_report_sentences(self, sentences: list[str]) -> None:
        self.report_sentences = [
            clean_academic_text(s).strip()
            for s in sentences
            if len(clean_academic_text(s).strip().split()) >= 4
        ]
        self.report_embeddings = self._encode_texts(self.report_sentences)

    def load_report_bytes(self, pdf_bytes: bytes) -> None:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        raw_text = "\n\n".join(page.get_text("text") for page in doc)
        doc.close()
        # Join single PDF line-wrap newlines inside paragraphs so sentences aren't chopped mid-line
        unwrapped = re.sub(r"(?<!\n)\n(?!\n)", " ", raw_text)
        full_text = clean_academic_text(unwrapped)
        self.set_report_sentences(self._split_sentences(full_text))

    def load_report_file(self, path: Path) -> None:
        self.load_report_bytes(path.read_bytes())

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Ỹa-zà-ỹ])|\n{2,}", text.strip())
        cleaned = []
        for p in parts:
            s = re.sub(r"^\d+\.\s*", "", p.strip())
            if len(s.split()) >= 4:
                cleaned.append(s)
        return cleaned

    @classmethod
    def _get_argument_classifier(cls):
        if cls._arg_clf_attempted:
            return cls._shared_arg_clf
        cls._arg_clf_attempted = True
        model_path = Path(__file__).resolve().parents[2] / "models" / "argument_classifier.joblib"
        if not model_path.exists():
            return None
        try:
            import joblib

            cls._shared_arg_clf = joblib.load(model_path)
        except Exception:
            cls._shared_arg_clf = None
        return cls._shared_arg_clf

    @staticmethod
    def _extract_structural_features(sent: str) -> np.ndarray:
        low = sent.lower()
        has_digit = 1.0 if re.search(r"\d", low) else 0.0
        has_unit = 1.0 if any(re.search(p, low, re.UNICODE) for p in EVIDENCE_PATTERNS) else 0.0
        buzz_hits = sum(len(re.findall(p, low, re.UNICODE)) for p in BUZZWORD_PATTERNS)
        return np.array([has_digit, has_unit, min(buzz_hits / 3.0, 1.0)], dtype=np.float32)

    def _classify_sentence(self, sent: str) -> str:
        low = sent.lower()
        has_evidence = any(re.search(p, low, re.UNICODE) for p in EVIDENCE_PATTERNS)
        has_claim = any(re.search(p, low, re.UNICODE) for p in CLAIM_PATTERNS)
        buzz_hits = sum(len(re.findall(p, low, re.UNICODE)) for p in BUZZWORD_PATTERNS)

        if has_evidence:
            return "EVIDENCE"
        if buzz_hits >= 2 and not has_evidence:
            return "FLUFF"

        clf = self._get_argument_classifier()
        sent_vec = self._encode_texts([sent]) if clf is not None else None
        if clf is not None and sent_vec is not None:
            try:
                struct = self._extract_structural_features(sent).reshape(1, -1)
                feats = np.hstack([sent_vec, struct])
                probs = clf.predict_proba(feats)[0]
                best_i = int(np.argmax(probs))
                if float(probs[best_i]) >= 0.52:
                    return str(clf.classes_[best_i])
            except Exception:
                pass

        if has_claim:
            return "CLAIM"

        proto_vecs = self._get_prototype_vecs()
        sent_vec = self._encode_texts([sent]) if proto_vecs is not None else None
        if proto_vecs is not None and sent_vec is not None:
            q = sent_vec[0]
            best_label = "NEUTRAL"
            best_sim = 0.0
            for label, mat in proto_vecs.items():
                sim = float(np.max(np.dot(mat, q)))
                if sim > best_sim:
                    best_sim = sim
                    best_label = label
            min_thresh = 0.58 if best_label == "EVIDENCE" else 0.45
            if best_sim >= min_thresh:
                return best_label
        return "NEUTRAL"

    def _find_closest_report_sentence(self, spoken_sent: str) -> Optional[tuple[str, float]]:
        """Retrieve the semantically closest sentence from report.pdf using dense embeddings (with TF-IDF fallback)."""
        if not self.report_sentences:
            return None

        if self.report_embeddings is not None:
            q_vec = self._encode_texts([spoken_sent])
            if q_vec is not None:
                sims = np.dot(self.report_embeddings, q_vec[0])
                best_idx = int(np.argmax(sims))
                best_sim = float(sims[best_idx])
                if best_sim < 0.32:
                    return None
                return (self.report_sentences[best_idx], best_sim)

        try:
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
            mat = vec.fit_transform([spoken_sent] + self.report_sentences)
            sims = cosine_similarity(mat[0:1], mat[1:])[0]
        except Exception:
            return None

        best_idx = int(sims.argmax())
        best_sim = float(sims[best_idx])
        if best_sim < 0.22:
            return None
        return (self.report_sentences[best_idx], best_sim)

    @staticmethod
    def _polarity_score(text: str) -> int:
        norm = text.lower()
        for src, dst in DOUBLE_NEGATION_REPLACEMENTS:
            norm = norm.replace(src, dst)
        tokens = re.findall(r"\w+", norm, flags=re.UNICODE)
        pos_hits = sum(1 for tok in tokens if tok in POSITIVE_OVERCLAIM_WORDS)
        neg_hits = sum(1 for tok in tokens if tok in LIMITATION_WORDS)
        for phrase in ("hạn chế", "nhược điểm", "quá khớp", "tốt nhất", "vượt trội", "hoàn toàn", "ổn định", "thành công", "tối ưu", "chính xác", "trơn tru"):
            if phrase in norm:
                if phrase in LIMITATION_WORDS:
                    neg_hits += 1
                else:
                    pos_hits += 1
        return pos_hits - neg_hits

    def _check_semantic_contradiction(self, spoken_sent: str, ref_sent: str) -> Optional[str]:
        """Detect qualitative contradiction even when no numbers appear."""
        nli_model = self._get_nli_model()
        if nli_model is not None:
            try:
                scores = nli_model.predict([(ref_sent, spoken_sent)], apply_softmax=True)
                probs = np.asarray(scores[0], dtype=float)
                label2id = getattr(getattr(getattr(nli_model, "model", None), "config", None), "label2id", {}) or {}
                contra_idx = next(
                    (int(idx) for lbl, idx in label2id.items() if "contradict" in str(lbl).lower()),
                    2,
                )
                if probs.size > contra_idx and float(probs[contra_idx]) >= 0.70 and int(np.argmax(probs)) == contra_idx:
                    return "Mâu thuẫn ngữ nghĩa (NLI) với báo cáo"
            except Exception:
                pass

        ref_pol = self._polarity_score(ref_sent)
        spoken_pol = self._polarity_score(spoken_sent)
        if (ref_pol < 0 and spoken_pol > 0) or (ref_pol > 0 and spoken_pol < 0):
            return "Nhận định trái ngược với báo cáo"
        return None

    def _find_contradiction(self, spoken_sent: str) -> Optional[tuple[str, str]]:
        """Compare spoken numbers or qualitative claims against semantically closest sentence in report.pdf."""
        match = self._find_closest_report_sentence(spoken_sent)
        if match is None:
            return None
        ref_sent, sim = match

        spoken_nums = NUMBER_EXTRACT_RE.findall(spoken_sent)
        ref_nums = NUMBER_EXTRACT_RE.findall(ref_sent)
        if spoken_nums and ref_nums:
            for s_val_str, s_unit in spoken_nums:
                s_val = float(s_val_str.replace(",", "."))
                for r_val_str, r_unit in ref_nums:
                    r_val = float(r_val_str.replace(",", "."))
                    if s_unit.lower() == r_unit.lower() and (s_unit == "%" or s_val > 10):
                        rel_diff = abs(s_val - r_val) / max(abs(r_val), 1.0)
                        if rel_diff >= 0.08:  # >8% discrepancy
                            return (f"{s_val_str}{s_unit} vs báo cáo ghi {r_val_str}{r_unit}", ref_sent)

        if sim >= 0.42:
            sem_conflict = self._check_semantic_contradiction(spoken_sent, ref_sent)
            if sem_conflict is not None:
                return (sem_conflict, ref_sent)
        return None

    def analyze(self, full_transcript: str, duration_sec: float = 120.0) -> CriticAnalysis:
        sentences = self._split_sentences(full_transcript)
        if not sentences:
            return CriticAnalysis(
                content_score=40.0,
                evidence_to_claim_ratio=0.0,
                claim_count=0,
                evidence_count=0,
                fluff_count=0,
                contradiction_count=0,
                events=[],
                graph=ClaimEvidenceGraph(),
                questions=self._default_questions(),
            )

        nodes: list[GraphNode] = []
        edges: list[GraphEdge] = []
        events: list[XAIEvent] = []

        claim_count = 0
        evidence_count = 0
        effective_evidence = 0.0
        fluff_count = 0
        contradiction_count = 0
        unsupported_claims: list[str] = []
        contradictions: list[tuple[str, str]] = []

        last_claim_node_id: Optional[str] = None
        last_claim_supported = False

        for idx, sent in enumerate(sentences):
            ts = round((idx / max(len(sentences), 1)) * max(duration_sec, 30.0), 1)
            label = self._classify_sentence(sent)
            node_id = f"n_{idx}"

            contradiction = self._find_contradiction(sent)
            if contradiction is not None:
                contradiction_count += 1
                diff_desc, ref_sent = contradiction
                contradictions.append((sent, ref_sent))
                nodes.append(GraphNode(id=node_id, label=f"Mâu thuẫn: {diff_desc}", node_type="CONTRADICTION", full_text=sent, report_ref=ref_sent, timestamp_sec=ts))
                if last_claim_node_id:
                    edges.append(GraphEdge(source=last_claim_node_id, target=node_id, relation="CONTRADICTS"))
                events.append(
                    XAIEvent(
                        timestamp_sec=ts,
                        category="FACT_CONTRADICTION",
                        severity="high",
                        title=f"Mâu thuẫn với Báo cáo ({diff_desc})",
                        transcript_excerpt=sent,
                        observation=f"Bạn nói '{sent}', nhưng báo cáo gốc ghi: '{ref_sent}'.",
                        impact="Hội đồng sẽ nghi ngờ tính trung thực hoặc độ nắm chắc số liệu thực nghiệm.",
                        suggestion="Kiểm tra lại bảng kết quả trong báo cáo và đọc khớp đúng con số đã công bố.",
                    )
                )
                continue

            if label == "EVIDENCE":
                evidence_count += 1
                ev_match = self._find_closest_report_sentence(sent)
                if not self.report_sentences:
                    effective_evidence += 1.0
                    ev_ref = None
                elif ev_match is not None and ev_match[1] >= 0.42:
                    effective_evidence += 1.0
                    ev_ref = ev_match[0]
                else:
                    effective_evidence += 0.4
                    ev_ref = None
                nodes.append(GraphNode(id=node_id, label=sent[:55] + ("..." if len(sent) > 55 else ""), node_type="EVIDENCE", full_text=sent, report_ref=ev_ref, timestamp_sec=ts))
                if last_claim_node_id is not None:
                    edges.append(GraphEdge(source=last_claim_node_id, target=node_id, relation="SUPPORTED_BY"))
                    last_claim_supported = True
                
            elif label == "CLAIM":
                if last_claim_node_id is not None and not last_claim_supported:
                    gap_id = f"gap_{idx}"
                    nodes.append(GraphNode(id=gap_id, label="Thiếu bằng chứng", node_type="GAP", full_text="Câu khẳng định trước đó chưa có bằng chứng hỗ trợ.", timestamp_sec=ts))
                    edges.append(GraphEdge(source=last_claim_node_id, target=gap_id, relation="MISSING_EVIDENCE"))
                claim_count += 1
                nodes.append(GraphNode(id=node_id, label=sent[:55] + ("..." if len(sent) > 55 else ""), node_type="CLAIM", full_text=sent, timestamp_sec=ts))
                last_claim_node_id = node_id
                last_claim_supported = False
                unsupported_claims.append(sent)
            elif label == "FLUFF":
                fluff_count += 1
                nodes.append(GraphNode(id=node_id, label=sent[:55] + ("..." if len(sent) > 55 else ""), node_type="FLUFF", full_text=sent, timestamp_sec=ts))
                events.append(
                    XAIEvent(
                        timestamp_sec=ts,
                        category="UNSUPPORTED_CLAIM",
                        severity="medium",
                        title="Nhồi nhét từ khóa (Buzzword Fluff)",
                        transcript_excerpt=sent,
                        observation="Câu nói liệt kê nhiều thuật ngữ công nghệ nhưng thiếu cơ chế giải thích hoặc số liệu.",
                        impact="Giám khảo kỹ thuật dễ đánh giá là 'chém gió' bề mặt.",
                        suggestion="Nêu rõ thuật toán nào giải quyết bước nào và đạt chỉ số bao nhiêu.",
                    )
                )

        if last_claim_node_id is not None and not last_claim_supported:
            gap_id = "gap_last"
            nodes.append(
                GraphNode(
                    id=gap_id,
                    label="Thiếu bằng chứng",
                    node_type="GAP",
                    full_text="Luận điểm cuối cùng chưa có dẫn chứng đi kèm.",
                    timestamp_sec=round(duration_sec, 1),
                )
            )
            edges.append(GraphEdge(source=last_claim_node_id, target=gap_id, relation="MISSING_EVIDENCE"))

        # Check circular rambling across non-adjacent sentences
        if len(sentences) >= 6:
            try:
                vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
                mat = vec.fit_transform(sentences)
                sim_mat = cosine_similarity(mat)
                for i in range(len(sentences)):
                    for j in range(i + 3, len(sentences)):
                        if sim_mat[i, j] > 0.82:
                            events.append(
                                XAIEvent(
                                    timestamp_sec=round((j / len(sentences)) * duration_sec, 1),
                                    category="CIRCULAR_RAMBLING",
                                    severity="low",
                                    title="Lặp ý / Nói vòng vo",
                                    transcript_excerpt=sentences[j],
                                    observation="Nội dung lặp lại gần như y hệt ý đã trình bày trước đó.",
                                    impact="Làm loãng mạch logic và tốn thời gian thuyết trình.",
                                    suggestion="Gom ý trùng vào 1 slide duy nhất và chuyển thẳng sang phần kết quả.",
                                )
                            )
                            break
            except Exception:
                pass

        coverage_ratio, missing_report_points = self._compute_report_coverage(sentences)
        ratio = (effective_evidence / float(claim_count)) if claim_count > 0 else min(effective_evidence * 0.55, 1.1)
        raw_score = 55.0 + min(ratio, 1.5) * 26.0 - fluff_count * 7.0 - contradiction_count * 18.0
        if len(self.report_sentences) >= 3:
            if coverage_ratio < 0.5 and missing_report_points:
                events.append(
                    XAIEvent(
                        timestamp_sec=round(duration_sec, 1),
                        category="UNSUPPORTED_CLAIM",
                        severity="medium",
                        title="Bỏ sót ý quan trọng trong báo cáo",
                        transcript_excerpt=missing_report_points[0],
                        observation=f"Bạn mới đề cập khoảng {int(coverage_ratio * 100)}% nội dung chính của báo cáo gốc.",
                        impact="Hội đồng có thể đặt câu hỏi xoáy vào các phần quan trọng bị bỏ sót.",
                        suggestion="Bổ sung ngắn gọn kết quả hoặc luận điểm này trước khi kết thúc phần trình bày.",
                    )
                )
            if coverage_ratio < 0.35:
                raw_score = min(raw_score, 32.0 + coverage_ratio * 45.0)
            elif coverage_ratio < 0.55:
                raw_score -= min(22.0, (0.55 - coverage_ratio) * 55.0)
        if evidence_count == 0 and claim_count > 0:
            if len(self.report_sentences) >= 3 and coverage_ratio >= 0.70:
                raw_score = min(raw_score, 62.0)
            else:
                raw_score = min(raw_score, 38.0)
        content_score = round(max(10.0, min(98.0, raw_score)), 1)

        rambling_count = sum(1 for ev in events if ev.category == "CIRCULAR_RAMBLING")
        rubric = self._compute_content_rubric(
            claim_count=claim_count,
            evidence_count=evidence_count,
            fluff_count=fluff_count,
            contradiction_count=contradiction_count,
            rambling_count=rambling_count,
            coverage_ratio=coverage_ratio,
            has_report=bool(self.report_sentences),
        )

        questions = self._build_questions(
            contradictions,
            unsupported_claims,
            sentences=sentences,
            full_transcript=full_transcript,
            missing_report_points=missing_report_points,
        )

        return CriticAnalysis(
            content_score=content_score,
            evidence_to_claim_ratio=round(ratio, 2),
            claim_count=claim_count,
            evidence_count=evidence_count,
            fluff_count=fluff_count,
            contradiction_count=contradiction_count,
            events=events,
            graph=ClaimEvidenceGraph(nodes=nodes[:24], edges=edges[:30]),
            questions=questions,
            report_coverage_ratio=coverage_ratio,
            missing_report_points=missing_report_points,
            content_rubric=rubric,
        )

    @staticmethod
    def _compute_content_rubric(
        claim_count: int,
        evidence_count: int,
        fluff_count: int,
        contradiction_count: int,
        rambling_count: int,
        coverage_ratio: float,
        has_report: bool,
    ) -> dict[str, float]:
        """Compute 4-criteria rubric breakdown (0-100) for presentation content."""
        if evidence_count == 0 and claim_count > 0:
            ev_strength = 25.0
        elif evidence_count == 0 and claim_count == 0:
            ev_strength = 75.0
        else:
            ev_strength = min(100.0, 45.0 + (evidence_count / float(max(claim_count, 1))) * 45.0)
        return {
            "evidence_strength": round(ev_strength, 1),
            "report_coverage": round(coverage_ratio * 100.0, 1) if has_report else 75.0,
            "factual_consistency": round(max(0.0, 100.0 - contradiction_count * 30.0), 1),
            "conciseness_clarity": round(max(15.0, 100.0 - fluff_count * 15.0 - rambling_count * 10.0), 1),
        }

    def _compute_report_coverage(self, spoken_sentences: list[str]) -> tuple[float, list[str]]:
        """Measure how much of report.pdf was actually covered in the spoken presentation."""
        if not self.report_sentences:
            return 1.0, []
        if not spoken_sentences:
            return 0.0, list(self.report_sentences[:5])

        sim_mat: Optional[np.ndarray] = None
        if self.report_embeddings is not None:
            spoken_vecs = self._encode_texts(spoken_sentences)
            if spoken_vecs is not None:
                sim_mat = np.dot(self.report_embeddings, spoken_vecs.T)

        if sim_mat is None:
            try:
                vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
                mat = vec.fit_transform(self.report_sentences + spoken_sentences)
                n_rep = len(self.report_sentences)
                sim_mat = cosine_similarity(mat[:n_rep], mat[n_rep:])
            except Exception:
                return 1.0, []

        covered = 0
        uncovered: list[tuple[float, str]] = []
        for idx, rep_sent in enumerate(self.report_sentences):
            max_sim = float(np.max(sim_mat[idx])) if sim_mat.shape[1] > 0 else 0.0
            if max_sim >= 0.44:
                covered += 1
            else:
                salience = min(len(rep_sent.split()), 25) * 0.1
                if any(re.search(p, rep_sent.lower(), re.UNICODE) for p in EVIDENCE_PATTERNS):
                    salience += 3.0
                uncovered.append((salience, rep_sent))

        uncovered.sort(key=lambda item: item[0], reverse=True)
        coverage_ratio = round(covered / float(len(self.report_sentences)), 2)
        return coverage_ratio, [sent for _, sent in uncovered[:5]]

    def _pick_salient_context_sentence(
        self,
        candidates: list[str],
        exclude_substrings: list[str],
        prefer_practical: bool = False,
    ) -> Optional[str]:
        """Select a meaningful context sentence from report or transcript."""
        practical_kw = (
            "chi phí", "triển khai", "thực tế", "người dùng", "khách hàng", "độ trễ",
            "hạn chế", "giới hạn", "vận hành", "cost", "deploy", "latency", "limit",
            "user", "production", "scale", "bảo mật", "hiệu năng",
        )
        best_sent: Optional[str] = None
        best_score = -1.0
        for s in candidates:
            clean = s.strip()
            if len(clean.split()) < 6:
                continue
            if any(ex and ex[:40].lower() in clean.lower() for ex in exclude_substrings):
                continue
            low = clean.lower()
            score = min(len(clean.split()), 28) * 0.1
            if any(re.search(p, low, re.UNICODE) for p in EVIDENCE_PATTERNS):
                score += 3.0
            if prefer_practical and any(k in low for k in practical_kw):
                score += 4.0
            if score > best_score:
                best_score = score
                best_sent = clean
        return best_sent

    @staticmethod
    def _call_local_ollama(prompt: str, num_predict: int = 320, timeout: float = 35.0) -> Optional[str]:
        """Call local Ollama bypassing any Windows system HTTP proxy."""
        if os.getenv("PYTEST_CURRENT_TEST"):
            return None
        ollama_model = os.getenv("STAGECOACH_OLLAMA_MODEL", "qwen3.5:4b").strip()
        if not ollama_model or ollama_model.lower() in ("off", "none", "0", "false"):
            return None
        ollama_url = os.getenv("STAGECOACH_OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
        payload = json.dumps({
            "model": ollama_model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "keep_alive": "15m",
            "options": {"temperature": 0.4, "num_predict": num_predict},
        }).encode("utf-8")
        req = urllib.request.Request(ollama_url, data=payload, headers={"Content-Type": "application/json"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data.get("response", ""))

    def _maybe_generate_llm_questions(
        self,
        contradictions: list[tuple[str, str]],
        unsupported_claims: list[str],
        sentences: list[str],
    ) -> Optional[list[DefenseQuestion]]:
        """Generate grounded Vietnamese defense questions using Gemini API or local Ollama LLM."""
        if os.getenv("PYTEST_CURRENT_TEST"):
            return None
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

        report_ctx = " | ".join(self.report_sentences[:8])[:1400]
        spoken_ctx = " | ".join(sentences[:8])[:1200]
        issue_ctx = f"Mâu thuẫn số liệu: {contradictions[:2]}; Luận điểm thiếu bằng chứng: {unsupported_claims[:2]}"
        prompt = (
            "Bạn là Hội đồng Phản biện đồ án/nghiên cứu gồm 3 giám khảo:\n"
            "1. Chủ tịch Hội đồng (hỏi về tính mới, phương pháp cốt lõi hoặc mâu thuẫn số liệu nếu có)\n"
            "2. Phản biện Kỹ thuật (hỏi về thuật toán, dữ liệu kiểm thử, độ ổn định, độ trễ — KHÔNG hỏi về giá bán)\n"
            "3. Hội đồng Thực tiễn (hỏi về triển khai thực tế, đối tượng sử dụng, mô hình kinh doanh hoặc tác động)\n\n"
            "Hãy đọc Báo cáo gốc và Bài thuyết trình dưới đây rồi viết đúng 3 câu hỏi phản biện bằng tiếng Việt tự nhiên, "
            "súc tích (mỗi câu 1-2 câu ngắn, đúng trọng tâm, KHÔNG trích nguyên văn cụt lủn). "
            "Chỉ trả về JSON array gồm đúng 3 object có keys: judge_role, question_text, target_issue.\n\n"
            f"Báo cáo gốc: {report_ctx}\n"
            f"Bài thuyết trình: {spoken_ctx}\n"
            f"Vấn đề phát hiện: {issue_ctx}"
        )
        try:
            raw_text = ""
            if gemini_key:
                url = (
                    "https://generativelanguage.googleapis.com/v1beta/models/"
                    f"gemini-2.0-flash:generateContent?key={gemini_key}"
                )
                payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
                req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=6.0) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
            else:
                raw_text = self._call_local_ollama(prompt, num_predict=320, timeout=22.0) or ""

            match = re.search(r"\[.*\]", raw_text, re.DOTALL)
            if match:
                items = json.loads(match.group(0))
            else:
                obj_match = re.search(r"\{.*\}", raw_text, re.DOTALL)
                if not obj_match:
                    return None
                obj = json.loads(obj_match.group(0))
                items = obj.get("questions", []) if isinstance(obj, dict) else []
            if not isinstance(items, list) or len(items) < 3:
                return None
            out: list[DefenseQuestion] = []
            default_roles = ["Chủ tịch Hội đồng", "Phản biện Kỹ thuật", "Hội đồng Thực tiễn"]
            for idx, item in enumerate(items[:3]):
                q_text = str(item.get("question_text", "")).strip()
                if len(q_text) < 12:
                    return None
                out.append(
                    DefenseQuestion(
                        question_id=f"q_{idx + 1}",
                        judge_index=idx,
                        judge_role=str(item.get("judge_role") or default_roles[idx]),
                        question_text=q_text,
                        target_issue=str(item.get("target_issue") or "DYNAMIC_LLM_INQUIRY"),
                    )
                )
            return out
        except Exception:
            return None

    def _build_questions(
        self,
        contradictions: list[tuple[str, str]],
        unsupported_claims: list[str],
        sentences: Optional[list[str]] = None,
        full_transcript: str = "",
        missing_report_points: Optional[list[str]] = None,
    ) -> list[DefenseQuestion]:
        spoken_sentences = sentences or []
        llm_questions = self._maybe_generate_llm_questions(contradictions, unsupported_claims, spoken_sentences)
        if llm_questions:
            return llm_questions

        questions: list[DefenseQuestion] = []
        used_snippets: list[str] = []

        if contradictions:
            spoken, ref = contradictions[0]
            used_snippets.extend([spoken, ref])
            questions.append(
                DefenseQuestion(
                    question_id="q_1",
                    judge_index=0,
                    judge_role="Chủ tịch Hội đồng",
                    question_text=f"Trong lúc trình bày bạn nói '{spoken[:90]}', nhưng báo cáo lại ghi '{ref[:90]}'. Bạn giải thích thế nào về sự chênh lệch số liệu này?",
                    target_issue="FACT_CONTRADICTION",
                )
            )
        else:
            core_ref = self._pick_salient_context_sentence(
                self.report_sentences + spoken_sentences, used_snippets, prefer_practical=False
            )
            if core_ref:
                used_snippets.append(core_ref)
                q1_text = (
                    f"Trong tài liệu/bài trình bày bạn có nêu: '{core_ref[:105]}'. "
                    "Đâu là điểm mới cốt lõi nhất về mặt phương pháp giúp bạn đạt được kết quả này?"
                )
            else:
                q1_text = "Điểm khác biệt cốt lõi nhất về mặt thuật toán hoặc phương pháp của hệ thống bạn so với các giải pháp hiện có là gì?"
            questions.append(
                DefenseQuestion(
                    question_id="q_1",
                    judge_index=0,
                    judge_role="Chủ tịch Hội đồng",
                    question_text=q1_text,
                    target_issue="CORE_NOVELTY",
                )
            )

        if unsupported_claims:
            claim = unsupported_claims[0][:85]
            used_snippets.append(claim)
            questions.append(
                DefenseQuestion(
                    question_id="q_2",
                    judge_index=1,
                    judge_role="Phản biện Kỹ thuật",
                    question_text=f"Bạn khẳng định '{claim}', vậy tập dữ liệu kiểm thử gồm bao nhiêu mẫu và độ chính xác (F1/MAE/Accuracy) đo được cụ thể là bao nhiêu?",
                    target_issue="UNSUPPORTED_CLAIM",
                )
            )
        else:
            tech_ref = self._pick_salient_context_sentence(
                spoken_sentences + self.report_sentences, used_snippets, prefer_practical=False
            )
            if tech_ref:
                used_snippets.append(tech_ref)
                q2_text = (
                    f"Liên quan đến nội dung '{tech_ref[:100]}', nếu gặp dữ liệu nhiễu ngoài thực tế hoặc giới hạn tài nguyên phần cứng thì độ ổn định và độ trễ xử lý có còn đảm bảo không?"
                )
            else:
                q2_text = "Nếu hệ thống chạy trên dữ liệu nhiễu ngoài thực tế hoặc máy tính không có GPU rời, độ trễ xử lý có đảm bảo thời gian thực không?"
            questions.append(
                DefenseQuestion(
                    question_id="q_2",
                    judge_index=1,
                    judge_role="Phản biện Kỹ thuật",
                    question_text=q2_text,
                    target_issue="SYSTEM_ROBUSTNESS",
                )
            )

        omitted_points = missing_report_points or []
        if omitted_points:
            omitted = omitted_points[0][:110]
            questions.append(
                DefenseQuestion(
                    question_id="q_3",
                    judge_index=2,
                    judge_role="Hội đồng Thực tiễn",
                    question_text=(
                        f"Trong báo cáo bạn có trình bày '{omitted}', nhưng trong phần thuyết trình vừa rồi chưa thấy bạn đề cập. "
                        "Bạn có thể giải thích rõ ý này và tác động thực tế của nó không?"
                    ),
                    target_issue="OMITTED_REPORT_POINT",
                )
            )
            return questions

        practical_ref = self._pick_salient_context_sentence(
            self.report_sentences + spoken_sentences, used_snippets, prefer_practical=True
        )
        if practical_ref:
            q3_text = (
                f"Xét theo nội dung '{practical_ref[:105]}', bạn đánh giá chi phí triển khai thực tế, khả năng mở rộng và giới hạn lớn nhất của giải pháp này là gì?"
            )
        else:
            q3_text = "Khi đưa giải pháp này ra triển khai thực tế, rào cản lớn nhất về chi phí vận hành, dữ liệu hoặc người dùng cuối là gì và nhóm khắc phục ra sao?"

        questions.append(
            DefenseQuestion(
                question_id="q_3",
                judge_index=2,
                judge_role="Hội đồng Thực tiễn",
                question_text=q3_text,
                target_issue="PRACTICAL_IMPACT",
            )
        )
        return questions

    @staticmethod
    def _default_questions() -> list[DefenseQuestion]:
        return [
            DefenseQuestion(
                question_id="q_1",
                judge_index=0,
                judge_role="Chủ tịch Hội đồng",
                question_text="Bạn hãy tóm tắt đóng góp khoa học quan trọng nhất của đề tài trong 30 giây.",
                target_issue="CORE_NOVELTY",
            ),
            DefenseQuestion(
                question_id="q_2",
                judge_index=1,
                judge_role="Phản biện Kỹ thuật",
                question_text="Kết quả thực nghiệm của mô hình đạt được trên tập dữ liệu nào và so sánh với baseline ra sao?",
                target_issue="EXPERIMENTAL_EVIDENCE",
            ),
            DefenseQuestion(
                question_id="q_3",
                judge_index=2,
                judge_role="Giám khảo Doanh nghiệp",
                question_text="Chi phí triển khai thực tế và kế hoạch thu hút 100 người dùng đầu tiên của nhóm là gì?",
                target_issue="BUSINESS_VIABILITY",
            ),
        ]

    def _semantic_similarity(self, text_a: str, text_b: str) -> float:
        """Compute semantic similarity between two texts with TF-IDF fallback."""
        vecs = self._encode_texts([text_a, text_b])
        if vecs is not None and len(vecs) == 2:
            return float(np.dot(vecs[0], vecs[1]))
        try:
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
            mat = vec.fit_transform([text_a.lower(), text_b.lower()])
            return float(cosine_similarity(mat[0:1], mat[1:2])[0][0])
        except Exception:
            return 0.0

    def evaluate_defense_answer(self, question: DefenseQuestion, answer_text: str) -> DefenseAnswerResponse:
        low = answer_text.lower().strip()
        has_evidence = any(re.search(p, low, re.UNICODE) for p in EVIDENCE_PATTERNS)
        word_count = len(low.split())

        if word_count < 6:
            return DefenseAnswerResponse(
                question_id=question.question_id,
                score=30.0,
                judge_role=question.judge_role,
                feedback_text="Câu trả lời quá ngắn, chưa giải quyết được thắc mắc của Hội đồng. Bạn cần nêu rõ số liệu hoặc cơ chế cụ thể.",
                has_concrete_evidence=has_evidence,
            )

        ref_match = self._find_closest_report_sentence(answer_text)
        ref_sent, ref_sim = ref_match if ref_match is not None else ("", 0.0)
        try:
            grade_prompt = (
                f"Bạn là {question.judge_role} đang chấm câu trả lời bảo vệ đồ án.\n"
                f"Câu hỏi của bạn: {question.question_text}\n"
                f"Trích đoạn báo cáo gốc liên quan: {ref_sent or 'Không có'}\n"
                f"Câu trả lời của sinh viên: {answer_text}\n\n"
                "Hãy chấm điểm (0-100) và nhận xét ngắn gọn 1-2 câu tiếng Việt thật tự nhiên, "
                "chỉ ra điểm đúng/thiếu số liệu hoặc mâu thuẫn nếu có. "
                'Chỉ trả về JSON object: {"score": <số>, "has_concrete_evidence": <true/false>, "feedback_text": "<nhận xét>"}'
            )
            raw_grade = self._call_local_ollama(grade_prompt, num_predict=180, timeout=15.0)
            if raw_grade:
                m = re.search(r"\{.*\}", raw_grade, re.DOTALL)
                if m:
                    g = json.loads(m.group(0))
                    sc = float(g.get("score", 70.0))
                    fb = str(g.get("feedback_text", "")).strip()
                    if fb:
                        return DefenseAnswerResponse(
                            question_id=question.question_id,
                            score=round(max(0.0, min(100.0, sc)), 1),
                            judge_role=question.judge_role,
                            feedback_text=fb,
                            has_concrete_evidence=bool(g.get("has_concrete_evidence", has_evidence)),
                        )
        except Exception:
            pass

        q_sim = self._semantic_similarity(answer_text, question.question_text)
        best_context_sim = max(q_sim, ref_sim)

        # Reject off-topic answers even if they contain fake percentages or long text
        if q_sim < 0.24 and ref_sim < 0.28:
            off_topic_score = round(max(12.0, min(28.0, 14.0 + best_context_sim * 45.0)), 1)
            return DefenseAnswerResponse(
                question_id=question.question_id,
                score=off_topic_score,
                judge_role=question.judge_role,
                feedback_text=(
                    f"Câu trả lời đang lạc đề (độ liên quan ngữ nghĩa với câu hỏi chỉ {int(q_sim * 100)}%). "
                    f"Bạn cần trả lời trực tiếp vào trọng tâm câu hỏi của {question.judge_role} và đối chiếu với tài liệu báo cáo."
                ),
                has_concrete_evidence=False,
            )

        # Check contradiction against report.pdf when grounded in a report sentence
        if ref_sent and ref_sim >= 0.32:
            conflict = self._check_semantic_contradiction(answer_text, ref_sent)
            if conflict is not None:
                return DefenseAnswerResponse(
                    question_id=question.question_id,
                    score=38.0,
                    judge_role=question.judge_role,
                    feedback_text=f"Cảnh báo mâu thuẫn với báo cáo: {conflict} Bạn cần kiểm tra lại số liệu/kết luận trong tài liệu gốc.",
                    has_concrete_evidence=has_evidence,
                )

        if has_evidence and word_count >= 12:
            score = round(min(95.0, 84.0 + min(best_context_sim, 0.8) * 10.0), 1)
            feedback = "Trả lời rất chắc chắn, bám sát câu hỏi và báo cáo! Bạn đã đưa ra được số liệu và cơ chế kỹ thuật cụ thể để bảo vệ luận điểm."
        elif word_count >= 12:
            score = 68.0
            feedback = "Lập luận đúng trọng tâm nhưng vẫn thiếu con số định lượng (%, mẫu thử, hoặc dẫn chứng thực nghiệm) để thuyết phục tuyệt đối."
        else:
            score = 52.0
            feedback = "Câu trả lời có liên quan nhưng hơi ngắn và chung chung, hãy đi thẳng vào bằng chứng thực nghiệm."

        if score < 80.0 and ref_sent:
            feedback += f" Gợi ý dẫn chứng từ báo cáo gốc: '{ref_sent[:110]}'."

        return DefenseAnswerResponse(
            question_id=question.question_id,
            score=score,
            judge_role=question.judge_role,
            feedback_text=feedback,
            has_concrete_evidence=has_evidence,
        )