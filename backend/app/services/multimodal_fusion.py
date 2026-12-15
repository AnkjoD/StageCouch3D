"""Multimodal Fusion Scorer, Temporal Smoothing, Channel XAI & 2D Quadrant Classifier."""

from collections import deque
import json
from pathlib import Path
from typing import Optional
import joblib
import numpy as np

from app.schemas import AudienceState, QuadrantType, XAIEvent


ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "ml" / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "fusion_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "benchmark_metrics.json"


class MultimodalFusionScorer:
    """Combines Prosody, ASR Pacing, 3D Gaze/Posture, and Slide Alignment into Engagement & Delivery scores."""

    def __init__(self) -> None:
        self._model = None
        self._eng_window: deque[float] = deque(maxlen=5)
        self._conformal_q90: float = 0.055
        if MODEL_PATH.exists():
            try:
                self._model = joblib.load(MODEL_PATH)
            except Exception:
                self._model = None
        metrics = self.load_benchmark_metrics()
        q90 = metrics.get("regression_metrics", {}).get("conformal_q90")
        if isinstance(q90, (int, float)) and 0.01 <= float(q90) <= 0.25:
            self._conformal_q90 = float(q90)

    @staticmethod
    def _normalize_features(
        pitch_expressiveness: float,
        wpm: float,
        filler_count: int,
        gaze_zone: str,
        gesture_energy: float,
        alignment_status: str,
    ) -> tuple[float, float, float, float, float, float]:
        wpm_score = 1.0 if 105.0 <= wpm <= 165.0 else (0.65 if wpm == 0 else max(0.2, 1.0 - abs(wpm - 135.0) / 110.0))
        gaze_score = 1.0 if gaze_zone in ("AUDIENCE_CENTER", "AUDIENCE_SIDES") else 0.35
        filler_penalty = min(0.4, filler_count * 0.08)
        fluency_score = max(0.0, 1.0 - filler_penalty)
        align_score = (
            0.95
            if alignment_status in ("GOOD_ELABORATION", "NO_SLIDE")
            else (0.35 if alignment_status == "PARROT_READING" else 0.45)
        )
        return (pitch_expressiveness, wpm_score, gaze_score, gesture_energy, align_score, fluency_score)

    def explain_channel_contributions(
        self,
        pitch_expressiveness: float,
        wpm: float,
        filler_count: int,
        gaze_zone: str,
        gesture_energy: float,
        alignment_status: str,
    ) -> dict[str, float]:
        """Return signed percentage-point contribution of each modality relative to a 0.65 baseline."""
        pitch_expr, wpm_score, gaze_score, gest_e, align_score, fluency_score = self._normalize_features(
            pitch_expressiveness, wpm, filler_count, gaze_zone, gesture_energy, alignment_status
        )
        baseline = 0.65
        if self._model is not None:
            try:
                feats = np.array([[pitch_expr, wpm_score, gaze_score, gest_e, align_score, fluency_score]])
                full_pred = float(self._model.predict(feats)[0])
                names = ["prosody", "pacing", "gaze", "gesture", "slide_alignment", "fluency"]
                base_vals = [baseline, baseline, baseline, baseline, baseline, 1.0]
                out: dict[str, float] = {}
                for idx, (name, bval) in enumerate(zip(names, base_vals)):
                    cf = feats.copy()
                    cf[0, idx] = bval
                    cf_pred = float(self._model.predict(cf)[0])
                    out[name] = round((full_pred - cf_pred) * 100.0, 2)
                return out
            except Exception:
                pass
        weights = {
            "prosody": (pitch_expr - baseline) * 22.0,
            "pacing": (wpm_score - baseline) * 18.0,
            "gaze": (gaze_score - baseline) * 24.0,
            "gesture": (gest_e - baseline) * 12.0,
            "slide_alignment": (align_score - baseline) * 24.0,
            "fluency": (fluency_score - 1.0) * 15.0,
        }
        return {k: round(float(v), 2) for k, v in weights.items()}

    def predict_with_uncertainty(
        self,
        pitch_expressiveness: float,
        wpm: float,
        filler_count: int,
        gaze_zone: str,
        gesture_energy: float,
        alignment_status: str,
        recent_history: Optional[list[float]] = None,
    ) -> tuple[float, float, float, AudienceState]:
        """Return (engagement, conformal_low_90, conformal_high_90, audience_state)."""
        eng, state = self.score_live_engagement(
            pitch_expressiveness, wpm, filler_count, gaze_zone, gesture_energy, alignment_status, recent_history
        )
        low = round(max(0.05, eng - self._conformal_q90), 3)
        high = round(min(0.99, eng + self._conformal_q90), 3)
        return eng, low, high, state

    def score_live_engagement(
        self,
        pitch_expressiveness: float,
        wpm: float,
        filler_count: int,
        gaze_zone: str,
        gesture_energy: float,
        alignment_status: str,
        recent_history: Optional[list[float]] = None,
    ) -> tuple[float, AudienceState]:
        pitch_expr, wpm_score, gaze_score, gest_e, align_score, fluency_score = self._normalize_features(
            pitch_expressiveness, wpm, filler_count, gaze_zone, gesture_energy, alignment_status
        )
        filler_penalty = 1.0 - fluency_score

        if self._model is not None:
            try:
                feats = np.array([[pitch_expr, wpm_score, gaze_score, gest_e, align_score, fluency_score]])
                pred = float(self._model.predict(feats)[0])
                raw_eng = float(np.clip(pred, 0.1, 0.98))
            except Exception:
                raw_eng = self._weighted_score(pitch_expr, wpm_score, gaze_score, gest_e, align_score, filler_penalty)
        else:
            raw_eng = self._weighted_score(pitch_expr, wpm_score, gaze_score, gest_e, align_score, filler_penalty)

        # Temporal sliding-window smoothing (65% current frame + 35% recent 5-frame history)
        if recent_history is not None:
            if len(recent_history) > 0:
                prev_avg = float(np.mean(recent_history[-5:]))
                engagement = float(np.clip(0.65 * raw_eng + 0.35 * prev_avg, 0.1, 0.98))
            else:
                engagement = raw_eng
        else:
            if len(self._eng_window) > 0:
                prev_avg = float(np.mean(self._eng_window))
                engagement = float(np.clip(0.65 * raw_eng + 0.35 * prev_avg, 0.1, 0.98))
            else:
                engagement = raw_eng
            self._eng_window.append(raw_eng)

        if alignment_status == "PARROT_READING" or pitch_expressiveness < 0.25:
            state: AudienceState = "drowsy" if engagement < 0.52 else "checking_phone"
        elif engagement >= 0.78:
            state = "nodding"
        elif engagement >= 0.58:
            state = "taking_notes"
        else:
            state = "checking_phone"

        return round(engagement, 3), state

    @staticmethod
    def _weighted_score(pitch_expr: float, wpm_score: float, gaze_score: float, gesture_energy: float, align_score: float, filler_penalty: float) -> float:
        raw = 0.22 * pitch_expr + 0.20 * wpm_score + 0.24 * gaze_score + 0.12 * gesture_energy + 0.22 * align_score - filler_penalty
        if gaze_score < 0.5 and align_score < 0.5:
            raw -= 0.12
        return float(np.clip(raw, 0.12, 0.98))

    @staticmethod
    def classify_quadrant(delivery_score: float, content_score: float) -> tuple[QuadrantType, str, str]:
        if delivery_score >= 65.0 and content_score >= 65.0:
            return (
                "MASTER",
                "Sẵn sàng Bảo vệ / Gọi vốn (Tốt cả Phong thái & Nội dung)",
                "Bạn làm chủ sân khấu tốt, giọng nói có điểm nhấn và lập luận có số liệu chứng minh rõ ràng.",
            )
        if delivery_score >= 65.0 and content_score < 65.0:
            return (
                "EMPTY_PITCH",
                "Nguy cơ 'Chém gió' (Phong thái tốt nhưng Nội dung mỏng)",
                "Bạn nói trôi chảy và tự tin, nhưng tỷ lệ bằng chứng/số liệu thấp hoặc có mâu thuẫn với báo cáo.",
            )
        if delivery_score < 65.0 and content_score >= 65.0:
            return (
                "HIDDEN_GEM",
                "Giỏi Chuyên môn nhưng Mất điểm Truyền đạt",
                "Nội dung kỹ thuật chắc chắn, nhưng giọng nói còn đều/nhanh hoặc thiếu giao tiếp ánh mắt với Hội đồng.",
            )
        return (
            "NEEDS_WORK",
            "Cần Luyện lại Cấu trúc Slide & Phong thái",
            "Cả phần truyền đạt lẫn mật độ bằng chứng đều cần cải thiện trước khi ra Hội đồng chính thức.",
        )

    @staticmethod
    def load_benchmark_metrics() -> dict:
        if METRICS_PATH.exists():
            try:
                return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {}
