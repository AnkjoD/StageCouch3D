"""Streaming ASR & Disfluency (WPM, Fillers, Stutters) Engine with VAD & Anti-Hallucination."""

import os
import re
from dataclasses import dataclass
from typing import Optional
import numpy as np


FILLER_PATTERNS = [
    r"\bờ+\b",
    r"\bà+\b",
    r"\bừm+\b",
    r"\bkiểu như\b",
    r"\bthì là\b",
    r"\bnghĩa là\b",
    r"\bcái gọi là\b",
    r"\buh+\b",
    r"\bum+\b",
    r"\blike\b",
]
STUTTER_PATTERN = re.compile(r"\b(\w+)\s+\1\b", re.IGNORECASE | re.UNICODE)

# Common Whisper hallucinations produced on silent or noisy Vietnamese/English chunks
HALLUCINATION_PATTERNS = [
    r"cảm ơn các bạn đã xem",
    r"cảm ơn đã theo dõi",
    r"hãy đăng ký kênh",
    r"đăng ký kênh",
    r"subscribe",
    r"thank you for watching",
    r"thanks for watching",
    r"subtitles by",
    r"^\s*\[?\s*âm nhạc\s*\]?\s*$",
    r"^\s*\[?\s*music\s*\]?\s*$",
]


@dataclass
class ASRResult:
    text: str
    wpm: float
    filler_count: int
    fillers_found: list[str]
    alerts: list[str]
    articulation_wpm: float = 0.0


class StreamingASREngine:
    """Wraps faster-whisper (CPU int8 safe default) + Vietnamese/EN disfluency detection."""

    def __init__(self, model_size: Optional[str] = None, language: str = "vi") -> None:
        self.model_size = model_size or os.getenv("STAGECOACH_WHISPER_MODEL", "tiny")
        self.language = language
        self._model = None
        self._load_attempted = False

    @staticmethod
    def _rms_db(audio: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(audio * audio) + 1e-12))
        return float(20.0 * np.log10(rms + 1e-9))

    @staticmethod
    def _is_hallucination(text: str) -> bool:
        low = text.strip().lower()
        if not low:
            return True
        if re.search(r"(\b\w+\b)(?:\s+\1){3,}", low, flags=re.UNICODE):
            return True
        if re.search(r"(?:\b[a-zà-ỹ]\b[\s,]*){5,}", low, flags=re.UNICODE):
            return True
        return any(re.search(pat, low, flags=re.IGNORECASE | re.UNICODE) for pat in HALLUCINATION_PATTERNS)

    def _ensure_model(self) -> None:
        if self._load_attempted:
            return
        self._load_attempted = True
        try:
            import torch
            from faster_whisper import WhisperModel

            device = "cuda" if torch.cuda.is_available() else "cpu"
            compute_type = "float16" if device == "cuda" else "int8"
            try:
                self._model = WhisperModel(self.model_size, device=device, compute_type=compute_type)
            except Exception:
                if self.model_size != "tiny":
                    self._model = WhisperModel("tiny", device=device, compute_type=compute_type)
                elif device == "cuda":
                    self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
                else:
                    raise
        except Exception:
            self._model = None

    def transcribe_chunk(
        self,
        pcm: np.ndarray,
        duration_sec: float,
        language: Optional[str] = None,
        context_keywords: Optional[str] = None,
    ) -> ASRResult:
        if pcm.size == 0 or duration_sec <= 0.1:
            return ASRResult("", 0.0, 0, [], [])

        audio = pcm.astype(np.float32) / 32768.0 if pcm.dtype == np.int16 else pcm.astype(np.float32)
        # Energy Gate: skip silence / background fan hiss (< -42 dB) before invoking Whisper
        if self._rms_db(audio) < -42.0:
            return ASRResult("", 0.0, 0, [], [])

        self._ensure_model()
        text = ""
        if self._model is not None:
            prompt_hint = context_keywords.strip()[:220] if context_keywords else None
            try:
                try:
                    segments, _ = self._model.transcribe(
                        audio,
                        language=language or self.language,
                        initial_prompt=prompt_hint,
                        vad_filter=True,
                        vad_parameters={"min_silence_duration_ms": 350},
                        beam_size=2,
                        condition_on_previous_text=False,
                    )
                except Exception:
                    segments, _ = self._model.transcribe(
                        audio,
                        language=language or self.language,
                        initial_prompt=prompt_hint,
                        vad_filter=False,
                        beam_size=1,
                        condition_on_previous_text=False,
                    )
                kept: list[str] = []
                for seg in segments:
                    seg_text = seg.text.strip()
                    if not seg_text:
                        continue
                    if getattr(seg, "no_speech_prob", 0.0) > 0.65:
                        continue
                    if getattr(seg, "avg_logprob", 0.0) < -1.15:
                        continue
                    if self._is_hallucination(seg_text):
                        continue
                    kept.append(seg_text)
                text = " ".join(kept).strip()
            except Exception:
                text = ""

        # Estimate pause_ratio from 30ms energy frames so articulation_wpm ignores dramatic pauses
        frame_len = 480
        n_frames = max(1, audio.size // frame_len)
        active = 0
        for i in range(n_frames):
            fr = audio[i * frame_len : (i + 1) * frame_len]
            if self._rms_db(fr) > -38.0:
                active += 1
        est_pause_ratio = 1.0 - (active / float(n_frames))
        return self.analyze_text(text, duration_sec, pause_ratio=est_pause_ratio)

    def analyze_text(self, text: str, duration_sec: float, pause_ratio: float = 0.0) -> ASRResult:
        cleaned = text.strip()
        if not cleaned or self._is_hallucination(cleaned):
            return ASRResult("", 0.0, 0, [], [])

        words = cleaned.split()
        wpm = (len(words) / max(duration_sec, 0.5)) * 60.0
        voiced_sec = max(duration_sec * (1.0 - min(max(pause_ratio, 0.0), 0.75)), 0.4)
        art_wpm = (len(words) / voiced_sec) * 60.0

        fillers_found: list[str] = []
        lowered = cleaned.lower()
        for pat in FILLER_PATTERNS:
            matches = re.findall(pat, lowered, flags=re.UNICODE)
            fillers_found.extend(matches)

        stutters = STUTTER_PATTERN.findall(lowered)
        fillers_found.extend([f"{s} {s}" for s in stutters])

        alerts: list[str] = []
        if wpm > 175.0 or (art_wpm > 205.0 and len(words) >= 6):
            alerts.append("SPEAKING_TOO_FAST")
        elif 0.0 < wpm < 80.0 and art_wpm < 95.0 and len(words) >= 5:
            alerts.append("SPEAKING_TOO_SLOW")
        if len(fillers_found) >= 3:
            alerts.append("FILLER_SPIKE")

        return ASRResult(
            text=cleaned,
            wpm=round(wpm, 1),
            filler_count=len(fillers_found),
            fillers_found=fillers_found[:10],
            alerts=alerts,
            articulation_wpm=round(art_wpm, 1),
        )
