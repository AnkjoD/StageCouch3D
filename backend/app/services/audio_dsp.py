"""Real-time Speech Signal Processing (DSP) for Prosody, Pitch F0, Energy, Jitter & Shimmer."""

from dataclasses import dataclass
import numpy as np


@dataclass
class ProsodyResult:
    f0_mean_hz: float
    f0_std_hz: float
    pitch_expressiveness: float
    rms_db: float
    jitter_pct: float
    shimmer_pct: float
    pause_ratio: float
    alerts: list[str]
    f0_semitone_std: float = 0.0


class AudioProsodyAnalyzer:
    """Computes fundamental frequency (F0), energy, pause ratio, and voice tremor."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate
        self.min_f0 = 75.0
        self.max_f0 = 400.0

    def analyze(self, pcm: np.ndarray) -> ProsodyResult:
        if pcm.size == 0:
            return ProsodyResult(0.0, 0.0, 0.5, -60.0, 0.0, 0.0, 1.0, [])

        if pcm.dtype == np.int16:
            audio = pcm.astype(np.float32) / 32768.0
        else:
            audio = pcm.astype(np.float32)

        frame_len = int(0.030 * self.sample_rate)  # 30ms frames
        hop_len = int(0.015 * self.sample_rate)    # 15ms hop
        if audio.size < frame_len:
            audio = np.pad(audio, (0, frame_len - audio.size))

        rms_values = []
        f0_values = []
        peak_amps = []

        min_lag = max(1, int(self.sample_rate / self.max_f0))
        max_lag = max(min_lag + 1, int(self.sample_rate / self.min_f0))

        for start in range(0, audio.size - frame_len + 1, hop_len):
            frame = audio[start : start + frame_len]
            rms = float(np.sqrt(np.mean(frame ** 2) + 1e-12))
            rms_db = 20.0 * np.log10(rms + 1e-9)
            rms_values.append(rms_db)

            if rms_db > -38.0:
                # Normalized autocorrelation for F0 estimation
                centered = frame - np.mean(frame)
                energy = float(np.dot(centered, centered))
                if energy > 1e-7:
                    acf = np.correlate(centered, centered, mode="full")[frame_len - 1 :]
                    acf_norm = acf / (energy + 1e-9)
                    search_slice = acf_norm[min_lag : min(max_lag, acf_norm.size)]
                    if search_slice.size > 0:
                        best_idx = int(np.argmax(search_slice))
                        peak_val = float(search_slice[best_idx])
                        if peak_val > 0.35:
                            lag = min_lag + best_idx
                            f0_values.append(self.sample_rate / float(lag))
                            peak_amps.append(float(np.max(np.abs(frame))))

        total_frames = max(1, len(rms_values))
        voiced_frames = len(f0_values)
        pause_ratio = float(1.0 - (voiced_frames / total_frames))
        mean_rms_db = float(np.mean(rms_values)) if rms_values else -60.0

        alerts: list[str] = []
        if voiced_frames >= 4:
            f0_arr = np.array(f0_values, dtype=np.float32)
            # eGeMAPS logarithmic semitone scale relative to 27.5 Hz (A0) + octave-jump outlier rejection
            st_arr = 12.0 * np.log2(np.maximum(f0_arr, 27.5) / 27.5)
            st_med = float(np.median(st_arr))
            inliers = np.abs(st_arr - st_med) <= 10.0
            f0_clean = f0_arr[inliers] if int(np.sum(inliers)) >= 4 else f0_arr
            st_clean = st_arr[inliers] if int(np.sum(inliers)) >= 4 else st_arr

            f0_mean = float(np.mean(f0_clean))
            f0_std = float(np.std(f0_clean))
            f0_st_std = float(np.std(st_clean))
            # Gender-unbiased expressiveness: ~3.8 semitones SD is expressive, < 1.35 ST is monotone
            pitch_expr = float(np.clip(f0_st_std / 3.8, 0.05, 1.0))

            periods = 1.0 / np.maximum(f0_clean, 1.0)
            jitter_pct = float(np.mean(np.abs(np.diff(periods))) / (np.mean(periods) + 1e-9) * 100.0) if periods.size >= 2 else 0.0

            amp_arr = np.array(peak_amps, dtype=np.float32)
            shimmer_pct = float(np.mean(np.abs(np.diff(amp_arr))) / (np.mean(amp_arr) + 1e-9) * 100.0) if amp_arr.size >= 2 else 0.0

            if f0_st_std < 1.35 and voiced_frames >= 8:
                alerts.append("MONOTONE_VOICE")
            if jitter_pct > 3.5 or shimmer_pct > 14.0:
                alerts.append("VOICE_TREMOR")
        else:
            f0_mean = 0.0
            f0_std = 0.0
            f0_st_std = 0.0
            pitch_expr = 0.35
            jitter_pct = 0.0
            shimmer_pct = 0.0

        return ProsodyResult(
            f0_mean_hz=round(f0_mean, 2),
            f0_std_hz=round(f0_std, 2),
            pitch_expressiveness=round(pitch_expr, 3),
            rms_db=round(mean_rms_db, 2),
            jitter_pct=round(jitter_pct, 2),
            shimmer_pct=round(shimmer_pct, 2),
            pause_ratio=round(pause_ratio, 3),
            alerts=alerts,
            f0_semitone_std=round(f0_st_std, 2),
        )
