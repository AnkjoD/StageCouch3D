"""Video Ingestion Service: Extracts 16kHz PCM audio + sampled frames via ffmpeg and runs full StageCoach 3D pipeline."""

from pathlib import Path
import subprocess
import tempfile
from typing import TYPE_CHECKING
import cv2
import numpy as np

from app.schemas import XAIEvent
from app.services.multimodal_fusion import MultimodalFusionScorer

if TYPE_CHECKING:
    from app.main import ActiveSession


def ingest_video_into_session(
    sess: "ActiveSession",
    video_path: Path,
    fusion_scorer: MultimodalFusionScorer,
    start_sec: float = 0.0,
    max_duration_sec: float = 75.0,
    chunk_sec: float = 5.0,
) -> None:
    """Decode a real talk video (.mp4/.webm) and feed audio + frames through all StageCoach 3D analyzers."""
    sess.transcript_chunks.clear()
    sess.engagement_history.clear()
    sess.wpm_history.clear()
    sess.xai_events.clear()
    sess.gaze_center_hits = 0
    sess.gaze_total_hits = 0
    sess.total_fillers = 0
    sess.elapsed_sec = 0.0

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        pcm_path = tmp_root / "audio.pcm"
        frame_pattern = str(tmp_root / "frame_%03d.jpg")

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-ss",
                str(start_sec),
                "-t",
                str(max_duration_sec),
                "-i",
                str(video_path),
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "s16le",
                str(pcm_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-ss",
                str(start_sec),
                "-t",
                str(max_duration_sec),
                "-i",
                str(video_path),
                "-vf",
                f"fps={1.0 / chunk_sec},scale=960:-2",
                frame_pattern,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        pcm_all = np.frombuffer(pcm_path.read_bytes(), dtype=np.int16)
        sr = 16000
        samples_per_chunk = int(sr * chunk_sec)
        n_chunks = max(1, int(np.ceil(pcm_all.size / float(samples_per_chunk))))
        slide_count = len(sess.slides_service.slides)

        for idx in range(n_chunks):
            start_i = idx * samples_per_chunk
            pcm_chunk = pcm_all[start_i : start_i + samples_per_chunk]
            if pcm_chunk.size < int(sr * 0.5):
                continue
            dur = pcm_chunk.size / float(sr)
            sess.elapsed_sec += dur

            if slide_count > 0:
                sess.current_slide_idx = min(slide_count - 1, int((idx / max(n_chunks, 1)) * slide_count))

            frame_file = tmp_root / f"frame_{idx + 1:03d}.jpg"
            if frame_file.exists():
                frame = cv2.imread(str(frame_file))
                if frame is not None:
                    vres = sess.vision.analyze_frame(frame)
                    if vres.head_yaw_deg == 0.0 and vres.head_pitch_deg == 0.0:
                        right_crop = frame[:, frame.shape[1] // 2 :]
                        if right_crop.size > 0:
                            upscaled = cv2.resize(right_crop, (0, 0), fx=2.0, fy=2.0)
                            vres = sess.vision.analyze_frame(upscaled)
                    sess.latest_delivery.gaze_zone = vres.gaze_zone
                    sess.latest_delivery.head_yaw_deg = vres.head_yaw_deg
                    sess.latest_delivery.head_pitch_deg = vres.head_pitch_deg
                    sess.latest_delivery.head_roll_deg = vres.head_roll_deg
                    sess.latest_delivery.gesture_state = vres.gesture_state
                    sess.latest_delivery.gesture_energy = vres.gesture_energy
                    sess.gaze_total_hits += 1
                    if vres.gaze_zone in ("AUDIENCE_CENTER", "AUDIENCE_SIDES"):
                        sess.gaze_center_hits += 1

            pros = sess.audio_dsp.analyze(pcm_chunk)
            sess.latest_delivery.f0_mean_hz = pros.f0_mean_hz
            sess.latest_delivery.f0_std_hz = pros.f0_std_hz
            sess.latest_delivery.pitch_expressiveness = pros.pitch_expressiveness
            sess.latest_delivery.rms_db = pros.rms_db
            sess.latest_delivery.jitter_pct = pros.jitter_pct
            sess.latest_delivery.shimmer_pct = pros.shimmer_pct
            sess.latest_delivery.pause_ratio = pros.pause_ratio

            asr_res = sess.asr.transcribe_chunk(pcm_chunk, dur, sess.language)
            if asr_res.text:
                sess.transcript_chunks.append(asr_res.text)
                sess.latest_delivery.wpm = asr_res.wpm
                sess.latest_delivery.filler_count += asr_res.filler_count
                sess.latest_delivery.recent_fillers = asr_res.fillers_found
                sess.total_fillers += asr_res.filler_count
                sess.wpm_history.append(asr_res.wpm)

            recent_text = " ".join(sess.transcript_chunks[-3:])
            align = sess.slides_service.evaluate_alignment(recent_text, sess.current_slide_idx)
            if align.status == "PARROT_READING":
                sess.xai_events.append(
                    XAIEvent(
                        timestamp_sec=round(sess.elapsed_sec, 1),
                        category="PARROT_READING",
                        severity="high",
                        title=f"Đọc vẹt nguyên chữ trên Slide {sess.current_slide_idx + 1}",
                        transcript_excerpt=recent_text[:120],
                        observation=f"Độ trùng khớp câu chữ với Slide {sess.current_slide_idx + 1} đạt {int(align.rouge_l_overlap * 100)}%.",
                        impact="Khán giả tự đọc slide nhanh hơn bạn nói, làm giảm uy tín thuyết trình.",
                        suggestion="Chỉ giữ từ khóa trên slide và dùng ngôn ngữ tự nhiên để giải thích ví dụ thực tế.",
                    )
                )

            eng, _ = fusion_scorer.score_live_engagement(
                pitch_expressiveness=sess.latest_delivery.pitch_expressiveness,
                wpm=sess.latest_delivery.wpm,
                filler_count=sess.latest_delivery.filler_count,
                gaze_zone=sess.latest_delivery.gaze_zone,
                gesture_energy=sess.latest_delivery.gesture_energy,
                alignment_status=align.status,
                recent_history=sess.engagement_history[-5:],
            )
            sess.engagement_history.append(eng)
