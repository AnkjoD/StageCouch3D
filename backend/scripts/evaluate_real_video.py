"""Download a real FOSDEM 2025 CS talk (video + PDF slides + abstract) and run StageCoach 3D end-to-end."""

import json
from pathlib import Path
import re
import sys
import fitz  # PyMuPDF
from fastapi.testclient import TestClient
import httpx

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402


REAL_TALK_DIR = BACKEND_DIR / "app" / "sample_data" / "real_talk"
REAL_TALK_DIR.mkdir(parents=True, exist_ok=True)

EVENT_URL = "https://fosdem.org/2025/schedule/event/fosdem-2025-5224-finding-anomalies-in-the-debian-packaging-system-to-detect-supply-chain-attacks/"
SLIDES_URL = "https://fosdem.org/2025/events/attachments/fosdem-2025-5224-finding-anomalies-in-the-debian-packaging-system-to-detect-supply-chain-attacks/slides/238439/FOSDEM_Li_waOUpyu.pdf"
VIDEO_URL = "https://video.fosdem.org/2025/h2215/fosdem-2025-5224-finding-anomalies-in-the-debian-packaging-system-to-detect-supply-chain-attacks.av1.webm"

SLIDES_PATH = REAL_TALK_DIR / "fosdem_slides.pdf"
VIDEO_PATH = REAL_TALK_DIR / "fosdem_talk.webm"
REPORT_PATH = REAL_TALK_DIR / "fosdem_report.pdf"
RESULT_JSON_PATH = REAL_TALK_DIR / "last_evaluation_report.json"


def ensure_assets() -> None:
    with httpx.Client(follow_redirects=True, timeout=120.0) as client:
        if not SLIDES_PATH.exists():
            print(f"Downloading slides -> {SLIDES_PATH.name}...")
            SLIDES_PATH.write_bytes(client.get(SLIDES_URL).content)

        if not VIDEO_PATH.exists():
            print(f"Downloading video -> {VIDEO_PATH.name} (~30.8 MB)...")
            with client.stream("GET", VIDEO_URL) as r:
                r.raise_for_status()
                with VIDEO_PATH.open("wb") as f:
                    for chunk in r.iter_bytes(chunk_size=65536):
                        f.write(chunk)

        if not REPORT_PATH.exists():
            print(f"Creating abstract report PDF -> {REPORT_PATH.name}...")
            html = client.get(EVENT_URL).text
            paras = re.findall(r"<p>(.*?)</p>", html, flags=re.DOTALL)
            clean_paras = [re.sub(r"<[^>]+>", "", p).strip() for p in paras]
            abstract = "\n\n".join(p for p in clean_paras if len(p.split()) >= 8)[:3000]
            if not abstract:
                abstract = (
                    "Finding anomalies in the Debian packaging system to detect supply chain attacks. "
                    "We analyze Debian package metadata and maintainer upload patterns to identify anomalous behavior."
                )
            doc = fitz.open()
            page = doc.new_page()
            page.insert_textbox(fitz.Rect(50, 50, 545, 780), abstract, fontsize=11)
            doc.save(str(REPORT_PATH))
            doc.close()


def main() -> None:
    ensure_assets()
    client = TestClient(app)

    with SLIDES_PATH.open("rb") as sf, REPORT_PATH.open("rb") as rf:
        create_res = client.post(
            "/api/sessions",
            data={"mode": "defense_hall", "language": "en", "use_sample": "false"},
            files={
                "slides_pdf": ("fosdem_slides.pdf", sf, "application/pdf"),
                "report_pdf": ("fosdem_report.pdf", rf, "application/pdf"),
            },
        )
    create_res.raise_for_status()
    sess_info = create_res.json()
    sid = sess_info["session_id"]
    print(f"Created session {sid} | Slides: {sess_info['slide_count']} | Warnings: {len(sess_info['slide_warnings'])}")

    print("Running full pipeline (ffmpeg -> Vision3D -> AudioDSP -> Faster-Whisper -> SlideAlignment -> Fusion -> ContentCritic)...")
    with VIDEO_PATH.open("rb") as vf:
        eval_res = client.post(
            f"/api/sessions/{sid}/upload-video",
            data={"start_sec": "120", "max_duration_sec": "75"},
            files={"video_file": ("fosdem_talk.webm", vf, "video/webm")},
        )
    eval_res.raise_for_status()
    report = eval_res.json()

    RESULT_JSON_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== REAL VIDEO EVALUATION SUMMARY ===")
    print(f"Overall: {report['overall_score']} | Delivery: {report['delivery_score']} | Content: {report['content_score']}")
    print(f"Quadrant: {report['quadrant']} ({report['quadrant_label']})")
    print(f"WPM: {report['total_wpm']} | Eye Contact: {report['audience_eye_contact_pct']}% | Claims: {report['claim_count']} | Evidence: {report['evidence_count']} | Contradictions: {report['contradiction_count']}")
    print(f"Channel Contributions: {report['channel_contributions']}")
    print(f"Transcript ({len(report['full_transcript'])} chars): {report['full_transcript'][:240]}...")
    print(f"Saved full JSON -> {RESULT_JSON_PATH}")


if __name__ == "__main__":
    main()
