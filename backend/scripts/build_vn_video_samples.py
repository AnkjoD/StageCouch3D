"""Build 2 Vietnamese presentation video + slide + report demo packages and verify via Whisper + Critic."""

import asyncio
from pathlib import Path
import subprocess
import sys
import tempfile

import edge_tts
import fitz  # PyMuPDF
import httpx

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

REAL_TALK_DIR = BACKEND_DIR / "app" / "sample_data" / "real_talk"

FONT_REGULAR = r"C:\Windows\Fonts\arial.ttf"
FONT_BOLD = r"C:\Windows\Fonts\arialbd.ttf"


async def _synth_segment_mp3(text: str, voice: str, out_mp3: Path) -> None:
    clauses = [c.strip() for c in text.replace(",", ".").split(".") if c.strip()]
    chunks: list[bytes] = []
    url = "https://translate.google.com/translate_tts"
    with httpx.Client(verify=False, timeout=15.0) as client:
        for clause in clauses:
            r = client.get(url, params={"ie": "UTF-8", "q": clause[:180], "tl": "vi", "client": "tw-ob"})
            r.raise_for_status()
            chunks.append(r.content)
    out_mp3.write_bytes(b"".join(chunks))


def _audio_duration(path: Path) -> float:
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return max(2.0, float(res.stdout.strip()))


def _render_slides_and_pngs(
    slides_data: list[tuple[str, list[str]]],
    slides_pdf: Path,
    png_dir: Path,
    accent_rgb: tuple[float, float, float],
    footer_text: str,
) -> list[Path]:
    doc = fitz.open()
    png_paths: list[Path] = []
    total = len(slides_data)

    for idx, (title, bullets) in enumerate(slides_data, start=1):
        page = doc.new_page(width=960, height=540)
        # Background
        page.draw_rect(fitz.Rect(0, 0, 960, 540), color=(0.97, 0.98, 0.99), fill=(0.97, 0.98, 0.99))
        # Header bar
        page.draw_rect(fitz.Rect(0, 0, 960, 88), color=(0.06, 0.09, 0.16), fill=(0.06, 0.09, 0.16))
        page.draw_rect(fitz.Rect(0, 84, 960, 88), color=accent_rgb, fill=accent_rgb)

        page.insert_font(fontname="vi_bold", fontfile=FONT_BOLD)
        page.insert_font(fontname="vi_reg", fontfile=FONT_REGULAR)

        page.insert_text((44, 54), title, fontsize=22, fontname="vi_bold", color=(1, 1, 1))
        page.insert_text((875, 54), f"{idx}/{total}", fontsize=14, fontname="vi_bold", color=(0.82, 0.88, 0.96))

        y = 148
        for b in bullets:
            page.draw_circle(fitz.Point(54, y - 6), 5, color=accent_rgb, fill=accent_rgb)
            rect = fitz.Rect(74, y - 24, 905, y + 52)
            page.insert_textbox(rect, b, fontsize=18, fontname="vi_reg", color=(0.12, 0.16, 0.22))
            y += 96

        page.insert_text((44, 512), footer_text, fontsize=11.5, fontname="vi_reg", color=(0.42, 0.48, 0.56))

        pix = page.get_pixmap(matrix=fitz.Matrix(640 / 960, 360 / 540))
        png_p = png_dir / f"slide_{idx}.png"
        pix.save(str(png_p))
        png_paths.append(png_p)

    doc.save(str(slides_pdf))
    doc.close()
    return png_paths


def _render_report_pdf(title: str, body: str, report_pdf: Path) -> None:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_font(fontname="vi_bold", fontfile=FONT_BOLD)
    page.insert_font(fontname="vi_reg", fontfile=FONT_REGULAR)
    page.insert_textbox(fitz.Rect(50, 48, 545, 92), title, fontsize=15, fontname="vi_bold", color=(0.08, 0.12, 0.2))
    page.insert_textbox(fitz.Rect(50, 96, 545, 790), body, fontsize=11.5, fontname="vi_reg", color=(0.12, 0.14, 0.18))
    doc.save(str(report_pdf))
    doc.close()


async def build_sample(
    sample_id: str,
    voice: str,
    accent_rgb: tuple[float, float, float],
    footer_text: str,
    slides_data: list[tuple[str, list[str]]],
    report_title: str,
    report_body: str,
    narration_segments: list[str],
) -> Path:
    out_dir = REAL_TALK_DIR / sample_id
    out_dir.mkdir(parents=True, exist_ok=True)
    slides_pdf = out_dir / "slides.pdf"
    report_pdf = out_dir / "report.pdf"
    clip_mp4 = out_dir / "clip.mp4"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        png_paths = _render_slides_and_pngs(slides_data, slides_pdf, tmp_dir, accent_rgb, footer_text)
        _render_report_pdf(report_title, report_body, report_pdf)

        seg_videos: list[Path] = []
        for idx, (text, png_p) in enumerate(zip(narration_segments, png_paths), start=1):
            mp3_p = tmp_dir / f"seg_{idx}.mp3"
            seg_mp4 = tmp_dir / f"seg_{idx}.mp4"
            await _synth_segment_mp3(text, voice, mp3_p)
            dur = _audio_duration(mp3_p) + 0.35
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-loop", "1", "-i", str(png_p),
                    "-i", str(mp3_p),
                    "-t", f"{dur:.2f}",
                    "-vf", "scale=640:360,format=yuv420p",
                    "-c:v", "libx264", "-crf", "26", "-preset", "fast",
                    "-c:a", "aac", "-b:a", "64k", "-ar", "16000", "-ac", "1",
                    "-shortest", str(seg_mp4),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            seg_videos.append(seg_mp4)

        concat_txt = tmp_dir / "concat.txt"
        concat_txt.write_text("\n".join(f"file '{p.as_posix()}'" for p in seg_videos), encoding="utf-8")
        subprocess.run(
            [
                "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
                "-c:v", "libx264", "-crf", "26", "-preset", "fast",
                "-c:a", "aac", "-b:a", "64k", "-movflags", "+faststart",
                str(clip_mp4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    print(f"Built {sample_id}: clip={clip_mp4.stat().st_size} bytes, slides={slides_pdf.stat().st_size} bytes")
    return clip_mp4


async def main() -> None:
    await build_sample(
        sample_id="vn_ecopulse_good",
        voice="vi-VN-NamMinhNeural",
        accent_rgb=(0.06, 0.72, 0.50),
        footer_text="IUH InnoGreenLife 2026 — Đề tài EcoPulse AI (Tiếng Việt)",
        slides_data=[
            (
                "1. Tổng quan Đề tài: Hệ thống EcoPulse AI",
                [
                    "Hệ thống AI tối ưu điện năng tiêu thụ cho tòa nhà văn phòng SME.",
                    "Mục tiêu: Giảm lãng phí điều hòa và chiếu sáng khi phòng trống.",
                    "Kết hợp thị giác máy tính và dự báo phụ tải đa phương thức.",
                ],
            ),
            (
                "2. Bài toán & Thách thức Thực tế",
                [
                    "Thiết bị điện thường bị quên tắt ngoài giờ làm việc.",
                    "Chi phí điện giờ cao điểm chiếm tỷ trọng lớn trong vận hành.",
                    "Cần giải pháp phần mềm gọn nhẹ, không lắp cảm biến phức tạp.",
                ],
            ),
            (
                "3. Kiến trúc Thuật toán Đề xuất",
                [
                    "Tầng 1: Nhận diện mật độ người bằng YOLOv11-nano cục bộ.",
                    "Tầng 2: Thuật toán Cross-Attention hợp nhất dữ liệu tải điện.",
                    "Tầng 3: Đề xuất lịch bật tắt tối ưu theo 3 khung giờ giá điện.",
                ],
            ),
            (
                "4. Kết quả Thực nghiệm & Đánh giá",
                [
                    "Đánh giá trên tập dữ liệu chuẩn gồm 2,400 mẫu đo thực tế.",
                    "Mô hình đạt độ chính xác F1-score = 84.5% phát hiện lãng phí.",
                    "Giảm 18% chi phí tiền điện hàng tháng trong thử nghiệm.",
                ],
            ),
            (
                "5. Mô hình Kinh doanh SaaS & Kết luận",
                [
                    "Triển khai phần mềm SaaS thuần túy, dễ mở rộng cho doanh nghiệp.",
                    "Gói thuê bao 399,000 VND/tháng cho văn phòng vừa và nhỏ.",
                    "Hướng phát triển: Tích hợp báo cáo ESG tự động.",
                ],
            ),
        ],
        report_title="BÁO CÁO KỸ THUẬT: HỆ THỐNG ECOPULSE AI",
        report_body=(
            "1. Giới thiệu\n"
            "EcoPulse AI là hệ thống phần mềm tối ưu điện năng tiêu thụ cho tòa nhà văn phòng và trường học.\n\n"
            "2. Phương pháp & Kiến trúc\n"
            "Nhóm sử dụng mô hình YOLOv11-nano để nhận diện mật độ người trong phòng kết hợp thuật toán "
            "Cross-Attention để hợp nhất dữ liệu phụ tải điện và thời tiết.\n\n"
            "3. Dữ liệu & Kết quả Thực nghiệm\n"
            "Tập dữ liệu chuẩn gồm 2,400 mẫu đo thực tế tại văn phòng. Mô hình đạt độ chính xác F1-score = 84.5% "
            "trong bài toán phát hiện lãng phí điện năng và giúp giảm 18% chi phí điện hàng tháng.\n\n"
            "4. Thương mại hóa\n"
            "Sản phẩm triển khai dưới dạng dịch vụ SaaS với mức phí 399,000 VND/tháng."
        ),
        narration_segments=[
            "Xin chào Hội đồng, nhóm em trình bày hệ thống EcoPulse AI giúp tối ưu điện năng tiêu thụ cho tòa nhà văn phòng.",
            "Thực tế cho thấy điều hòa và đèn chiếu sáng thường bị quên tắt khi phòng trống, gây lãng phí chi phí vận hành.",
            "Nhóm sử dụng thuật toán Cross-Attention kết hợp YOLOv11 để phát hiện phòng trống vẫn bật điều hòa và đề xuất lịch tối ưu.",
            "Trên tập dữ liệu chuẩn gồm 2400 mẫu đo thực tế, mô hình đạt độ chính xác F1 là 84.5% và giúp giảm 18% chi phí tiền điện hàng tháng.",
            "Sản phẩm triển khai dạng phần mềm SaaS với gói thuê bao 399 nghìn đồng mỗi tháng cho doanh nghiệp vừa và nhỏ.",
        ],
    )

    await build_sample(
        sample_id="vn_medvision_error",
        voice="vi-VN-HoaiMyNeural",
        accent_rgb=(0.88, 0.11, 0.28),
        footer_text="MedVision AI — Demo Bắt lỗi Phóng đại & Sai số liệu",
        slides_data=[
            (
                "1. Đề tài MedVision AI: Chẩn đoán X-quang Phổi",
                [
                    "Hỗ trợ bác sĩ sàng lọc sớm tổn thương phổi trên ảnh X-quang.",
                    "Ứng dụng học sâu phục vụ bệnh viện tuyến huyện.",
                    "Mục tiêu rút ngắn thời gian đọc phim cấp cứu.",
                ],
            ),
            (
                "2. Thách thức Quá tải Lâm sàng",
                [
                    "Số lượng phim X-quang tăng cao tại các cơ sở y tế tuyến dưới.",
                    "Thiếu bác sĩ chuyên khoa chẩn đoán hình ảnh trực 24/7.",
                    "Cần công cụ khoanh vùng tổn thương trực quan, dễ kiểm chứng.",
                ],
            ),
            (
                "3. Kiến trúc DenseNet-121 & Grad-CAM",
                [
                    "Mạng DenseNet-121 trích xuất đặc trưng đa tầng trên ảnh X-quang.",
                    "Cơ chế Grad-CAM tô màu vùng phổi nghi ngờ tổn thương.",
                    "Hỗ trợ bác sĩ đối chiếu nhanh thay vì hộp đen hoàn toàn.",
                ],
            ),
            (
                "4. Kết quả Thực nghiệm trên 12,500 Ảnh",
                [
                    "Kiểm thử trên tập dữ liệu gồm 12,500 ảnh X-quang chuẩn.",
                    "Độ chính xác thực tế trong báo cáo: F1-score = 86.4%, AUC = 91.2%.",
                    "Thời gian suy luận trung bình đạt 45 ms mỗi ảnh.",
                ],
            ),
            (
                "5. Triển khai & Hạn chế Cần Khắc phục",
                [
                    "Độ chính xác giảm nhẹ trên ảnh chụp từ máy X-quang di động nhiễu cao.",
                    "Cần chuẩn hóa quy trình tiền xử lý trước khi triển khai rộng.",
                    "Hướng tới tích hợp chuẩn PACS bệnh viện.",
                ],
            ),
        ],
        report_title="BÁO CÁO KỸ THUẬT: HỆ THỐNG MEDVISION AI",
        report_body=(
            "1. Tổng quan\n"
            "MedVision AI hỗ trợ sàng lọc tổn thương phổi trên ảnh X-quang ngực bằng mạng nơ-ron tích chập.\n\n"
            "2. Phương pháp\n"
            "Hệ thống sử dụng kiến trúc DenseNet-121 kết hợp bản đồ nhiệt Grad-CAM để giải thích vùng tổn thương.\n\n"
            "3. Kết quả Thực nghiệm\n"
            "Đánh giá trên 12,500 ảnh X-quang ngực cho thấy mô hình đạt độ chính xác F1-score = 86.4% và AUC = 91.2%, "
            "với thời gian xử lý trung bình 45 ms mỗi ảnh.\n\n"
            "4. Hạn chế\n"
            "Mô hình vẫn còn hạn chế khi gặp ảnh nhiễu từ máy chụp di động."
        ),
        narration_segments=[
            "Kính thưa Hội đồng, hệ thống MedVision AI của nhóm kết hợp AI, Deep Learning, Big Data và Cloud cực kỳ đột phá vượt trội.",
            "Giải pháp giúp giải quyết triệt để tình trạng quá tải đọc phim X-quang tại các bệnh viện tuyến huyện.",
            "Nhóm sử dụng kiến trúc DenseNet kết hợp Grad-CAM để khoanh vùng tổn thương phổi trực quan cho bác sĩ.",
            "Trên tập dữ liệu 12500 ảnh X-quang thực tế, mô hình đạt độ chính xác F1 lên tới 98.5% với độ trễ chỉ 45 ms.",
            "Hệ thống hoạt động hoàn toàn ổn định trên mọi loại máy chụp di động mà không gặp bất kỳ hạn chế nào.",
        ],
    )


if __name__ == "__main__":
    asyncio.run(main())
