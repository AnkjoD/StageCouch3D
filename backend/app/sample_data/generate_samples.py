"""Generate sample IUH Capstone Slide Deck PDF and Ground-Truth Report PDF."""

from pathlib import Path
import fitz  # PyMuPDF

SAMPLE_DIR = Path(__file__).resolve().parent


def _draw_slide(doc: fitz.Document, title: str, bullets: list[str], slide_num: int, total: int) -> None:
    page = doc.new_page(width=960, height=540)
    # Dark slate header bar
    page.draw_rect(fitz.Rect(0, 0, 960, 84), color=(0.09, 0.14, 0.24), fill=(0.09, 0.14, 0.24))
    page.insert_text((44, 52), title, fontsize=24, fontname="helv", color=(1, 1, 1))
    page.insert_text((870, 52), f"{slide_num}/{total}", fontsize=14, fontname="helv", color=(0.6, 0.78, 0.95))

    y = 140
    for b in bullets:
        page.draw_circle(fitz.Point(54, y - 6), 4, color=(0.15, 0.55, 0.9), fill=(0.15, 0.55, 0.9))
        rect = fitz.Rect(72, y - 22, 900, y + 48)
        page.insert_textbox(rect, b, fontsize=18, fontname="helv", color=(0.12, 0.16, 0.22))
        y += 72

    page.insert_text(
        (44, 512),
        "IUH InnoGreenLife 2026 - Khoa Cong nghe Thong tin (KHMT)",
        fontsize=11,
        fontname="helv",
        color=(0.45, 0.5, 0.58),
    )


def generate_all() -> tuple[Path, Path]:
    slides_path = SAMPLE_DIR / "sample_slides.pdf"
    report_path = SAMPLE_DIR / "sample_report.pdf"

    slides_doc = fitz.open()
    slides_data = [
        (
            "1. Tong quan De tai: EcoPulse AI",
            [
                "He thong AI toi uu nang luong toa nha va giam phat thai Carbon Scope 2.",
                "Muc tieu: Giam lang phi dien nang tai cac phong hoc va van phong vua va nho.",
                "Ket hop thi giac may tinh va mo hinh du bao phu tai dien da phuong thuc.",
            ],
        ),
        (
            "2. Bai toan & Thach thuc Thuc te",
            [
                "May lanh va den chieu sang thuong bi quen tat khi phong trong nguoi.",
                "Hoa don dien kinh doanh gio cao diem tang cao gay ton kem chi phi.",
                "Thieu cong cu giam sat truc quan khong can lap dat cam bien phuc tap.",
            ],
        ),
        (
            "3. Kien truc Thuat toan De xuat",
            [
                "Tang 1: Nhan dien mat do nguoi bang YOLOv11-nano chay cuc bo.",
                "Tang 2: Thuat toan Cross-Attention hop nhat du lieu thoi tiet va phu tai.",
                "Tang 3: De xuat lich bat tat thiet bi toi uu theo bieu gia dien 3 khung gio.",
            ],
        ),
        (
            "4. Ket qua Thuc nghiem & Danh gia",
            [
                "Huan luyen va kiem thu tren tap du lieu chuan gom 2,400 mau do thuc te.",
                "Mo hinh dat F1-score = 84.5% trong bai toan phat hien lang phi dien.",
                "Thu nghiem gia lap giup giam 18% chi phi tien dien hang thang.",
            ],
        ),
        (
            "5. Ket luan & Mo hinh Kinh doanh",
            [
                "San pham SaaS phan mem thuan tuy, khong can can thiep phan cung.",
                "Goi thue bao 399,000 VND/thang cho chuoi cua hang va van phong SME.",
                "Huong phat trien: Tich hop bao cao ESG tu dong cho doanh nghiep.",
            ],
        ),
    ]
    for idx, (title, bullets) in enumerate(slides_data, start=1):
        _draw_slide(slides_doc, title, bullets, idx, len(slides_data))
    slides_doc.save(str(slides_path))
    slides_doc.close()

    report_doc = fitz.open()
    report_pages = [
        (
            "BAO CAO KY THUAT: HE THONG ECOPULSE AI",
            "1. Gioi thieu\n"
            "EcoPulse AI la nen tang phan mem toi uu nang luong cho toa nha va van phong.\n\n"
            "2. Phuong phap & Thuat toan\n"
            "Nhom su dung thuat toan Cross-Attention de hop nhat dac trung chuoi thoi gian "
            "va tin hieu cam bien. Mo hinh nhan dien nguoi su dung YOLOv11-nano.\n\n"
            "3. Du lieu & Ket qua Thuc nghiem\n"
            "Tap du lieu danh gia gom 2,400 mau thu thap tu moi truong van phong chuan. "
            "Ket qua thuc nghiem cho thay mo hinh dat do chinh xac F1-score = 84.5% trong "
            "viec phat hien trang thai lang phi dien nang. Khi ap dung lich dieu phoi thong minh, "
            "he thong giup giam 18% chi phi dien nang hang thang cho doanh nghiep.\n\n"
            "4. Mo hinh Thuong mai hoa\n"
            "Phan mem duoc cung cap duoi dang dich vu SaaS voi muc phi 399,000 VND/thang."
        )
    ]
    for title, body in report_pages:
        page = report_doc.new_page(width=595, height=842)
        page.insert_text((50, 60), title, fontsize=16, fontname="helv", color=(0.1, 0.15, 0.25))
        page.insert_textbox(fitz.Rect(50, 95, 545, 790), body, fontsize=12, fontname="helv", color=(0.15, 0.15, 0.15))
    report_doc.save(str(report_path))
    report_doc.close()

    return slides_path, report_path


if __name__ == "__main__":
    s, r = generate_all()
    print(f"Generated: {s} and {r}")
