"""Train and benchmark a bilingual (VI/EN) Argument Classifier (CLAIM/EVIDENCE/FLUFF/NEUTRAL) on MiniLM embeddings."""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
import sys

import httpx
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.content_critic import BUZZWORD_PATTERNS, CLAIM_PATTERNS, EVIDENCE_PATTERNS
from app.services.slide_alignment import SlideDeckService
from app.services.text_preprocessor import clean_for_embedding

DATASET_PATH = BACKEND_DIR / "app" / "data" / "argument_dataset.json"
MODELS_DIR = BACKEND_DIR / "models"
MODEL_PATH = MODELS_DIR / "argument_classifier.joblib"
METRICS_PATH = MODELS_DIR / "argument_benchmark_metrics.json"


def build_dataset() -> list[dict[str, str]]:
    """Curated 160-sentence bilingual (VI/EN) presentation argumentation dataset."""
    claims = [
        # Vietnamese natural & formal claims (26)
        "Hệ thống của nhóm giúp tự động hóa quy trình kiểm tra bài thuyết trình cho sinh viên.",
        "Giải pháp mới mang lại hiệu quả cao trong việc phát hiện lỗi đọc vẹt slide.",
        "Mô hình đề xuất cải thiện đáng kể tốc độ phản hồi so với phương pháp truyền thống.",
        "Kiến trúc hợp nhất đa phương thức giúp đánh giá công bằng hơn giữa phong thái và nội dung.",
        "Ứng dụng hỗ trợ người dùng nhận diện sớm các điểm yếu khi đứng trước hội đồng.",
        "Phương pháp này giảm thiểu chi phí vận hành cho doanh nghiệp vừa và nhỏ.",
        "Thuật toán đề xuất vượt qua các mô hình đơn kênh về độ ổn định.",
        "Sản phẩm giúp sinh viên tự tin hơn khi bảo vệ khóa luận tốt nghiệp.",
        "Cách tiếp cận mới giải quyết được bài toán thiếu dữ liệu gắn nhãn tiếng Việt.",
        "Hệ thống có khả năng mở rộng linh hoạt sang nhiều lĩnh vực đào tạo khác nhau.",
        "Mô hình học sâu của nhóm nhận diện chính xác hướng nhìn của người nói.",
        "Giải pháp tiết kiệm thời gian chuẩn bị tài liệu cho giảng viên hướng dẫn.",
        "Công cụ giúp phát hiện kịp thời các phát biểu mâu thuẫn với báo cáo gốc.",
        "Việc chạy mô hình cục bộ giúp bảo vệ quyền riêng tư của tài liệu nghiên cứu.",
        "Khung đánh giá hai trục phản ánh trung thực năng lực thuyết trình thực tế.",
        "Kỹ thuật làm mượt tín hiệu giúp điểm số không bị dao động bất thường.",
        "Hệ thống tự động gợi ý cách sửa lỗi cụ thể theo từng mốc thời gian.",
        "Mô hình ngôn ngữ cục bộ tạo ra các câu hỏi phản biện sát với nội dung đề tài.",
        "Cơ chế đối chiếu ngữ nghĩa giúp phân biệt người hiểu bài với người học thuộc lòng.",
        "Giải pháp hoạt động ổn định ngay cả khi kết nối mạng không ổn định.",
        "Phương pháp chuẩn hóa bán cung giúp chấm công bằng giữa giọng nam và giọng nữ.",
        "Đồ thị luận điểm giúp hội đồng nhìn nhanh được độ chặt chẽ của bài nói.",
        "Hệ thống tối ưu hóa điện năng tiêu thụ cho các tòa nhà văn phòng.",
        "Nền tảng hỗ trợ bác sĩ sàng lọc sớm tổn thương phổi trên ảnh chụp.",
        "Thuật toán mới nâng cao độ chính xác phát hiện bất thường chuỗi cung ứng.",
        "Thiết kế giao diện 3D tăng mức độ tương tác và nhập vai khi luyện tập.",
        # English claims (14)
        "Our proposed fusion architecture significantly improves presentation scoring consistency.",
        "The system automates real-time feedback on eye contact and vocal prosody.",
        "This approach reduces inference latency while preserving high semantic accuracy.",
        "Our method outperforms single-modality baselines on noisy classroom recordings.",
        "Local LLM inference guarantees strict privacy for unpublished thesis manuscripts.",
        "The two-axis rubric clearly separates confident delivery from substantive content.",
        "Counterfactual explanations help speakers understand exactly which channel hurt their score.",
        "Our retrieval pipeline detects factual contradictions against the ground-truth report.",
        "The framework generalizes well across both technical defenses and startup pitches.",
        "Semitone pitch normalization eliminates gender bias in vocal expressiveness scoring.",
        "The proposed model achieves strong robustness under limited GPU memory.",
        "Visual layout analysis prevents false drift alerts on diagram-heavy slides.",
        "Our defense grader effectively rejects off-topic answers that game keyword counts.",
        "The containerized deployment simplifies installation across heterogeneous lab machines.",
    ]

    evidences = [
        # Vietnamese evidences (26)
        "Trên tập dữ liệu gồm 2,400 mẫu đo thực tế, mô hình đạt F1-score = 84.5%.",
        "Thử nghiệm tại văn phòng giúp giảm 18% chi phí tiền điện hàng tháng.",
        "Đánh giá trên 12,500 ảnh X-quang ngực cho thấy độ chính xác AUC đạt 91.2%.",
        "Thời gian suy luận trung bình chỉ mất 45 ms cho mỗi khung hình.",
        "Mạng Fusion MLP đạt MAE = 0.0369 và hệ số R2 = 0.855 trên tập kiểm thử.",
        "Kiểm định Split Conformal đạt độ phủ thực tế 90.2% với bán kính sai số 0.0611.",
        "Kết quả kiểm thử 28 kịch bản đạt tỷ lệ chính xác 89.3% với tổng thời gian 2.51 giây.",
        "Trên bộ dữ liệu SciDuet gồm 6 bài báo ACL, hệ thống bắt đọc vẹt đạt 98.2%.",
        "Tỷ lệ phân biệt đúng diễn giải tốt trên dữ liệu hội nghị thật đạt 95.2%.",
        "Tốc độ nói trung bình đo được là 132 từ mỗi phút với chỉ 2 từ đệm.",
        "Mức độ tương quan với điểm người chấm trong vòng hỏi đáp đạt Pearson r = 0.989.",
        "Sai số trung bình khi chấm câu trả lời phản biện là 9.73 điểm trên thang 100.",
        "Ma trận nhầm lẫn cho thấy 217 trên 240 mẫu nằm đúng đường chéo chính.",
        "Gói thuê bao phần mềm được định giá 399,000 VND mỗi tháng cho doanh nghiệp nhỏ.",
        "Tỷ lệ giao tiếp mắt với hội đồng trong suốt phiên trình bày đạt 82.5%.",
        "Độ trùng lặp mặt chữ với Slide 4 đo bằng ROUGE-L lên tới 94%.",
        "Sau khi áp dụng bộ lọc ngưỡng -42 dB, tỷ lệ ảo giác văn bản giảm xuống dưới 3%.",
        "Bảng 2 cho thấy phương pháp đề xuất tăng thêm 12.4% độ chính xác so với baseline.",
        "Hình 3 minh họa độ phủ báo cáo đạt 75.8% khi nói đúng đề tài.",
        "Hệ thống tiêu thụ khoảng 3.4 GB VRAM khi chạy đồng thời Whisper và Qwen 4B.",
        "Thử nghiệm trên 50 sinh viên cho thấy điểm phong thái tăng trung bình 14.5 điểm.",
        "Độ trễ truyền gói âm thanh qua WebSocket duy trì ổn định dưới 120 ms.",
        "Trong 60 giây trình bày, người nói đạt tỷ lệ ngắt nghỉ hợp lý 18%.",
        "Báo cáo kỹ thuật ghi nhận độ chính xác kiểm thử đạt 86.4% trên tập chuẩn.",
        "Cơ sở dữ liệu SQLite lưu trữ an toàn với hàm băm PBKDF2 gồm 120,000 vòng lặp.",
        "Trên tập kiểm tra độc lập, độ chính xác phân loại đạt 90.4%.",
        # English evidences (14)
        "Experiments on 2,400 real samples show an F1-score of 84.5% and 18% cost reduction.",
        "The Fusion MLP achieves MAE = 0.0369 and R2 = 0.855 across 5-fold cross-validation.",
        "Split Conformal calibration yields 90.2% empirical coverage with radius q90 = 0.0611.",
        "On the SciDuet benchmark of 6 ACL papers, parrot detection reaches 98.2% accuracy.",
        "Average inference latency is 45 ms per frame on an RTX 4060 Laptop GPU.",
        "Defense answer grading correlates with human scores at Pearson r = 0.989.",
        "Table 1 reports 217 out of 240 test cases classified on the main diagonal.",
        "Evaluated on 12,500 chest X-ray images, the model obtains an AUC of 91.2%.",
        "The system processes all 6 pipeline stages in 2.51 seconds on CPU.",
        "Figure 4 demonstrates a 12.4% Macro-F1 gain over the strongest single-channel baseline.",
        "Applying the -42 dB silence gate cuts Whisper hallucination rate to 2.8%.",
        "Report coverage reaches 75.8% on matched talks versus 14.5% on mismatched talks.",
        "The quantized 4B model occupies 3.4 GB of VRAM during live streaming.",
        "Participants maintained audience eye contact for 82.5% of the 5-minute pitch.",
    ]

    fluffs = [
        # Vietnamese fluffs (26)
        "Hệ thống của tụi em kết hợp AI, Deep Learning, Big Data, Blockchain và Cloud cực kỳ đột phá.",
        "Giải pháp ứng dụng công nghệ 4.0 tiên tiến bậc nhất hiện nay để chuyển đổi số toàn diện.",
        "Nền tảng tích hợp trí tuệ nhân tạo thế hệ mới mang tính cách mạng vượt trội.",
        "Sản phẩm kết hợp đa nền tảng thông minh, tối ưu hóa mọi thứ một cách hoàn hảo.",
        "Công nghệ lõi siêu việt giúp giải quyết triệt để mọi vấn đề của xã hội hiện đại.",
        "Hệ sinh thái AI và IoT kết nối vạn vật tạo ra giá trị vô hạn cho tương lai.",
        "Mô hình sử dụng thuật toán tối tân nhất thế giới với hiệu năng không đối thủ.",
        "Đây là bước nhảy vọt mang tính lịch sử trong lĩnh vực chuyển đổi số giáo dục.",
        "Giải pháp đám mây thông minh kết hợp dữ liệu lớn mang lại trải nghiệm tuyệt vời nhất.",
        "Nhóm áp dụng chuỗi khối và học sâu để kiến tạo nền tảng đột phá toàn cầu.",
        "Hệ thống vận hành trơn tru tuyệt đối và hoàn toàn không có bất kỳ khuyết điểm nào.",
        "Công nghệ AI tự động hóa toàn phần giúp mọi doanh nghiệp thành công rực rỡ.",
        "Nền tảng hội tụ tinh hoa của Machine Learning, Cloud Computing và Metaverse.",
        "Sản phẩm mang tầm vóc quốc tế với khả năng thích ứng vô tận trong kỷ nguyên mới.",
        "Giải pháp thông minh vượt mọi giới hạn, định hình lại tương lai ngành công nghệ.",
        "Sự kết hợp hoàn mỹ giữa trí tuệ nhân tạo và dữ liệu lớn tạo nên sức mạnh phi thường.",
        "Hệ thống của chúng em thực sự xuất sắc, nhanh nhất và tốt nhất từ trước đến nay.",
        "Ứng dụng công nghệ tiên phong giúp tối ưu hóa toàn diện mọi quy trình vận hành.",
        "Đây là giải pháp đột phá mang lại lợi ích khổng lồ cho tất cả mọi người.",
        "Nền tảng AI thế hệ mới hoạt động mượt mà, ổn định và vượt trội hoàn toàn.",
        "Tích hợp sâu sắc các công nghệ lõi như LLM, IoT và Big Data để dẫn đầu thị trường.",
        "Sản phẩm mở ra kỷ nguyên mới với hiệu quả phi thường và tiềm năng vô tận.",
        "Giải pháp toàn diện nhất giúp giải quyết mọi thách thức phức tạp chỉ trong tích tắc.",
        "Công nghệ đỉnh cao mang lại sự hài lòng tuyệt đối cho mọi khách hàng.",
        "Hệ thống thông minh bậc nhất, tự động làm hết mọi việc một cách kỳ diệu.",
        "Định hướng phát triển bền vững dựa trên sức mạnh tổng hợp của AI và Cloud.",
        # English fluffs (14)
        "Our revolutionary platform combines AI, Deep Learning, Big Data, Blockchain, and Cloud seamlessly.",
        "This next-generation intelligent ecosystem delivers unprecedented disruptive value everywhere.",
        "We leverage cutting-edge 4.0 technologies to achieve total digital transformation.",
        "Our state-of-the-art smart solution solves every challenge with perfection.",
        "By fusing IoT, Metaverse, and Cloud Computing, we unlock infinite possibilities.",
        "The system is the fastest, smartest, and most optimal tool ever created.",
        "Our groundbreaking AI engine guarantees 100% perfection with zero limitations.",
        "This world-class innovation redefines the entire industry landscape overnight.",
        "We harness synergistic machine learning pipelines for limitless scalability.",
        "Our visionary product brings massive, game-changing impact to all users.",
        "The platform integrates advanced LLMs and Big Data for magical automation.",
        "This superior architecture outperforms everything else in every possible way.",
        "Our holistic smart framework empowers enterprises to dominate the future.",
        "It is a truly extraordinary, flawless, and revolutionary breakthrough.",
    ]

    neutrals = [
        # Vietnamese neutrals (26)
        "Xin chào quý thầy cô trong hội đồng, hôm nay nhóm em xin phép được trình bày đồ án.",
        "Bài thuyết trình của nhóm gồm năm phần chính như trên màn hình.",
        "Tiếp theo, em xin chuyển sang phần thứ hai nói về bối cảnh bài toán.",
        "Cảm ơn các bạn và quý thầy cô đã chú ý lắng nghe phần mở đầu.",
        "Bây giờ mời thầy nhìn vào sơ đồ tổng quan ở trang slide tiếp theo.",
        "Phần trình bày của bạn Nam đến đây là hết, em xin tiếp tục phần demo.",
        "Dưới đây là danh sách các thành viên tham gia thực hiện đề tài này.",
        "Trước khi đi vào chi tiết, chúng ta cùng xem qua mục lục của báo cáo.",
        "Ở slide này, nhóm em liệt kê các công cụ đã sử dụng để lập trình.",
        "Sau đây em xin phép mở trình duyệt để chạy thử nghiệm trực tiếp.",
        "Trong quá trình thực hiện, nhóm đã tham khảo một số tài liệu liên quan.",
        "Phần cuối cùng sẽ tóm tắt lại nội dung và lời cảm ơn.",
        "Em xin nhường lời lại cho thành viên thứ hai trình bày phần kết quả.",
        "Mọi câu hỏi của hội đồng nhóm xin phép được ghi nhận và trả lời sau.",
        "Hôm nay thời tiết khá mát mẻ và buổi bảo vệ bắt đầu lúc tám giờ sáng.",
        "Đây là cấu trúc thư mục mã nguồn của dự án trên máy tính cá nhân.",
        "Chúng ta có thể thấy hai nút bấm điều khiển nằm ở góc dưới màn hình.",
        "Tài liệu hướng dẫn cài đặt đã được đính kèm trong tệp nén nộp bài.",
        "Slide tiếp theo sẽ giới thiệu sơ lược về giao diện người dùng.",
        "Xin mời quý thầy cô xem qua đoạn video minh họa ngắn khoảng một phút.",
        "Nhóm em thực hiện đề tài này tại khoa Công nghệ Thông tin.",
        "Các bước cài đặt môi trường được thực hiện theo tài liệu chính thức.",
        "Bây giờ em sẽ bấm nút bắt đầu để hệ thống thu âm từ micro.",
        "Trên đây là toàn bộ nội dung mà nhóm đã chuẩn bị cho buổi hôm nay.",
        "Em xin chân thành cảm ơn sự góp ý của hội đồng chấm thi.",
        "Chúng ta cùng chuyển sang phần hỏi đáp phản biện ngay sau đây.",
        # English neutrals (14)
        "Good morning everyone, today our team is presenting our capstone project.",
        "Our presentation is organized into five main sections as shown on the screen.",
        "Next, I would like to move on to the second part covering the background.",
        "Thank you very much for your attention during the introduction.",
        "Now please take a look at the overview diagram on the following slide.",
        "Here is the list of team members who contributed to this project.",
        "Before going into details, let us briefly review the table of contents.",
        "On this slide, we list the programming frameworks used in the project.",
        "Now I will switch to the browser to run a live demonstration.",
        "The final section will summarize our work and acknowledgments.",
        "I will now hand over to my teammate to present the next part.",
        "This shows the folder structure of the source code on our laptop.",
        "A short one-minute demo video is included in the submission package.",
        "We welcome any questions or feedback from the committee.",
    ]

    rows: list[dict[str, str]] = []
    for label, sents in [("CLAIM", claims), ("EVIDENCE", evidences), ("FLUFF", fluffs), ("NEUTRAL", neutrals)]:
        for s in sents:
            rows.append({"text": s, "label": label})
    return rows


def extract_structural_features(text: str) -> np.ndarray:
    low = text.lower()
    has_digit = 1.0 if re.search(r"\d", low) else 0.0
    has_unit = 1.0 if any(re.search(p, low, re.UNICODE) for p in EVIDENCE_PATTERNS) else 0.0
    buzz_hits = sum(len(re.findall(p, low, re.UNICODE)) for p in BUZZWORD_PATTERNS)
    return np.array([has_digit, has_unit, min(buzz_hits / 3.0, 1.0)], dtype=np.float32)


def regex_baseline_predict(text: str) -> str:
    low = text.lower()
    has_evidence = any(re.search(p, low, re.UNICODE) for p in EVIDENCE_PATTERNS)
    has_claim = any(re.search(p, low, re.UNICODE) for p in CLAIM_PATTERNS)
    buzz_hits = sum(len(re.findall(p, low, re.UNICODE)) for p in BUZZWORD_PATTERNS)
    if has_evidence:
        return "EVIDENCE"
    if buzz_hits >= 2 and not has_evidence:
        return "FLUFF"
    if has_claim:
        return "CLAIM"
    return "NEUTRAL"


def fetch_pubmed_rct_split(split: str, per_class: int, seed: int = 42) -> list[dict[str, str]]:
    """Fetch official PubMed 20k RCT split and sample balanced CLAIM/EVIDENCE/NEUTRAL sentences."""
    url = f"https://raw.githubusercontent.com/Franck-Dernoncourt/pubmed-rct/master/PubMed_20k_RCT/{split}.txt"
    with httpx.Client(verify=False, timeout=30.0) as client:
        r = client.get(url)
        r.raise_for_status()
        raw_text = r.text

    buckets: dict[str, list[str]] = {"CLAIM": [], "EVIDENCE": [], "NEUTRAL": []}
    label_map = {
        "CONCLUSIONS": "CLAIM",
        "RESULTS": "EVIDENCE",
        "BACKGROUND": "NEUTRAL",
        "OBJECTIVE": "NEUTRAL",
        "METHODS": "NEUTRAL",
    }
    for line in raw_text.splitlines():
        if not line or line.startswith("###") or "\t" not in line:
            continue
        raw_lbl, sent = line.split("\t", 1)
        mapped = label_map.get(raw_lbl.strip())
        sent = sent.strip()
        if mapped and len(sent.split()) >= 6:
            buckets[mapped].append(sent)

    rng = random.Random(seed)
    out: list[dict[str, str]] = []
    for lbl in ("CLAIM", "EVIDENCE", "NEUTRAL"):
        pool = buckets[lbl]
        chosen = rng.sample(pool, min(per_class, len(pool)))
        out.extend({"text": s, "label": lbl} for s in chosen)
    return out


def main() -> None:
    bilingual_rows = build_dataset()
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATASET_PATH.write_text(json.dumps(bilingual_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Downloading official PubMed 20k RCT (dev.txt & test.txt)...")
    pubmed_train = fetch_pubmed_rct_split("dev", per_class=1000, seed=42)
    pubmed_test = fetch_pubmed_rct_split("test", per_class=400, seed=42)

    # Upsample bilingual VI/EN set 4x so Vietnamese phrasing & FLUFF class stay sharp alongside 3,000 PubMed sentences
    train_rows = pubmed_train + (bilingual_rows * 4)

    embedder = SlideDeckService._get_embedder()
    if embedder is None:
        raise RuntimeError("MiniLM embedder could not be loaded.")

    def encode_rows(rows_list: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray]:
        t_list = [r["text"] for r in rows_list]
        y_arr = np.array([r["label"] for r in rows_list])
        cleaned = [clean_for_embedding(t) for t in t_list]
        embs = np.asarray(embedder.encode(cleaned, batch_size=64, normalize_embeddings=True), dtype=np.float32)
        struct = np.vstack([extract_structural_features(t) for t in t_list])
        return np.hstack([embs, struct]), y_arr

    X_train, y_train = encode_rows(train_rows)
    X_pub_test, y_pub_test = encode_rows(pubmed_test)

    clf = LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(X_train, y_train)

    # Strictly unseen evaluation on official PubMed 20k RCT test.txt (1,200 sentences, 3 classes)
    pub_probs = clf.predict_proba(X_pub_test)
    classes_3 = ["CLAIM", "EVIDENCE", "NEUTRAL"]
    c_idx = [list(clf.classes_).index(c) for c in classes_3]
    y_pub_pred = np.array([classes_3[int(np.argmax(p[c_idx]))] for p in pub_probs])
    y_pub_regex = np.array([regex_baseline_predict(r["text"]) for r in pubmed_test])

    regex_f1 = float(f1_score(y_pub_test, y_pub_regex, labels=classes_3, average="macro", zero_division=0))
    regex_acc = float(accuracy_score(y_pub_test, y_pub_regex))
    clf_f1 = float(f1_score(y_pub_test, y_pub_pred, labels=classes_3, average="macro", zero_division=0))
    clf_acc = float(accuracy_score(y_pub_test, y_pub_pred))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, MODEL_PATH)

    metrics = {
        "train_sources": {"pubmed_20k_rct_dev_sample": len(pubmed_train), "bilingual_vi_en_curated": len(bilingual_rows)},
        "unseen_public_test": {"dataset": "PubMed_20k_RCT/test.txt", "n_samples": len(pubmed_test), "classes": classes_3},
        "regex_baseline": {"macro_f1": round(regex_f1, 4), "accuracy": round(regex_acc, 4)},
        "minilm_classifier": {"macro_f1": round(clf_f1, 4), "accuracy": round(clf_acc, 4)},
        "macro_f1_gain": round(clf_f1 - regex_f1, 4),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== REAL PUBLIC BENCHMARK: PubMed 20k RCT (n=1,200 unseen test.txt) ===")
    print(f"Regex Baseline   -> Macro-F1: {regex_f1:.4f} | Acc: {regex_acc:.4f}")
    print(f"MiniLM + LogReg  -> Macro-F1: {clf_f1:.4f} | Acc: {clf_acc:.4f} | Gain: +{clf_f1 - regex_f1:.4f}")
    print("\nPer-class report (PubMed 20k RCT Unseen Test):")
    print(classification_report(y_pub_test, y_pub_pred, labels=classes_3, digits=3))


if __name__ == "__main__":
    main()
