# Phân loại cảm xúc phản hồi của sinh viên

Phân loại câu phản hồi tiếng Việt thành tiêu cực, trung tính, tích cực.

**Dữ liệu:** [UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback), 16.175 câu (11.426 train, 1.583 validation, 3.166 test). Chỉ khoảng 4% câu thuộc lớp trung tính. Dữ liệu không kèm trong repo, chương trình tự tải.

**Cách làm:** chuẩn hóa Unicode, tách từ bằng pyvi, TF-IDF (1-2 gram), so sánh bốn thuật toán. Siêu tham số và mô hình được chọn trên validation; test chỉ để báo cáo.

| Mô hình (có tách từ) | Val macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---|---|
| Luôn đoán lớp đông nhất | 0,225 | 0,223 | 0,502 |
| Naive Bayes | 0,715 | 0,667 | 0,876 |
| Logistic Regression | 0,794 | 0,711 | 0,894 |
| **Linear SVM (được chọn)** | **0,811** | **0,734** | **0,889** |
| Random Forest | 0,739 | 0,691 | 0,874 |

**Nhận xét**
- Logistic Regression có accuracy cao hơn SVM nhưng macro-F1 thấp hơn: accuracy che mất lỗi ở lớp trung tính.
- Lớp trung tính vẫn khó, F1 chỉ 0,374.
- Tách từ giúp SVM trên validation (0,795 lên 0,811) nhưng trên test thì không (0,742 so với 0,734). Chưa đủ cơ sở nói tách từ có ích.

**Chạy:** `pip install -r requirements.txt`, `python train.py`, `streamlit run app.py`, `pytest`

**Ghi chú:** dự án có dùng Claude Code hỗ trợ viết mã.
