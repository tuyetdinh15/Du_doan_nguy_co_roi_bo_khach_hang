# Nhận xét đánh giá mô hình - Dự đoán nguy cơ rời bỏ khách hàng

*File này được tạo tự động từ kết quả của lần chạy `evaluation/compare_models.py`; mọi số liệu lấy trực tiếp từ kết quả, không nhập tay.*

## 1. Mô hình được chọn

Ba mô hình được so sánh trên tập valid theo F1 của lớp Rời bỏ (nếu bằng nhau thì xét Recall, rồi ROC-AUC). Mô hình được chọn là Random Forest với F1 = 0.6331, Recall = 0.6392, ROC-AUC = 0.8091 trên tập valid.

Trên tập test (đánh giá cuối cùng), Random Forest đạt Accuracy = 0.7448, Precision = 0.6150, Recall = 0.6147, F1 = 0.6149, ROC-AUC = 0.8002.

Random Forest cũng có F1 cao nhất trên tập test, nên lựa chọn trên tập valid được xác nhận.

## 2. Đánh giá từng mô hình trên tập test

Precision cho biết trong số khách hàng bị cảnh báo sẽ rời bỏ thì bao nhiêu phần trăm thực sự rời bỏ. Recall cho biết trong số khách hàng thực sự rời bỏ thì bao nhiêu phần trăm được phát hiện.

Tập test có 10,000 khách hàng, trong đó 3,314 khách hàng thực sự rời bỏ.

- Logistic Regression: phát hiện đúng 2,316/3,314 khách hàng rời bỏ (Recall 69.89%), bỏ sót 998. Cảnh báo nhầm 2,177 khách hàng không rời bỏ (Precision 51.55%). Tổng dự đoán sai 3,175/10,000 (31.75%).
- Random Forest: phát hiện đúng 2,037/3,314 khách hàng rời bỏ (Recall 61.47%), bỏ sót 1,277. Cảnh báo nhầm 1,275 khách hàng không rời bỏ (Precision 61.50%). Tổng dự đoán sai 2,552/10,000 (25.52%).
- XGBoost: phát hiện đúng 2,026/3,314 khách hàng rời bỏ (Recall 61.13%), bỏ sót 1,288. Cảnh báo nhầm 1,262 khách hàng không rời bỏ (Precision 61.62%). Tổng dự đoán sai 2,550/10,000 (25.50%).

## 3. So sánh giữa các mô hình

- Xếp hạng theo F1 (test): Random Forest (0.6149) > XGBoost (0.6138) > Logistic Regression (0.5933).
- Xếp hạng theo ROC-AUC (test): XGBoost (0.8025) > Random Forest (0.8002) > Logistic Regression (0.7690).

Random Forest và XGBoost gần như ngang nhau (F1 chênh 0.0011), sự khác biệt giữa hai mô hình này không đáng kể.

Logistic Regression có F1 thấp nhất (0.5933), kém mô hình cao nhất 0.0215.

Có sự đánh đổi giữa Recall và Precision: Logistic Regression phát hiện được nhiều khách hàng rời bỏ nhất (Recall 0.6989) nhưng Precision chỉ 0.5155, tức cảnh báo nhầm nhiều (2,177 khách hàng). Ngược lại XGBoost cảnh báo chính xác hơn (Precision 0.6162) nhưng bỏ sót nhiều hơn (Recall 0.6113).

## 4. Độ lệch giữa tập valid và tập test

- Logistic Regression: F1 valid = 0.6048, F1 test = 0.5933 (lệch -0.0115).
- Random Forest: F1 valid = 0.6331, F1 test = 0.6149 (lệch -0.0183).
- XGBoost: F1 valid = 0.6321, F1 test = 0.6138 (lệch -0.0183).

F1 giữa tập valid và tập test chênh lệch nhỏ (tối đa 0.0183), chưa thấy dấu hiệu quá khớp nghiêm trọng.

## 5. Kết luận và hạn chế

Random Forest có ROC-AUC = 0.8002 trên tập test, khả năng phân biệt khách hàng rời bỏ và không rời bỏ khá tốt.

Hạn chế: với F1 khoảng 0.61, mô hình vẫn bỏ sót 38.5% khách hàng rời bỏ và cảnh báo nhầm 1,275 khách hàng không rời bỏ, nên chỉ nên dùng như công cụ hỗ trợ quyết định.

Hướng cải thiện: nếu mục tiêu là hạn chế bỏ sót khách hàng rời bỏ, có thể cân nhắc hạ ngưỡng phân loại (chọn ngưỡng trên tập valid, không chỉnh trên tập test) hoặc dùng mô hình có Recall cao hơn, chấp nhận cảnh báo nhầm nhiều hơn.
