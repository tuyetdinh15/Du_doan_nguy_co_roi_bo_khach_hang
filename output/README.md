# Kết quả đánh giá và so sánh mô hình

Thư mục này do phần **Đánh giá và so sánh mô hình** tạo ra. Toàn bộ số liệu bên dưới được sinh tự động từ lần chạy
`evaluation/compare_models.py` trên các mô hình đã lưu trong `saved models/`; không có số liệu nhập tay.

## 1. Quy ước đánh giá

- Dữ liệu: `dataset/processed/valid.csv` (chọn mô hình) và `test.csv` (đánh giá cuối cùng, 10,000 khách hàng, trong đó 3,314 khách hàng rời bỏ).
- Nhãn `Churn`: 0 = Không rời bỏ, 1 = Rời bỏ. Precision, Recall, F1 tính cho lớp `Churn=1`; ROC-AUC tính từ xác suất lớp 1.
- Ngưỡng phân loại: 0.5 cho cả ba mô hình (đã kiểm tra trong metadata).
- Tiêu chí chọn mô hình trên **valid**: F1 của lớp `Churn=1`; nếu bằng nhau ưu tiên Recall, sau đó ROC-AUC (so sánh trên giá trị đã làm tròn 4 chữ số thập phân).
- Tập test chỉ dùng cho đánh giá cuối cùng, không dùng để chọn mô hình, đổi tham số hay chỉnh ngưỡng.
- Mọi chỉ số làm tròn 4 chữ số thập phân; tỷ lệ phần trăm làm tròn 2 chữ số.

## 2. Mô hình được chọn

**Random Forest** (tham chiếu trong `best_model.json`, F1 valid = 0.6331, Recall valid = 0.6392, ROC-AUC valid = 0.8091).

### Kết quả trên tập valid

| Mô hình | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.6933 | 0.5279 | 0.7080 | 0.6048 | 0.7749 |
| Random Forest | 0.7544 | 0.6271 | 0.6392 | 0.6331 | 0.8091 |
| XGBoost | 0.7546 | 0.6283 | 0.6359 | 0.6321 | 0.8093 |

### Kết quả trên tập test

| Mô hình | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.6825 | 0.5155 | 0.6989 | 0.5933 | 0.7690 |
| Random Forest | 0.7448 | 0.6150 | 0.6147 | 0.6149 | 0.8002 |
| XGBoost | 0.7450 | 0.6162 | 0.6113 | 0.6138 | 0.8025 |

## 3. Nhận xét

### Khả năng phát hiện khách hàng rời bỏ và tỷ lệ dự đoán sai (tập test)

- **Logistic Regression**: phát hiện đúng 2,316/3,314 khách hàng rời bỏ (Recall = 69.89%), bỏ sót 998 khách hàng (tỷ lệ bỏ sót 30.11%). Cảnh báo nhầm 2,177 khách hàng không rời bỏ (Precision = 51.55%). Tổng số dự đoán sai = 3,175/10,000 (tỷ lệ dự đoán sai 31.75%).
- **Random Forest**: phát hiện đúng 2,037/3,314 khách hàng rời bỏ (Recall = 61.47%), bỏ sót 1,277 khách hàng (tỷ lệ bỏ sót 38.53%). Cảnh báo nhầm 1,275 khách hàng không rời bỏ (Precision = 61.50%). Tổng số dự đoán sai = 2,552/10,000 (tỷ lệ dự đoán sai 25.52%).
- **XGBoost**: phát hiện đúng 2,026/3,314 khách hàng rời bỏ (Recall = 61.13%), bỏ sót 1,288 khách hàng (tỷ lệ bỏ sót 38.87%). Cảnh báo nhầm 1,262 khách hàng không rời bỏ (Precision = 61.62%). Tổng số dự đoán sai = 2,550/10,000 (tỷ lệ dự đoán sai 25.50%).

### Sự khác nhau giữa các mô hình (tập test)

- Xếp hạng theo F1: Random Forest (0.6149) > XGBoost (0.6138) > Logistic Regression (0.5933).
- Xếp hạng theo Recall: Logistic Regression (0.6989) > Random Forest (0.6147) > XGBoost (0.6113).
- Xếp hạng theo Precision: XGBoost (0.6162) > Random Forest (0.6150) > Logistic Regression (0.5155).
- Xếp hạng theo ROC-AUC: XGBoost (0.8025) > Random Forest (0.8002) > Logistic Regression (0.7690).
- Chênh lệch F1 giữa mô hình cao nhất và thấp nhất trên test là 0.0215; chênh lệch ROC-AUC là 0.0335.
- Mô hình chọn trên valid (Random Forest) cũng có F1 lớp Rời bỏ cao nhất trên test.

### Độ lệch giữa valid và test

- Logistic Regression: F1 valid = 0.6048, F1 test = 0.5933 (lệch -0.0115).
- Random Forest: F1 valid = 0.6331, F1 test = 0.6149 (lệch -0.0183).
- XGBoost: F1 valid = 0.6321, F1 test = 0.6138 (lệch -0.0183).

## 4. Các file kết quả

| File | Nội dung |
|---|---|
| `best_model.json` | Mô hình được chọn trên valid: đường dẫn, ngưỡng, tiêu chí và chỉ số valid |
| `model_comparison.csv` | Năm chỉ số của ba mô hình, phân biệt hàng `valid` và `test` |
| `classification_report.txt` | Báo cáo phân loại chi tiết và ma trận nhầm lẫn dạng số |
| `confusion_matrix_logistic_regression.png` | Ma trận nhầm lẫn Logistic Regression (test) |
| `confusion_matrix_random_forest.png` | Ma trận nhầm lẫn Random Forest (test) |
| `confusion_matrix_xgboost.png` | Ma trận nhầm lẫn XGBoost (test) |
| `roc_curves.png` | Đường cong ROC của ba mô hình (test) |
| `best_hyperparameters.json` | Cấu hình tối ưu tổng hợp từ metadata (không tìm kiếm lại) |
| `bang_so_sanh.png` | Bảng kết quả valid và test, tô màu giá trị cao nhất mỗi cột |
| `bieu_do_so_sanh.png` | Biểu đồ cột so sánh 5 chỉ số của ba mô hình (test) |
| `dashboard_tong_hop.png` | Một trang gồm biểu đồ cột, đường cong ROC và ba ma trận nhầm lẫn |
| `nhan_xet_danh_gia.md` | Nhận xét và đánh giá bằng lời, tự viết từ số liệu của lần chạy |

## 5. Cách chạy lại

```bash
pip install -r requirements.txt   # hoặc cài pandas, scikit-learn, xgboost, matplotlib, joblib
python evaluation/compare_models.py
```

Yêu cầu có đủ `logistic_regression`, `random_forest`, `xgboost` (`.joblib` và `.json`) trong `saved models/`.
Có thể vẽ lại riêng biểu đồ bằng `python evaluation/plot_results.py`. Các script chỉ đọc dữ liệu và mô hình đã lưu,
không huấn luyện và không sửa `dataset/`, `baseline models/`, `model/`, `saved models/`.
