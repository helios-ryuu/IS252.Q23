# Kế hoạch: Pipeline Khai thác Dữ liệu Bệnh Tim Mạch

## Bối cảnh

Notebook `IS252Q23NHOM8.ipynb` phân tích `cardio_train.csv` (70.000 dòng, 13 cột). Pipeline: tiền xử lý, rời rạc hóa, phân cụm K-Modes, 4 mô hình ML, đánh giá với trực quan hoá. **Tất cả comments, markdown notes trong notebook đều bằng tiếng Việt.**

## File cần chỉnh sửa

- `IS252Q23NHOM8.ipynb` — notebook chính
- `requirements.txt` — danh sách thư viện

## Trạng thái thực hiện

### ✅ 0. Cài đặt thư viện (HOÀN THÀNH)

`requirements.txt` đã có: `ipykernel`, `pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn`, `kmodes`, `scipy`

**Cell g7uovvgwh59** — `%pip install -q -r requirements.txt` + toàn bộ imports + đọc dữ liệu ban đầu

### ✅ 1. Tiền xử lý dữ liệu (HOÀN THÀNH)

**Cell unyfkxnmnid (Cell 4)** — Khám phá dữ liệu ban đầu: trùng lặp, null, phân bố cardio, min/max huyết áp

**Cell dmwd7ymfumi (Cell 5)** — Xoá cột `id`

**Cell 2vocmzgiq3b (Cell 6)** — Chuyển `age` từ ngày → năm: `(age / 365.25).astype(int)`

**Cell jx3n0k9v47c (Cell 7)** — Lọc ngoại lai huyết áp theo ngưỡng y tế:
- `ap_hi`: 60–250 mmHg, `ap_lo`: 40–200 mmHg
- Đảm bảo `ap_hi > ap_lo`
- Kết quả: 68.672 dòng còn lại (bỏ 1.328 dòng)

**Cell mm6mc2jdg1o (Cell 8)** — Lọc chiều cao (100–220cm) / cân nặng (30–200kg) + thêm đặc trưng:
- `bmi = weight / (height/100)²`
- `map = ap_lo + (ap_hi - ap_lo) / 3`
- Kết quả: 68.639 dòng còn lại

**Cell v9yytmlxtjo (Cell 9)** — Mã hoá: `gender` {1,2} → {0,1}; các cột khác giữ nguyên

**Cell ai5kgl3whaa (Cell 10)** — Tổng hợp: `df.info()`, `df.describe()`, heatmap tương quan (bao gồm BMI, MAP)

### ✅ 2. Phân cụm K-Modes (HOÀN THÀNH)

> **Thay đổi so với kế hoạch ban đầu:** Thêm bước rời rạc hóa tất cả biến liên tục trước K-Modes (không chỉ dùng 6 đặc trưng gốc). K-Modes nay dùng 13 đặc trưng.

**Cell ekepcum4y3h** — Markdown header Bước 2

**Cell xnuaeq2j89 (Cell 11)** — Rời rạc hóa 7 biến liên tục thành `_cat` columns:
- `ap_hi_cat`: Bình thường/Tăng nhẹ/THA độ 1/THA độ 2+ (chuẩn AHA 2017)
- `ap_lo_cat`: Bình thường/THA độ 1/THA độ 2+ (chuẩn AHA 2017)
- `bmi_cat`: Thiếu cân/Bình thường/Thừa cân/Béo phì (chuẩn WHO)
- `map_cat`: Bình thường/Tăng nhẹ/Tăng cao
- `age_cat`: Trung niên trẻ (<45) / Trung niên (45–55) / Cao tuổi (>55)
- `height_cat`: Thấp/Trung bình/Cao
- `weight_cat`: Nhẹ/Trung bình/Nặng/Rất nặng

**Cell 6sp30j3qd6 (Cell 12)** — Chọn 13 đặc trưng cho K-Modes (`features_kmodes`): 6 gốc + 7 rời rạc hóa → `X_cat`

**Cell fjzc3unr7ds (Cell 13)** — Phương pháp Elbow: K-Modes k=2..8, vẽ đồ thị cost

**Cell hof6ghnsnxk (Cell 14)** — Huấn luyện K-Modes k=4 (`OPTIMAL_K=4`, xác định từ Elbow k=2..14), thêm cột `cluster`

**Cell rt9zr36fvwp (Cell 15)** — Phân tích cụm: hồ sơ trung bình, biểu đồ tỷ lệ cardio + số lượng theo cụm, đặc điểm nổi bật

### ✅ 3. Xây dựng mô hình học máy (HOÀN THÀNH)

> **Quyết định:** Không tách theo giới tính — `gender` đã là đặc trưng trong K-Modes, thuật toán tự phân tách nếu đó là tín hiệu mạnh. Tách đôi sẽ tạo 2 bộ nhãn cụm không thể ghép thành 1 cột `cluster` cho ML.

**Cell g5wmwmgm0sg** — Markdown header Bước 3

**Cell xvg1j4ljk2e (Cell 16)** — Chia dữ liệu train/test 80/20, stratified. Đặc trưng: gốc + `cluster`, bỏ cột `_cat` (thông tin trùng lặp).

**Cell 7tkmex9xy0d (Cell 17)** — `StandardScaler` fit trên train, transform cả hai tập (tránh data leakage).

**Cell 2w5dhm55fhf (Cell 18)** — Định nghĩa 4 mô hình:
- `DecisionTreeClassifier(random_state=RANDOM_STATE)`
- `RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=RANDOM_STATE)`
- `XGBClassifier(n_estimators=100, eval_metric='logloss', n_jobs=-1, random_state=RANDOM_STATE)`
- `MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=300, random_state=RANDOM_STATE)`

**Cell swulc7pffip (Cell 19)** — `StratifiedKFold(n_splits=5)` trên `X_train_sc`. In accuracy CV ± std.

**Cell hdhh7wz3ad (Cell 20)** — Fit từng mô hình trên toàn tập train, predict trên test. Lưu vào `results` dict: accuracy, precision, recall, f1, y_pred, model.

### ✅ 4. Đánh giá & Trực quan hoá (HOÀN THÀNH)

> **Thêm mới:** Phân tích ngưỡng phân loại (Threshold Analysis) — Cell 28–29.

**Cell 21** — Bảng so sánh chỉ số: DataFrame chứa tất cả metrics, highlight giá trị tốt nhất.

**Cell 22** — Biểu đồ cột nhóm so sánh 4 chỉ số qua 4 mô hình.

**Cell 23** — Lưới 2×2 subplot confusion matrix cho từng mô hình (ngưỡng 0.5).

**Cell 24** — `classification_report` cho từng mô hình.

**Cell 25** — Đường cong ROC: 4 mô hình trên 1 đồ thị với điểm AUC (dùng `roc_auc_score`).

**Cell 26** — Box plot phân phối accuracy cross-validation cho từng mô hình (dùng `cv_results` từ Cell 19).

**Cell 27** — Mức độ quan trọng đặc trưng: biểu đồ thanh ngang cho Random Forest và XGBoost.

**Cell 28** — Phân tích ngưỡng phân loại: quét threshold 0.10–0.90, vẽ Precision/Recall/F1 theo ngưỡng cho từng mô hình, tìm ngưỡng tối ưu F1 (`optimal_thresholds`).

**Cell 29** — So sánh bảng metrics tại ngưỡng 0.5 vs ngưỡng tối ưu; ma trận nhầm lẫn tại ngưỡng tối ưu.

> **Lý do giảm ngưỡng:** Trong bối cảnh y tế, False Negative (bỏ sót người bệnh) nguy hiểm hơn False Positive. Hạ ngưỡng dưới 0.5 → Recall tăng, bắt được nhiều ca bệnh hơn.

## Quyết định thiết kế chính

1. **Ngoại lai huyết áp → lọc theo ngưỡng y tế** (không dùng IQR): giá trị như -150 và 16020 rõ ràng là lỗi nhập liệu
2. **Gender → ánh xạ nhị phân** (không dùng one-hot): chỉ có 2 giá trị, 0/1 là đủ
3. **Thêm đặc trưng BMI và MAP**: BMI đại diện cho thể trạng, MAP là chỉ số huyết áp tổng hợp
4. **Rời rạc hóa theo ngưỡng y tế chuẩn**: dùng AHA 2017 cho huyết áp, WHO cho BMI — có ý nghĩa lâm sàng thay vì chia đều theo phân vị
5. **K-Modes dùng 13 đặc trưng** (gốc + rời rạc hóa): đồng bộ hóa đầu vào, tận dụng thông tin huyết áp/BMI/MAP
6. **Nhãn cụm làm đặc trưng cho ML**: kết nối K-Modes với phân loại
7. **Chuẩn hoá tất cả đặc trưng cho ML**: pipeline nhất quán; không ảnh hưởng mô hình cây, cần thiết cho MLP
8. **CV trong 80% tập huấn luyện**: tập kiểm tra không bị đụng

## Kiểm chứng

1. Chạy tất cả cell từ trên xuống dưới sau khi hoàn thành
2. Kiểm tra không có lỗi (đặc biệt MLP convergence, XGBoost deprecation)
3. Xác nhận ~68.600 dòng còn lại sau khi lọc ngoại lai
4. Xác nhận 4 mô hình cho metrics trong khoảng 0.70–0.75
5. Xác nhận tất cả biểu đồ render đúng
