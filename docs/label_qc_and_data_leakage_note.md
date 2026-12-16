# Ghi Chú Kỹ Thuật: Kiểm Soát Chất Lượng Nhãn & Chống Rò Rỉ Dữ Liệu (Data Leakage) Theo Session

> **Mã tài liệu:** `S05-R1` (Sprint 05 — Reading & Quality Engineering Note)  
> **Dự án:** Disagreement-Aware Vision and Weight Sensor Fusion for AIoT Smart Shelf Inventory Monitoring  
> **Tham chiếu liên kết:** [`labeling_guideline.md`](labeling_guideline.md) | [`dataset_spec.md`](dataset_spec.md) | [`../vision/session_capture.py`](../vision/session_capture.py) | [`../vision/dataset_split.py`](../vision/dataset_split.py) | [`../vision/labeling/labeling_utils.py`](../vision/labeling/labeling_utils.py)

---

## 1. Mục Tiêu Tài Liệu

Trong bài toán giám sát kệ hàng thông minh đa phương thức (Camera + Load Cell), tập dữ liệu tự thu thập có hai rủi ro phương pháp luận nghiêm trọng nhất ở giai đoạn đầu (Sprint 05–06):
1. **Nhiễu nhãn (Label Noise) và bất nhất khi gán box che khuất:** Làm mô hình YOLOv8n học sai ranh giới vật thể, sai lệch chỉ số đếm `Count_vision` và làm nhiễu bước đối chiếu bất đồng với cân.
2. **Rò rỉ dữ liệu (Data Leakage) do chia `train/val/test` theo từng ảnh (image-level):** Làm các chỉ số đánh giá (`mAP@50`, `Exact Accuracy`) tăng giả tạo trên tập kiểm thử nội bộ nhưng sụp đổ khi triển khai sang phiên thu thập mới hoặc điều kiện ánh sáng khác.

Tài liệu này chuẩn hóa **Quy trình Kiểm soát Chất lượng Nhãn 3 Lớp (3-Layer Label QC)** và phân tích cơ chế chống rò rỉ dữ liệu bằng **Session-Stratified Group Split**.

---

## 2. Kiểm Soát Chất Lượng Nhãn (Label Quality Control — QC)

### 2.1. Quy tắc gán nhãn cốt lõi cho bài toán Smart Shelf

Kế thừa quy ước tại [`labeling_guideline.md`](labeling_guideline.md) và [`../vision/labeling/classes.txt`](../vision/labeling/classes.txt), hai lớp đối tượng mục tiêu được định nghĩa chặt chẽ:
* **Lớp `0` — `product`:** Sản phẩm trưng bày hợp lệ thuộc danh mục SKU theo dõi của kệ. Mỗi sản phẩm nhìn thấy được gán **đúng 1 bounding box** ôm sát phần nhìn thấy (bao gồm cả nắp chai/lon).
  * *Che khuất một phần (`low`/`medium`):* Chỉ vẽ box quanh **phần nhìn thấy thực sự**; không tự suy đoán hoặc kéo dài box ra vùng bị che khuất hoàn toàn phía sau.
  * *Che khuất hoàn toàn (`high`):* Không vẽ box cho sản phẩm vô hình. Khoảng chênh lệch $N_V < N_W$ trong trường hợp này là **bất đồng hợp lệ (valid occlusion disagreement)** mà tầng Fusion cần phát hiện, không phải lỗi gán nhãn.
* **Lớp `1` — `foreign_object`:** Vật thể lạ không thuộc hàng hóa của ô kệ (điện thoại, ví, chai nước cá nhân, vật cản). Lớp này được tách riêng để phục vụ chẩn đoán bất đồng và **không** cộng vào số lượng tồn kho `product_boxes` khi đối chiếu `gt_count`.
* **Ảnh kệ trống (`EMPTY`):** Không vẽ box nào, tạo tệp `.txt` rỗng hợp lệ (negative sample) và vẫn gán đủ `occlusion_level`, `lighting_level`.
* **Ảnh gốc sạch:** Tuyệt đối chỉ gán nhãn trên ảnh gốc chưa qua vẽ box hay phủ banner thông tin.

### 2.2. Quy trình QC 3 lớp (Three-Layer QC Pipeline)

| Tầng QC | Cơ chế thực hiện | Công cụ / Script | Tiêu chí đạt (Acceptance Gate) |
| :--- | :--- | :--- | :--- |
| **Lớp 1: Tự động hình học & Schema** | Kiểm tra định dạng 5 trường `<cls> <xc> <yc> <w> <h>`, tâm `xc, yc ∈ [0, 1]` và kích thước `w, h ∈ (0, 1]`, không tràn biên ảnh, không có box xoay (`rotation != 0`), không thiếu tệp `.txt`, độ phân giải ảnh đồng nhất trong session. | `python -m vision.labeling validate`<br>`python -m vision.dataset_split` | `errors == 0`; `100%` ảnh có tệp nhãn tương ứng; `100%` ảnh đạt độ phân giải chuẩn của rig. |
| **Lớp 2: Đối chiếu đa phương thức (Cross-Modal Sanity)** | So sánh `product_boxes` với `gt_count` trong `manifest.csv` / `frames_manifest.csv` và với $N_W = \text{round}(W_{\text{filtered}} / w_p)$. | `validate_yolo_labels(..., gt_counts)` | Với `occlusion_level = none`: `product_boxes == gt_count` đạt 100%. Với `medium`/`high`: mọi ca `product_boxes < gt_count` phải có giải thích hợp lệ (che khuất hàng sau). |
| **Lớp 3: Kiểm tra chéo 10% ngẫu nhiên (Peer Cross-Audit)** | Trích xuất ngẫu nhiên theo seed cố định $10\%$ số ảnh trên mọi `session` và `scenario` để rà soát lại độc lập. | `audit_10pct.csv` sinh tự động bởi `vision/dataset_split.py` | Box Recall $\ge 98\%$; IoU trùng khớp $\ge 0.80$ ở nhóm không che khuất; độ đồng thuận thuộc tính `occlusion`/`lighting` ($\kappa \ge 0.85$). |

### 2.3. Các lỗi gán nhãn thường gặp và cách xử lý

1. **Double-box trên một sản phẩm:** Hai box chồng lấn với $\text{IoU} > 0.7$ trên cùng một lon/chai $\rightarrow$ loại bỏ box thừa để tránh làm sai lệch ngưỡng NMS khi đánh giá (Sprint 06 R1).
2. **Nhầm `foreign_object` thành `product`:** Làm tăng giả `Count_vision` trong Kịch bản F $\rightarrow$ rà soát lại danh mục SKU của từng session trước khi chốt nhãn.
3. **Bỏ qua nhãn thuộc tính cấp ảnh:** Thiếu `occlusion_level` hoặc `lighting_level` trong Label Studio $\rightarrow$ bắt buộc `required="true"` trong [`../vision/labeling/label_config.xml`](../vision/labeling/label_config.xml) để EXP-2 và EXP-3 phân tầng được chính xác.

---

## 3. Phân Tích Data Leakage Khi Chia Theo Ảnh Thay Vì Theo Session

### 3.1. Bản chất dữ liệu kệ hàng từ camera cố định

Khi dùng script chụp tự động theo thời gian ([`../vision/session_capture.py`](../vision/session_capture.py)) với rig camera cố định (Sprint 05 H1), một phiên thu thập (`session_id`) kéo dài vài phút sẽ tạo ra chuỗi hàng chục khung hình liên tiếp $I_1, I_2, \dots, I_T$. Giữa các khung hình kế tiếp trong cùng một session:
* Phông nền kệ, kết cấu mặt gỗ/mica, vị trí đường phân chia ô kệ (`ROI`) gần như **bất biến**.
* Góc chiếu, cường độ nguồn sáng, phản xạ specular trên vỏ lon kim loại và bóng đổ **đồng nhất**.
* Bố cục sản phẩm giữa $I_t$ và $I_{t+1}$ thường chỉ sai khác rất nhỏ (nhiễu cảm biến CMOS hoặc rung nhẹ).

### 3.2. Bốn con đường rò rỉ dữ liệu (Leakage Vectors)

Nếu áp dụng phép chia ngẫu nhiên theo từng ảnh (`image-level random split`, ví dụ `sklearn.model_selection.train_test_split` trực tiếp trên danh sách ảnh):

1. **Temporal / Near-Duplicate Frame Leakage:** Khung hình $I_t$ rơi vào tập `train` trong khi khung hình kế tiếp $I_{t+1}$ (giống $>98\%$ về mặt pixel và vị trí bounding box) lại rơi vào tập `val` hoặc `test`. Detector học thuộc (*memorize*) chính xác tọa độ và hoa văn của cấu hình kệ đó thay vì học đặc trưng tổng quát của sản phẩm.
2. **Background & Illumination Fingerprint Leakage:** Mô hình nhận diện dựa vào *dấu vân tay môi trường* của buổi chụp (một bóng đèn LED cụ thể, vết xước trên khay kệ, hoặc vệt sáng cố định). Khi chuyển sang phiên chụp khác ngày (Sprint 13–14) hoặc đưa sang kệ thực địa (Sprint 21), hiệu năng tụt dốc đột ngột.
3. **Cross-Split Content Duplication:** Sao chép nhầm cùng một ảnh vào nhiều thư mục thử nghiệm khiến bản sao xuất hiện ở cả `train` và `test`.
4. **Fusion Threshold Leakage ($\tau_D, \tau_c$):** Trong kiến trúc Disagreement-Aware Fusion, các ngưỡng $\tau_D$ (bất đồng chuẩn hóa) và $\tau_c$ (độ tự tin thị giác) được chọn bằng grid-search trên tập `val` (Sprint 10 C4). Nếu `val` bị rò rỉ từ `train`, độ tự tin $C_v$ của YOLOv8n trên `val` sẽ **cao bất thường** (overconfident), dẫn đến chọn ngưỡng $\tau_c$ sai lệch và đánh giá quá lạc quan tỷ lệ kích hoạt Tier-2.

### 3.3. Hệ quả định lượng lên đánh giá thực nghiệm

| Chỉ số đánh giá | Chia theo ảnh (Leaked Split) | Chia theo session (Leakage-Free Split) | Tác động đến kết luận nghiên cứu |
| :--- | :--- | :--- | :--- |
| `mAP@50` & `Exact Accuracy` (Vision) | Bị thổi phồng giả tạo (inflated) | Phản ánh đúng khả năng tổng quát sang cấu hình mới | Tránh ngộ nhận mô hình Vision đã đủ tốt ở Kịch bản B/C |
| Calibration / Mean Confidence $C_v$ | Lệch cao giả tạo trên `val` | Phân bố tin cậy thực tế dưới ánh sáng/bố cục mới | Bảo đảm chọn đúng ngưỡng $\tau_c, \tau_D$ cho Fusion |
| Khoảng cách hiệu năng Fusion vs. Vision | Thu hẹp giả tạo (do Vision "nhớ bài") | Thể hiện trung thực lợi ích bù trừ của Load Cell | Đảm bảo tính liêm chính khoa học cho RQ1–RQ3 |

---

## 4. Giao Thức Chia Tập Chuẩn Hóa Theo Session (`S05-C2`)

Để triệt tiêu hoàn toàn data leakage, module [`../vision/dataset_split.py`](../vision/dataset_split.py) thực thi các ràng buộc bất biến sau:

1. **Đơn vị chia nguyên tử là `session_id`:** Mọi khung hình cùng thuộc một `session_id` phải đi cùng nhau vào **đúng một tập** (`train`, `val`, hoặc `test`). Gọi $S_{\text{train}}, S_{\text{val}}, S_{\text{test}}$ là tập hợp các `session_id` trong từng phân vùng, hệ thống bắt buộc:
   $$
   S_{\text{train}} \cap S_{\text{val}} = \emptyset, \qquad S_{\text{train}} \cap S_{\text{test}} = \emptyset, \qquad S_{\text{val}} \cap S_{\text{test}} = \emptyset
   $$
2. **Phân tầng theo kịch bản (Scenario-Stratified Group Split):** Các session được nhóm theo kịch bản A–F (`scenario`) trước khi gán vào `train/val/test` theo tỷ lệ mục tiêu (mặc định `70% / 15% / 15%`) với hạt giống cố định (`seed`). Nhờ đó, cả tập `val` lẫn `test` đều có đại diện của các kịch bản khó (che khuất, ánh sáng yếu, vật lạ) mà không bị trùng session.
3. **Kiểm định dấu vân tay nội dung (`SHA-256`):** Hàm `verify_yolo_split` tính mã băm `SHA-256` cho mọi tệp ảnh sau khi chia và báo lỗi ngay nếu phát hiện hai tệp ảnh có nội dung giống hệt nhau nằm ở hai split khác nhau.
4. **Đóng băng tập Test (Test-Set Lock — Mốc M3):** Toàn bộ tập `test` và mã băm của từng tệp được ghi lại trong `split_manifest.csv` và `split_report.json`; nghiêm cấm sử dụng tập `test` để điều chỉnh hyperparameter của YOLO hay chọn ngưỡng $(\tau_D, \tau_c)$ của bộ máy Fusion.
