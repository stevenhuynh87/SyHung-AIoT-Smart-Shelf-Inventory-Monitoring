# Tài Liệu Đọc & So Sánh Dataset Bán Lẻ: RP2K, SKU-110K, RPC và Định Hướng Dataset SmartShelf-VW

> **Mã tài liệu:** `S05-R2` (Sprint 05 — Dataset Literature Reading & Comparative Note)  
> **Dự án:** Disagreement-Aware Vision and Weight Sensor Fusion for AIoT Smart Shelf Inventory Monitoring  
> **Tham chiếu liên kết:** [`literature_matrix.md`](literature_matrix.md) | [`dataset_spec.md`](dataset_spec.md) | [`../vision/sku110k_subset.py`](../vision/sku110k_subset.py) | [`../thesis/manuscript/chapter3_dataset_design_draft.md`](../thesis/manuscript/chapter3_dataset_design_draft.md)

---

## 1. Mục Tiêu Khảo Sát

Trước khi tự thu thập tập dữ liệu đa phương thức quy mô v0 (300+ ảnh ở Sprint 05) và v1 (10 SKU ở Sprint 14), nhóm nghiên cứu phân tích ba bộ dữ liệu bán lẻ công khai tiêu biểu trong tài liệu khoa học — **RP2K**, **SKU-110K** và **RPC** — nhằm:
1. Rút kinh nghiệm về **quy trình thu thập ảnh**, kiểm soát ánh sáng/góc chụp và thiết kế siêu dữ liệu (metadata).
2. Xác định rõ **khoảng trống dữ liệu (Dataset Gap)** khiến không thể chỉ dùng bộ dữ liệu công khai có sẵn để kiểm chứng các câu hỏi nghiên cứu **RQ1–RQ3**.
3. Định vị vai trò bổ trợ của từng dataset công khai trong pipeline huấn luyện và đánh giá của đề tài.

---

## 2. Phân Tích Chi Tiết Từng Bộ Dữ Liệu

### 2.1. RP2K — Retail Product 2K (Peng et al., 2020)

* **Tài liệu gốc:** Peng, J., Xiao, C., & Li, Y. (2020). *RP2K: A Large-Scale Retail Product Dataset for Fine-Grained Image Classification*. arXiv:2006.12634.
* **Quy mô & Cấu trúc:** Khoảng **2.000 danh mục SKU** bán lẻ thực tế với hơn **390.000+ ảnh** sản phẩm đã cắt (cropped object images) và tập ảnh kệ hàng gốc thu thập tại nhiều cửa hàng bán lẻ khác nhau, kèm hệ thống nhãn phân cấp (*meta-category* $\rightarrow$ *SKU*).
* **Phương pháp thu thập:**
  * Ảnh được chụp trực tiếp trên **kệ hàng thực tế tại siêu thị/cửa hàng** (in-situ shelf capture) dưới điều kiện ánh sáng tự nhiên và đèn huỳnh quang thực địa, không dựng trong studio.
  * Sau khi chụp khung cảnh kệ, các sản phẩm riêng lẻ được cắt khung và gắn nhãn SKU chi tiết, tập trung vào các cặp sản phẩm **cực kỳ giống nhau về hình dáng/bao bì** (chỉ khác hương vị, dung tích hoặc chi tiết nhỏ trên nhãn).
* **Điểm mạnh đối với đề tài:**
  * Phản ánh sát nhất bài toán **fine-grained SKU confusion** trong bán lẻ (ví dụ lon Coca-Cola 330 ml, Coca Zero 330 ml và Pepsi 330 ml có khối lượng gần như trùng nhau ~355 g). Đây chính là lý do **Weight-Only thất bại về ngữ nghĩa** và cần Vision định danh SKU.
  * Cung cấp mẫu hình thực tế về độ biến thiên ánh sáng và góc nghiêng trên kệ bán lẻ.
* **Hạn chế đối với đề tài:**
  * Bài toán trọng tâm của RP2K là **phân loại ảnh đơn sản phẩm (crop-level classification)**, không phải đếm số lượng theo vùng ô kệ (`slot-level counting`) từ góc máy cố định.
  * **Không có dữ liệu cảm biến trọng lượng (load cell)**, không có chuỗi sự kiện tương tác theo thời gian (pick/restock), và không gắn nhãn định lượng mức độ che khuất (`occlusion_level`).

### 2.2. SKU-110K (Goldman et al., CVPR 2019)

* **Tài liệu gốc:** Goldman, E., Herzig, R., Eisenschtat, A., Goldberger, J., & Hassner, T. (2019). *Precise Detection in Densely Packed Scenes*. CVPR 2019 (xem [`literature_matrix.md`](literature_matrix.md) #5).
* **Quy mô & Cấu trúc:** **11.762 ảnh** chụp kệ siêu thị toàn cảnh với hơn **1,73 triệu bounding box** (`8.233` ảnh train, `588` ảnh val, `2.941` ảnh test trong phân chia chuẩn `train.txt/val.txt/test.txt`).
* **Phương pháp thu thập:**
  * Thu thập bằng camera cầm tay/điện thoại tại nhiều siêu thị trên thế giới, lấy bối cảnh kệ trưng bày mật độ cực dày (hàng trăm vật thể sát nhau trong một khung hình).
  * Chỉ gán **1 lớp duy nhất (`object`)** cho mọi vật phẩm trên kệ; không phân biệt SKU cụ thể.
* **Vai trò trong dự án:**
  * Được sử dụng trực tiếp trong Sprint 02 (`S02-C3`) qua module [`../vision/sku110k_subset.py`](../vision/sku110k_subset.py) và notebook [`../notebooks/S02_C3_yolov8n_sku110k_colab.ipynb`](../notebooks/S02_C3_yolov8n_sku110k_colab.ipynb) để kiểm thử khả năng học của `YOLOv8n` và kiểm định pipeline `fusion.metrics` (`Counting MAE`, `Exact Accuracy`, `mAP`).
* **Hạn chế đối với đề tài:**
  * Chỉ có 1 class (`object`), thiếu lớp `foreign_object` và không phân biệt được SKU đặt nhầm ô (Kịch bản F).
  * Ảnh tĩnh đơn lẻ (one-shot photos), không có khái niệm `session` theo thời gian từ camera cố định, không có cảm biến trọng lượng và không có kịch bản thao tác động (`PICKUP`/`RESTOCK`).

### 2.3. RPC — Retail Product Checkout (Wei et al., IEEE TPAMI 2020)

* **Tài liệu gốc:** Wei, X.-S., Cui, Q., Yang, L., Wang, P., & Ling, H. (2020). *RPC: A Large-Scale Retail Product Checkout Dataset*. IEEE TPAMI (xem [`literature_matrix.md`](literature_matrix.md) #8).
* **Quy mô & Cấu trúc:** **200 danh mục sản phẩm**, tổng cộng **83.739 ảnh** (gồm `53.739` ảnh đơn sản phẩm chụp trên bàn xoay đa góc và `30.000` ảnh bàn thanh toán nhiều món lộn xộn với 3 mức độ dày đặc: *Easy*, *Medium*, *Hard*).
* **Phương pháp thu thập:**
  * Thiết kế **thu thập có kiểm soát** phân tầng theo độ khó (*clutter levels*), tách biệt rõ các ca dễ, trung bình và che khuất/chồng lấn nặng, kèm các chỉ số đặc thù cho bài toán đếm: *Checkout Accuracy (`cAcc`)*, *Mean Counting Error (`mCD`)*.
* **Bài học & Hạn chế đối với đề tài:**
  * **Bài học phương pháp:** Cách RPC phân tầng tập đánh giá theo mức độ che khuất/lộn xộn là hình mẫu trực tiếp cho việc phân tầng `occlusion_level` (`none`, `low`, `medium`, `high`) và phân tách bài thực nghiệm **EXP-2** trong luận văn.
  * **Hạn chế:** Bối cảnh RPC là **camera nhìn từ trên xuống mặt bàn thu ngân (top-down checkout)**, khác biệt vật lý hoàn toàn với **camera nhìn mặt trước/chéo vào kệ trưng bày nhiều hàng sâu (front/oblique shelf view)**, đồng thời cũng không có tín hiệu Load Cell đi kèm.

---

## 3. Bảng So Sánh Tổng Hợp Các Bộ Dữ Liệu

| Tiêu chí so sánh | **RP2K** (2020) | **SKU-110K** (CVPR 2019) | **RPC** (TPAMI 2020) | **SmartShelf-VW** *(Dataset của đề tài)* |
| :--- | :--- | :--- | :--- | :--- |
| **Bài toán mục tiêu** | Fine-grained SKU Classification | Dense Object Detection & Counting | Checkout Counting & Recognition | **Disagreement-Aware Inventory Fusion & Counting** |
| **Quy mô** | ~2.000 SKU; >390k ảnh | 11.762 ảnh; >1,73M boxes | 200 SKU; 83.739 ảnh (30k checkout) | v0: 300+ ảnh (5 SKU); v1: 10 SKU, Kịch bản A–F |
| **Không gian lớp nhãn** | 2.000 SKU phân cấp | 1 lớp (`object`) | 200 SKU bán lẻ | `product`, `foreign_object` + `gt_sku` / `gt_count` |
| **Góc nhìn & Bối cảnh** | Mặt trước kệ cửa hàng (crop từng món) | Toàn cảnh kệ siêu thị nhiều góc | Từ trên xuống bàn checkout (studio) | **Rig camera cố định mặt trước/chéo 15–30° vào 1–3 ô kệ** |
| **Kiểm soát che khuất & ánh sáng** | Tự nhiên (không gắn nhãn định lượng) | Tự nhiên (mật độ cao, không có nhãn lux/occlusion) | Có 3 mức clutter (`Easy/Medium/Hard`), ánh sáng studio | **Gắn nhãn tường minh `occlusion_level` (4 mức) & `lighting_level` (4 mức, 50 vs 300+ lux)** |
| **Cảm biến trọng lượng (Load Cell)** | Không | Không | Không | **Có (`raw_weight`, `filtered_weight`, `is_settled`, `ΔW`) đồng bộ theo timestamp** |
| **Dữ liệu chuỗi thời gian / Sự kiện** | Không (ảnh rời rạc) | Không (ảnh rời rạc) | Không (ảnh rời rạc) | **Có (chụp theo `session_id`, sự kiện `PICKUP`/`RESTOCK`/`HAND_LEANING`)** |
| **Chiến lược chia tập (Split)** | Theo sản phẩm / ảnh | Theo ảnh siêu thị (`train/val/test`) | Theo ảnh mẫu & kịch bản clutter | **Bắt buộc theo `session_id` (Scenario-Stratified Group Split) để chống Data Leakage** |

---

## 4. Kết Luận & Bài Học Áp Dụng Cho Luận Văn (Sprint 05–14)

1. **Tính tất yếu của việc tự thu thập dữ liệu (`SmartShelf-VW`):** Không có bất kỳ bộ dữ liệu công khai nào (kể cả RP2K, SKU-110K hay RPC) cung cấp đồng thời khung hình RGB cố định trên kệ, tín hiệu trọng lượng vi phân từ Load Cell, siêu dữ liệu ánh sáng/che khuất định lượng, và các kịch bản xung đột bất đồng (hand leaning, foreign object, che khuất hàng sau).
2. **Tận dụng hợp lý dữ liệu công khai:**
   * Dùng **SKU-110K** để kiểm thử quy trình huấn luyện `YOLOv8n` và tiền huấn luyện/đối chứng khả năng tách box trong cảnh dày (`S02-C3`).
   * Kế thừa triết lý phân tầng độ khó theo mức che khuất của **RPC** để thiết kế bộ 6 kịch bản **A–F** và hai bài thực nghiệm **EXP-2 / EXP-3**.
   * Kế thừa nhận thức về độ tương đồng bao bì từ **RP2K** để đưa các SKU cùng trọng lượng vào **Kịch bản F** (đặt nhầm SKU/ô), chứng minh vai trò không thể thay thế của thị giác trong việc gán ngữ nghĩa mà Weight-Only bị mù.
3. **Chuẩn hóa ngay từ khâu thu thập (`S05-C1` & `S05-C2`):** Áp dụng lưu trữ theo `session_id`, ghi `timestamp` đồng bộ và siêu dữ liệu điều kiện ngay lúc chụp để tránh lỗi thiếu nhãn môi trường như các dataset đại trà, đồng thời đảm bảo chia `train/val/test` theo `session` không rò rỉ dữ liệu.
