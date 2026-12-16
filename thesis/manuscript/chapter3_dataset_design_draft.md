# Chương 3 (Bản Nháp Methodology — S05-W1): Thiết Kế Tập Dữ Liệu Đa Phương Thức & Kịch Bản Thực Nghiệm (Dataset Design: Scenarios A–F)

> **Mã tài liệu:** `S05-W1` (Sprint 05 — Thesis/Paper Dataset Design Draft)  
> **Đối tượng tích hợp:** Chương 3 (*Phương pháp & Thiết kế thực nghiệm*), Khóa luận Tốt nghiệp / Mục *Dataset Design* của bài báo hội nghị.  
> **Tham chiếu liên kết:** [`chapter3_weight_filter_and_state_machine_draft.md`](chapter3_weight_filter_and_state_machine_draft.md) | [`../../docs/dataset_spec.md`](../../docs/dataset_spec.md) | [`../../docs/label_qc_and_data_leakage_note.md`](../../docs/label_qc_and_data_leakage_note.md) | [`../../docs/retail_datasets_comparison_note.md`](../../docs/retail_datasets_comparison_note.md)

---

## 3.Y. Thiết Kế Tập Dữ Liệu Đa Phương Thức (SmartShelf-VW Dataset Design)

### 3.Y.1. Động Lực và Khoảng Trống Dữ Liệu Hiện Có

Các tập dữ liệu bán lẻ công khai quy mô lớn như **SKU-110K** (Goldman et al., 2019), **RPC** (Wei et al., 2020) và **RP2K** (Peng et al., 2020) đóng vai trò nền tảng cho bài toán phát hiện mật độ dày hoặc phân loại chi tiết SKU, nhưng không đáp ứng được yêu cầu thực nghiệm của hệ thống kệ hàng thông minh nhận biết bất đồng (Disagreement-Aware Smart Shelf). Cụ thể, các bộ dữ liệu trên thiếu hoàn toàn: (i) chuỗi tín hiệu trọng lượng đồng bộ từ cảm biến tải trọng (load cell), (ii) chuỗi khung hình liên tục theo phiên (`session`) từ camera cố định trước và sau các thao tác lấy/đặt hàng, và (iii) nhãn định lượng cho các chế độ xung đột vật lý giữa thị giác và cân nặng.

Do đó, nghiên cứu xây dựng tập dữ liệu đa phương thức **SmartShelf-VW** (*Smart Shelf Vision–Weight*) theo hai giai đoạn: **phiên bản v0** (300+ ảnh, 5 SKU đầu tiên phục vụ huấn luyện và kiểm định baseline thị giác ở Sprint 05–06) và **phiên bản v1** (mở rộng lên 10 SKU bán lẻ phổ biến — mì ly, lon nước ngọt, hộp sữa, chai đồ uống, gói bánh — bao phủ đầy đủ 6 kịch bản **A–F** và đóng băng tập kiểm thử bằng mã băm ở Mốc M3 / Sprint 14).

### 3.Y.2. Thiết Lập Rig Camera, Khung Kệ và Kiểm Soát Môi Trường

Để đảm bảo tính lặp lại giữa các phiên thu thập, dữ liệu được ghi nhận trên một khung kệ thử nghiệm chuẩn hóa với các tham số hình học và quang học cố định:

1. **Rig Camera Cố Định (Camera Rig v1):**
   * Camera RGB USB 1080p được gắn trên giá đỡ cố định ở mặt trước–trên của kệ, hướng nghiêng góc cố định nhìn bao quát toàn bộ mặt trưng bày của các ô kệ (`slot_01` $\dots$ `slot_K`).
   * Vị trí chân kệ và đường biên các ô kệ (`ROI`) được đánh dấu cố định trên mặt bàn thí nghiệm, bảo đảm mọi ảnh thu thập có **độ phân giải đồng nhất** (ví dụ $1280 \times 720$ px hoặc $1920 \times 1080$ px) và khung tọa độ nhất quán giữa các phiên.
   * Dữ liệu ảnh được thu tự động theo chu kỳ thời gian (`timestamp` chuẩn UTC ISO-8601 và Epoch ms) thông qua module [`../../vision/session_capture.py`](../../vision/session_capture.py) và lưu thành từng thư mục phiên độc lập (`<session_id>/frames/`), tuyệt đối lưu ảnh thô nguyên bản (không chồng khung vẽ hay chữ lên ảnh nguồn).
2. **Kiểm Soát Chiếu Sáng Có Định Lượng:**
   * Sử dụng nguồn đèn LED có thể điều chỉnh cường độ và vị trí, được hiệu chuẩn trước mỗi phiên bằng lux kế (`lux_measured`):
     * `normal` ($300 - 500\text{ lux}$): Ánh sáng cửa hàng tiêu chuẩn.
     * `low` ($< 100\text{ lux}$, mục tiêu $\approx 50\text{ lux}$): Ánh sáng yếu làm giảm tỷ lệ tín hiệu trên nhiễu (SNR) của cảm biến ảnh.
     * `harsh` ($> 1000\text{ lux}$): Đèn rọi trực diện gây chói/lóa cục bộ trên bề mặt lon kim loại và màng bọc nilon.
     * `uneven`: Chiếu lệch một bên tạo vùng tương phản gắt và bóng đổ dài trên mặt kệ.
3. **Kiểm Soát Mức Độ Che Khuất:**
   * Mức độ che khuất được thiết kế theo 4 bậc tương ứng với [`../../docs/dataset_spec.md`](../../docs/dataset_spec.md): `none` ($0\%$ — xếp 1 hàng thưa), `low` ($1\% - 20\%$ — xếp so le lộ phần lớn thân), `medium` ($21\% - 50\%$ — hàng sau bị che một nửa hoặc có tay người chắn một phần), và `high` ($> 50\%$ — xếp nhiều hàng thẳng trục trước–sau khiến sản phẩm phía sau bị khuất hoàn toàn khỏi góc máy).

### 3.Y.3. Lược Đồ Hợp Đồng Dữ Liệu Đa Phương Thức (Multimodal Data Contract)

Mỗi mẫu quan trắc đồng bộ tại thời điểm $t$ được biểu diễn theo lược đồ chuẩn 8 trường tại [`../../docs/dataset_spec.md`](../../docs/dataset_spec.md):
`timestamp`, `frame_path`, `raw_weight`, `filtered_weight`, `gt_count`, `gt_sku`, `occlusion_level`, `lighting_level`, kết hợp với siêu dữ liệu phiên (`session_meta.json`: `session_id`, `scenario`, `lux_measured`, `resolution`, `rig_notes`) và mã kiểm toàn vẹn tệp `sha256` trong `frames_manifest.csv`.

---

### 3.Y.4. Đặc Tả Chi Tiết Các Kịch Bản Thực Nghiệm A–F

Tập dữ liệu được cấu trúc xoay quanh **6 kịch bản thực nghiệm cốt lõi (A–F)**, được thiết kế có chủ đích để kích hoạt lần lượt trạng thái đồng thuận và từng chế độ bất đồng vật lý đặc trưng trong hệ thống AIoT Smart Shelf:

| Mã | Tên Kịch Bản | Điều Kiện Thiết Lập (Môi Trường & Bố Cục) | Hành Vi Dự Kiến (Vision vs. Weight) | Chế Độ Bất Đồng & Mục Tiêu Kiểm Định |
| :---: | :--- | :--- | :--- | :--- |
| **A** | **Kệ thường / Đồng thuận cơ sở** *(Baseline Normal)* | Sản phẩm đặt thưa, 1 hàng ngang; `occlusion = none` ($0\%$); `lighting = normal` ($300 - 500\text{ lux}$). Bao gồm trạng thái kệ trống (`EMPTY`), tồn kho thấp và đầy đủ. | $N_V = N_W = N_{\text{gt}}$; độ tự tin thị giác cao ($C_v \ge \tau_c$); sai lệch chuẩn hóa $|z| \le \tau_D$. | **Concordant (Tier-1 Fast-Path):** Thiết lập đường nền độ chính xác và kiểm tra zero-drift trên cân (`EXP-1`). |
| **B** | **Kệ dày đặc & Che khuất tầng sâu** *(Dense & Occlusion)* | Sản phẩm xếp cụm dày hoặc 2–3 hàng theo chiều sâu với 3 mức che khuất có kiểm soát ($0\%$, $\approx 30\%$, $> 50\%$); `lighting = normal`. | $N_V < N_W$ do sản phẩm phía sau bị che khuất khỏi đường ngắm camera trong khi load cell vẫn đo đủ tổng khối lượng $N_{\text{gt}} \cdot w_p$. | **Occlusion-Dominant Disagreement:** Kiểm chứng khả năng giảm MAE nhờ ưu tiên Weight ở `EXP-2` và kích hoạt Tier-2. |
| **C** | **Ánh sáng suy biến & Nhiễu quang học** *(Degraded Lighting)* | Giảm ánh sáng xuống ngưỡng tối (`low`, $\approx 50\text{ lux}$), rọi lóa trực tiếp (`harsh`, $>1000\text{ lux}$), hoặc chiếu lệch tạo bóng đổ đậm (`uneven`). | Ảnh tối/lóa làm bounding box nhấp nháy hoặc tụt độ tự tin ($C_v < \tau_c$), có thể bỏ sót vật thể hoặc sinh false positive từ bóng đổ; cân vẫn ổn định. | **Vision Degradation / Confidence-Gated:** Kiểm định cơ chế chuyển quyền sang Weight khi $C_v < \tau_c$ trong `EXP-3`. |
| **D** | **Tương tác động: Lấy & Đặt hàng** *(Dynamic Pick/Restock)* | Chuỗi thao tác thực tế theo thời gian: lấy 1 sản phẩm (`single pickup`), lấy liên tiếp/nhiều sản phẩm (`multi-item pickup`), và bổ sung/trả hàng (`restock`) trên đa dạng SKU. | Tín hiệu cân chuyển pha qua `IDLE -> DISTURBED -> SETTLING -> STABLE`; sau $T_{\text{settle}}$, $\Delta W$ phản ánh đúng số lượng lấy/đặt và kích hoạt chụp Vision. | **Event-Triggered Verification:** Kiểm định độ nhạy FSM + CUSUM, tỷ lệ tiết kiệm suy luận (`EXP-5`) và độ trễ P50/P95 (`EXP-6`). |
| **E** | **Nhiễu tiếp xúc cơ học** *(Contact Spike / Hand Leaning)* | Khách hàng tỳ tay lên thành kệ, rung chấn khung cơ khí, hoặc đưa tay chạm vào kệ rồi rút ra mà **không** lấy/thêm sản phẩm ($\sigma_t > 5\text{ g}$, xung lực $\Delta W$ lớn tức thời). | Cân ghi nhận xung lực tăng vọt giả mạo ($N_W > N_{\text{gt}}$, cờ `is_settled = false`); Camera xác nhận số lượng vật thể không đổi ($N_V = N_{\text{gt}}$) với $C_v$ ổn định. | **Contact-Spike / False-Alert Suppression:** Kiểm định bộ lọc hai tầng, Debounce/Hysteresis và quyền ưu tiên Vision tránh báo động giả (`EXP-1`, `EXP-4`). |
| **F** | **Bất đồng giả lập & Đặt sai ô / Vật lạ** *(Simulated Conflict & Misplacement)* | Ba biến thể chẩn đoán: **(F1)** đặt vật lạ (`foreign_object`, ví dụ điện thoại/chai cá nhân) lên ô kệ; **(F2)** tráo đổi/đặt nhầm SKU có khối lượng tương đương sang ô khác (`slot_conflict`); **(F3)** kết hợp che khuất sâu làm thiếu sản phẩm quan sát được. | **(F1)** Cân báo dư khối lượng nhưng Vision phát hiện `foreign_object`; **(F2)** Cân không phân biệt được SKU đồng khối lượng trong khi Vision phát hiện sai nhãn/ô; **(F3)** kích hoạt chẩn đoán Tier-2. | **Diagnostic Disagreement Resolution:** Kiểm định ma trận phân loại bất đồng, cảnh báo `MISMATCH`/`FOREIGN_OBJECT` và ablation study (`EXP-1`, `EXP-4`). |

```text
  [Kịch bản A] ──> Đồng thuận (|z| <= tau_D, C_v >= tau_c) ──────> Chấp nhận nhanh (Tier-1)
  [Kịch bản B] ──> N_V < N_W, cân ổn định (is_settled = true) ───> Ưu tiên Weight (Occlusion)
  [Kịch bản C] ──> C_v < tau_c (tối / lóa / bóng đổ) ──────────> Confidence-Gated -> Weight
  [Kịch bản D] ──> Chuyển pha ΔW ổn định (STABLE) ───────────────> Đánh thức Camera (Event-Triggered)
  [Kịch bản E] ──> Xung lực cân (is_settled = false), Vision ổn định ─> Loại nhiễu, giữ Vision
  [Kịch bản F] ──> Vật lạ / Sai SKU cùng khối lượng ─────────────> Cảnh báo chẩn đoán (Tier-2)
```

---

### 3.Y.5. Gán Nhãn, Kiểm Soát Chất Lượng và Chia Tập Theo Session Chống Rò Rỉ Dữ Liệu

1. **Chuẩn hóa gán nhãn YOLO:** Toàn bộ ảnh gốc được gán nhãn bằng Label Studio với cấu hình hai lớp (`0: product`, `1: foreign_object`) kèm thuộc tính cấp ảnh (`occlusion_level`, `lighting_level`) theo quy trình tại [`../../docs/labeling_guideline.md`](../../docs/labeling_guideline.md). Với sản phẩm bị che khuất hoàn toàn ở Kịch bản B/F, người gán nhãn **không vẽ box suy đoán** để giữ nguyên tín hiệu bất đồng tự nhiên giữa hai cảm biến.
2. **Kiểm soát chất lượng 3 tầng & kiểm tra chéo 10%:** Mọi tệp nhãn trải qua kiểm tra cú pháp tự động (`vision.labeling validate`), đối chiếu chéo với `gt_count` theo mức độ che khuất, và rà soát ngẫu nhiên $10\%$ số ảnh trên toàn bộ các phiên (`audit_10pct.csv`).
3. **Chia `train / val / test` theo `session_id`:** Để triệt tiêu hiện tượng rò rỉ dữ liệu giữa các khung hình gần giống nhau trong cùng một lần quay/chụp cố định (xem phân tích chi tiết tại [`../../docs/label_qc_and_data_leakage_note.md`](../../docs/label_qc_and_data_leakage_note.md)), module [`../../vision/dataset_split.py`](../../vision/dataset_split.py) thực hiện **Scenario-Stratified Group Split** theo tỷ lệ `70% / 15% / 15%` trên đơn vị `session_id`. Bộ kiểm tra tự động xác nhận:
   * Tập `session_id` của `train`, `val`, `test` hoàn toàn rời nhau ($S_{\text{train}} \cap S_{\text{val}} = S_{\text{train}} \cap S_{\text{test}} = S_{\text{val}} \cap S_{\text{test}} = \emptyset$).
   * Không tồn tại tệp ảnh trùng mã băm `SHA-256` giữa các phân vùng.
   * Tập `test` được đóng băng trước khi tiến hành loạt thực nghiệm đối sánh **EXP-1 $\dots$ EXP-6** và không được dùng để hiệu chỉnh ngưỡng $(\tau_D, \tau_c)$ hay siêu tham số detector.
