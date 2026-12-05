# Chương 3 (Bản Nháp Methodology — S04-W1): Xử Lý Tín Hiệu Cảm Biến Trọng Lượng & Máy Trạng Thái Phát Hiện Sự Kiện

> **Mã tài liệu:** `S04-W1` (Sprint 04 — Thesis Methodology Draft)  
> **Đối tượng tích hợp:** Chương 3 (*Phương pháp đề xuất / Kiến trúc hệ thống*), Khóa luận Tốt nghiệp.

---

## 3.X. Phân Hệ Cảm Biến Trọng Lượng: Lọc Nhiễu Hai Tầng và Máy Trạng Thái Hữu Hạn

Trong bài toán giám sát tồn kho trên kệ hàng bán lẻ, tín hiệu thô $r_t$ thu được từ bộ chuyển đổi tương tự–số HX711 (24-bit ADC) thường chịu ảnh hưởng bởi ba nguồn nhiễu chính: (i) xung gai đột biến (impulse spikes) khi khách hàng đặt/nhấc sản phẩm mạnh hoặc va chạm khung kệ, (ii) dao động tắt dần cơ học của thanh cảm biến tải trọng (load cell beam) trong giai đoạn quá độ, và (iii) nhiễu trắng điện tử tần số thấp. Để đảm bảo dữ liệu trọng lượng đầu vào cho bộ máy dung hợp đa phương thức (Disagreement-Aware Fusion Engine) có độ tin cậy cao, phân hệ nhúng trên ESP32 triển khai kiến trúc xử lý gồm **hai tầng lọc số** kết hợp **máy trạng thái hữu hạn 4 pha** và **bộ phát hiện điểm thay đổi CUSUM**.

### 3.X.1. Chuỗi Lọc Nhiễu Số Hai Tầng (Two-Stage Digital Filtering)

Tại mỗi chu kỳ lấy mẫu $\Delta t = 150\text{ ms}$ (tốc độ phần cứng HX711 cố định ở $10\text{ SPS}$ nhằm triệt tiêu nhiễu lưới điện $50/60\text{ Hz}$), giá trị trọng lượng thô $r_t$ đi qua hai tầng lọc nối tiếp:

1. **Tầng 1 — Bộ lọc Trung vị Trượt (Sliding Median Filter, $N_m = 5$):**
   $$
   m_t = \text{median}\left(r_{t-4}, r_{t-3}, r_{t-2}, r_{t-1}, r_t\right)
   $$
   Bộ lọc phi tuyến này loại bỏ triệt để các xung nhiễu đơn lẻ (outliers) do va chạm cơ học mà không làm trễ hoặc làm mờ biên độ bước nhảy thực tế khi hàng hóa được đặt lên kệ.

2. **Tầng 2 — Bộ lọc Trung bình Trượt và Độ lệch chuẩn Cục bộ (Moving Average, $N_a = 5$):**
   $$
   W_t = \frac{1}{N_a} \sum_{i=0}^{N_a - 1} m_{t-i}, \qquad \sigma_t = \sqrt{\frac{1}{N_a} \sum_{i=0}^{N_a - 1} \left(m_{t-i} - W_t\right)^2}
   $$
   Trong đó $W_t$ là trọng lượng đã làm mịn đại diện cho trạng thái tải hiện tại của ô kệ, còn $\sigma_t$ đóng vai trò chỉ báo định lượng cho mức độ dao động tức thời của tín hiệu.

### 3.X.2. Máy Trạng Thái Ổn Định 4 Pha (`IDLE → DISTURBED → SETTLING → STABLE`)

Để giải quyết hiện tượng đọc sai trong giai đoạn tay người đang chạm kệ hoặc hàng đang rung lắc, hệ thống mô hình hóa quá trình tương tác trên mỗi ô kệ bằng máy trạng thái hữu hạn (Finite State Machine — FSM) gồm 4 trạng thái (Hình 3.X):

```text
   [Biến động: σ > 5g HOẶC |ΔW| >= 20g HOẶC CUSUM kích hoạt]
  ┌────────────────────────────────────────────────────────┐
  │                                                        ▼
(IDLE) ◀────── (STABLE: Chốt ΔW & Phát PICKUP/RESTOCK)  (DISTURBED)
                    ▲                                      │  ▲
                    │ [Ổn định liên tục >= T_settle (2.0s)]│  │ [Nhiễu lại]
                    └─────────── (SETTLING) ◀──────────────┘  │
                                     │                        │
                                     └────────────────────────┘
                        [Thỏa Hysteresis: σ <= 5g VÀ |ΔW| <= 8g]
```

* **`IDLE` (Trạng thái chờ tĩnh):** Kệ không có tương tác mới; hệ thống duy trì đường nền tham chiếu $\mu_0$ và không kích hoạt suy luận thị giác dư thừa.
* **`DISTURBED` (Trạng thái nhiễu động):** Được kích hoạt ngay khi độ lệch chuẩn $\sigma_t > \sigma_{\text{th}}$ ($5.0\text{ g}$), bước nhảy tức thời $|W_t - W_{t-1}| \ge T_{\text{high}}$ ($20.0\text{ g}$), hoặc bộ dò **CUSUM hai phía** vượt ngưỡng quyết định $h$:
  $$
  S_t^+ = \max\left(0,\; S_{t-1}^+ + (W_t - \mu_0) - k\right), \qquad S_t^- = \max\left(0,\; S_{t-1}^- - (W_t - \mu_0) - k\right)
  $$
  với $k = 8.0\text{ g}$ và $h = 35.0\text{ g}$. Cơ chế CUSUM cho phép phát hiện chính xác cả các biến đổi trọng lượng nhỏ nhưng kéo dài (như gói hàng nhẹ) mà vẫn kháng nhiễu trắng.
* **`SETTLING` (Trạng thái quá độ đang lắng):** Áp dụng **ngưỡng trễ Hysteresis** ($T_{\text{low}} = 8.0\text{ g} < T_{\text{high}} = 20.0\text{ g}$) để tránh nhấp nháy trạng thái, kết hợp **Debounce theo thời gian** $T_{\text{settle}} = 2.0\text{ s}$ (nằm trong dải $1.5\text{–}3.0\text{ s}$). Nếu xuất hiện rung chấn trong khoảng $2.0\text{ s}$ này, bộ đếm thời gian bị đặt lại và hệ thống quay về `DISTURBED`.
* **`STABLE` (Trạng thái chốt sự kiện):** Khi tín hiệu giữ ổn định trọn vẹn $T_{\text{settle}}$, hệ thống tính độ biến thiên ròng $\Delta W = W_t - \mu_0$. Nếu $|\Delta W| \ge 30.0\text{ g}$, sự kiện **`RESTOCK`** ($\Delta W > 0$) hoặc **`PICKUP`** ($\Delta W < 0$) được phát hành qua MQTT kèm cờ `is_settled = true`, đồng thời cập nhật $\mu_0 \leftarrow W_t$ và đặt lại bộ tích lũy CUSUM trước khi quay về `IDLE`.
