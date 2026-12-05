# Ghi Chú Nghiên Cứu: Phát Hiện Thay Đổi (CUSUM), Event-Based Sampling, Debounce và Hysteresis

> **Mã tài liệu:** `S04-R1` & `S04-R2` (Sprint 04 — Reading & Technical Synthesis)  
> **Dự án:** Disagreement-Aware Vision and Weight Sensor Fusion for AIoT Smart Shelf Inventory Monitoring  
> **Tham chiếu mã nguồn:** [`fusion/weight_state_machine.py`](file:///c:/Users/ADMIN/Documents/Disagreement-Aware%20Vision%20and%20Weight%20Sensor%20Fusion%20for%20AIoT%20Smart%20Shelf%20Inventory%20Monitoring/fusion/weight_state_machine.py), [`firmware/esp32_hx711_mqtt/esp32_hx711_mqtt.ino`](file:///c:/Users/ADMIN/Documents/Disagreement-Aware%20Vision%20and%20Weight%20Sensor%20Fusion%20for%20AIoT%20Smart%20Shelf%20Inventory%20Monitoring/firmware/esp32_hx711_mqtt/esp32_hx711_mqtt.ino)

---

## 1. Phát Hiện Thay Đổi Bằng Ngưỡng Cố Định vs. Thuật Toán CUSUM (`S04-R1`)

### 1.1. Hạn chế của ngưỡng cố định (Fixed-Threshold $\Delta W$)
Phương pháp đơn giản nhất là so sánh $|W_t - W_{t-1}| \ge \theta$ (hoặc $|W_t - \mu_0| \ge \theta$). Tuy nhiên:
* Nếu đặt $\theta$ **quá nhỏ**: dễ báo động giả (false alarm) khi có nhiễu rung hoặc trôi điểm không (zero drift).
* Nếu đặt $\theta$ **quá lớn**: dễ bỏ sót các sản phẩm nhẹ (gói snack $35\text{–}80\text{g}$) hoặc các thay đổi diễn ra từ từ qua nhiều mẫu liên tiếp do bộ lọc làm mượt (moving average).

### 1.2. Thuật toán Two-Sided CUSUM (Cumulative Sum)
Để khắc phục nhược điểm trên, ta sử dụng kiểm định **CUSUM hai phía** tích lũy các độ lệch nhỏ liên tiếp so với đường nền $\mu_0$:

$$
S_t^+ = \max\left(0,\; S_{t-1}^+ + (W_t - \mu_0) - k\right)
$$

$$
S_t^- = \max\left(0,\; S_{t-1}^- - (W_t - \mu_0) - k\right)
$$

Trong đó:
* $\mu_0$ (`baseline_g`): Trọng lượng ổn định ngay trước đó trên khay kệ.
* $k$ (`cusum_k_g = 8.0 g`): Tham số bù nhiễu (slack/allowance), giúp triệt tiêu nhiễu trắng biên độ nhỏ hơn $k$ để $S_t^+, S_t^-$ tự quay về $0$.
* $h$ (`cusum_h_g = 35.0 g`): Ngưỡng quyết định. Khi $S_t^+ \ge h$ $\rightarrow$ phát hiện xu hướng **đặt thêm hàng (`RESTOCK`)**; khi $S_t^- \ge h$ $\rightarrow$ phát hiện xu hướng **lấy hàng (`PICKUP`)**.
* Ngay khi trạng thái kệ ổn định trở lại (`STABLE`), hệ thống cập nhật $\mu_0 \leftarrow W_t$ và reset $S_t^+ = S_t^- = 0$.

---

## 2. Lấy Mẫu Hướng Sự Kiện (Event-Based Sampling) (`S04-R1`)

Thay vì ép ESP32 gửi gói tin MQTT và kích hoạt mô hình YOLO liên tục ở tần số cố định (ví dụ mỗi $150\text{ ms}$), **Event-Based Sampling** chỉ kích hoạt xử lý Vision + MQTT ở 3 thời điểm có ý nghĩa:
1. **Chuyển pha trọng lượng (`weightChanged` / `STABLE` event):** Khi hoàn tất một thao tác lấy/đặt hàng ($\Delta W \ge 30\text{g}$).
2. **Chuyển trạng thái ổn định (`settledTransition`):** Chuyển từ `DISTURBED` $\to$ `SETTLING` $\to$ `STABLE`.
3. **Heartbeat định kỳ (`5000 ms`):** Gửi một gói tin duy trì kết nối để Dashboard biết cảm biến vẫn online khi kệ hoàn toàn đứng yên.

**Lợi ích cốt lõi:** Giảm tới **$>80\%$** số lần suy luận GPU/CPU cho Camera Vision (tiết kiệm năng lượng biên và băng thông Wi-Fi/MQTT) mà không làm mất bất kỳ sự kiện tồn kho thực tế nào.

---

## 3. Debounce và Hysteresis Trong Cảm Biến Trọng Lượng (`S04-R2`)

### 3.1. Hysteresis (Ngưỡng trễ Schmitt Trigger)
Nếu chỉ dùng 1 ngưỡng duy nhất $T$ để phân biệt "đang rung" và "đã yên", khi dao động nằm mấp mé quanh $T$, trạng thái sẽ nhảy qua lại liên tục (**chattering**). Giải pháp dùng **hai ngưỡng tách biệt**:
* **Ngưỡng vào vùng nhiễu ($T_{\text{high}}$ = `20.0 g`):** Chỉ khi bước nhảy $|W_t - W_{t-1}| \ge 20\text{ g}$ (hoặc $\sigma > 5\text{ g}$ hoặc CUSUM kích hoạt) thì chuyển `IDLE -> DISTURBED`.
* **Ngưỡng thoát về vùng yên ($T_{\text{low}}$ = `8.0 g`):** Khi đang ở `DISTURBED`, phải đợi bước nhảy hạ xuống dưới $8\text{ g}$ và $\sigma \le 5\text{ g}$ mới được phép sang `SETTLING`. Khoảng cách $20 - 8 = 12\text{ g}$ tạo vùng trễ bảo vệ hoàn toàn khỏi hiện tượng nhấp nháy trạng thái.

### 3.2. Debounce theo thời gian (Time-Based Debounce)
Khi người dùng đặt chai nước lên kệ, lò xo cơ học và thanh nhôm load cell bị dao động tắt dần trong khoảng $0.5\text{–}1.5\text{ s}$. Nếu chốt số lượng ngay tại giây đầu tiên có thể đọc sai do lực quán tính hoặc tay khách hàng còn tì nhẹ lên khay.
* **Cơ chế:** Trạng thái `SETTLING` yêu cầu tín hiệu giữ vững độ ổn định ($\sigma \le 5\text{ g}$ và bước nhảy $\le 8\text{ g}$) **liên tục trong $T_{\text{settle}} = 2.0\text{ s}$** (nằm giữa dải thiết kế $1.5\text{–}3.0\text{ s}$).
* Nếu trong $2.0\text{ s}$ đó xuất hiện bất kỳ rung chấn nào vượt ngưỡng, bộ đếm thời gian bị **reset về 0** và quay lại `DISTURBED`. Chỉ khi vượt qua trọn vẹn $2.0\text{ s}$, máy mới sang `STABLE` và phát hành sự kiện `PICKUP` / `RESTOCK`.
