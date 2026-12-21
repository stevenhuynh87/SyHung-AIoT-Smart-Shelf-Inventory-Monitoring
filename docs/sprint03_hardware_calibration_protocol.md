# Quy Trình Lắp Ráp & Thực Nghiệm Hiệu Chuẩn Phần Cứng Sprint 03

> **Mã nhiệm vụ:** `S03-H1`, `S03-H2`, `S03-H3` & `S03-C3`  
> **Tiêu chuẩn nghiệm thu (Definition of Done — Sprint 03):**  
> 1. Sai số tuyệt đối $\le 1\%$ toàn thang đo ($\le 50\,\text{g}$ với Loadcell $5000\,\text{g}$) trên 5–6 mức quả cân tham chiếu.  
> 2. Có biểu đồ so sánh tín hiệu thô và tín hiệu sau lọc (`Raw vs. Filtered`) lưu thành file ảnh minh chứng.  
> 3. Có bảng số liệu độ lặp lại (*Repeatability*) qua 30 lần đặt/nhấc vật mẫu.

---

## Phần 1: Chuẩn Bị & Lắp Ráp Cơ Khí (`S03-H1`)

1. **Lắp đặt Loadcell lên khung kệ (cấu hình 2 ô kệ: `slot_01`, `slot_02`):**
   - Gắn từng thanh Loadcell 5 kg theo nguyên tắc đòn bẩy công-xôn (*cantilever*): một đầu bắt vít cố định vào thanh khung dưới (có đệm cao su hoặc long đen chêm tạo khe hở 5–8 mm), đầu còn lại bắt lên tấm mica $25 \times 30\,\text{cm}$ mặt kệ đặt hàng.
   - Kiểm tra **chiều mũi tên trên thân Loadcell** hướng xuống dưới theo chiều trọng lực.
   - Đảm bảo xung quanh tấm mica của cả **2 ngăn (`slot_01`, `slot_02`)** có **khe hở tự do tối thiểu 1.5–2.0 mm** (cách nhau $3\text{–}5\,\text{mm}$), không cạ vào nhau hay vào thành vách khi ấn nhẹ bằng tay.
2. **Đấu nối mạch điện 2 kênh HX711 (tách riêng chân `SCK`) & Nạp Firmware:**
   - Kết nối nguồn chung `VCC -> 3.3V`, `GND -> GND`, `RATE -> GND` (chọn tốc độ 10 SPS triệt tiêu nhiễu 50 Hz) cho cả **2 module HX711**, tách riêng hoàn toàn 2 cặp chân `DOUT` và `SCK` trên ESP32:
     - **`HX711 #1 (slot_01)`**: `DOUT -> GPIO 16`, `SCK -> GPIO 4`
     - **`HX711 #2 (slot_02)`**: `DOUT -> GPIO 17`, `SCK -> GPIO 5`
   - *(Ghi chú phạm vi: Ở Sprint 03 chỉ cần kiểm định chuẩn đơn kênh trên `HX711 #1 (slot_01)` với firmware v0; sang Sprint 04 `S04-H2` mở rộng đọc đồng thời cả `HX711 #1` và `HX711 #2`.)*
   - Mở Arduino IDE / PlatformIO, nạp file [`firmware/esp32_hx711_mqtt/esp32_hx711_mqtt.ino`](../firmware/esp32_hx711_mqtt/esp32_hx711_mqtt.ino) (cài sẵn thư viện `HX711`, `PubSubClient`; `Preferences.h` có sẵn trong ESP32 Core).
3. **Hiệu chuẩn ban đầu & Lưu vào NVS Flash (`S03-C1`):**
   - Mở Serial Monitor tốc độ **115200 baud**.
   - Để mặt kệ hoàn toàn trống $\rightarrow$ gõ **`t`** rồi Enter để trừ bì về $0.0\,\text{g}$ (tự động lưu `tareOffset` vào NVS).
   - Đặt 1 vật chuẩn đã cân chính xác trên cân tiểu ly (ví dụ: lon nước ngọt đầy đúng **$355\,\text{g}$**, hoặc chai nước $500\,\text{g}$) lên tâm đĩa cân $\rightarrow$ gõ **`c 355`** (hoặc `c 500`) rồi Enter. ESP32 tự tính `calibrationFactor` mới và lưu vĩnh viễn vào Flash NVS.
   - Rút cáp USB cắm lại để kiểm tra dòng log `[NVS] Loaded calibrationFactor=...` xác nhận không bị mất chuẩn khi mất điện.

---

## Phần 2: Quan Sát Nhiễu & Vẽ Đồ Thị Raw vs. Filtered (`S03-C3`)

Khi nối ESP32 với PC qua cổng USB (ví dụ `COM3`):

1. **(Chỉ làm 1 lần nếu chưa cài `pyserial`):**
   ```powershell
   .\.venv\Scripts\pip.exe install pyserial
   ```
2. **Thu dữ liệu thực tế 20 giây và tự động xuất đồ thị:**
   - Trong lúc script chạy, thử đặt 1 lon nước, đợi 5 giây, ấn nhẹ tay lên mép kệ tạo xung nhiễu, rồi nhấc lon ra.
   ```powershell
   .\.venv\Scripts\python.exe scripts/plot_serial_weight.py --port COM3 --duration 20 --output-csv output/sprint03/weight_stream_real.csv --output-png output/sprint03/raw_vs_filtered_real.png
   ```
3. **Chạy thử nghiệm mô phỏng (không cần cắm phần cứng):**
   ```powershell
   .\.venv\Scripts\python.exe scripts/plot_serial_weight.py --demo --output-csv output/sprint03/weight_stream_demo.csv --output-png output/sprint03/raw_vs_filtered_demo.png
   ```

---

## Phần 3: Quy Trình Đo Tuyến Tính (`S03-H2` — Linearity)

Chuẩn bị 5–6 mức tải tham chiếu (có thể ghép từ các lon nước 355 g / chai nước 500 g đã cân đối chứng trên cân tiểu ly điện tử 0.1 g):
* **Mức 0:** $0\,\text{g}$ (kệ trống)
* **Mức 1:** $\approx 200\,\text{g}$ (1 hộp sữa 180 ml)
* **Mức 2:** $\approx 355\,\text{g}$ (1 lon nước)
* **Mức 3:** $\approx 710\,\text{g}$ (2 lon nước)
* **Mức 4:** $\approx 1065\,\text{g}$ (3 lon nước)
* **Mức 5:** $\approx 1500\,\text{g}$ (1 chai nước 1.5 L)

**Cách đo:** Đặt từng mức lên tâm kệ, đợi đèn/cờ `is_settled = true` khoảng 3 giây, ghi lại giá trị `filtered_grams` vào file [`data/calibration/linearity_template.csv`](../data/calibration/linearity_template.csv). Khuyến khích đo cả chiều **tăng tải** và **giảm tải** để quan sát hiện tượng Hysteresis.

---

## Phần 4: Quy Trình Đo Độ Lặp Lại (`S03-H3` — Repeatability 30 Lần)

1. Chọn 1 vật chuẩn đại diện (khuyên dùng: **1 lon nước ngọt 330 ml, khối lượng chuẩn $355.0\,\text{g}$**).
2. Thực hiện chu trình **30 lần liên tiếp**:
   - Đặt lon lên kệ (thay đổi nhẹ vị trí quanh tâm đĩa cân) $\rightarrow$ đợi `is_settled = true` $\rightarrow$ ghi giá trị `filtered_grams` vào [`data/calibration/repeatability_template.csv`](../data/calibration/repeatability_template.csv).
   - Nhấc lon ra khỏi kệ, đợi cân về $\approx 0\,\text{g}$ ổn định $2\,\text{s}$ trước khi đặt lần tiếp theo.

---

## Phần 5: Chấm Điểm Tự Động Đạt Chuẩn DoD Sprint 03

Sau khi điền xong 2 file CSV, chạy lệnh sau để Python tự động kiểm tra tiêu chí **Linearity $\le 1\%$ FS**, tính $R^2$, độ lệch chuẩn Repeatability và xuất đồ thị cho báo cáo khóa luận:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_scale_calibration.py `
  --linearity-csv data/calibration/linearity_template.csv `
  --repeatability-csv data/calibration/repeatability_template.csv `
  --full-scale-g 5000 `
  --output-png output/sprint03/linearity_curve.png
```
