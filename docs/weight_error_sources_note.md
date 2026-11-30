# Các Nguồn Sai Số Trong Đo Trọng Lượng Trên Kệ Hàng Thông Minh (Weight Error Sources Note)

> **Mã tài liệu:** `S03-R3` (Sprint 03 — Reading & Technical Synthesis)  
> **Đề tài:** Disagreement-Aware Vision and Weight Sensor Fusion for AIoT Smart Shelf Inventory Monitoring  
> **Đối chiếu thiết kế:** [`firmware/esp32_hx711_mqtt/esp32_hx711_mqtt.ino`](file:///c:/Users/ADMIN/Documents/Disagreement-Aware%20Vision%20and%20Weight%20Sensor%20Fusion%20for%20AIoT%20Smart%20Shelf%20Inventory%20Monitoring/firmware/esp32_hx711_mqtt/esp32_hx711_mqtt.ino) | [`fusion/weight_estimator.py`](file:///c:/Users/ADMIN/Documents/Disagreement-Aware%20Vision%20and%20Weight%20Sensor%20Fusion%20for%20AIoT%20Smart%20Shelf%20Inventory%20Monitoring/fusion/weight_estimator.py)

---

## 1. Mục Đích

Tài liệu này tổng hợp 6 nguồn sai số vật lý và điện tử phổ biến khi sử dụng cảm biến tải trọng thanh (*bar strain-gauge load cell* 5 kg) kết hợp mạch chuyển đổi ADC 24-bit **HX711** trên kệ hàng thông minh AIoT, đồng thời thiết lập bảng ánh xạ giải pháp khắc phục tương ứng ở cả tầng phần cứng (Hardware) và tầng thuật toán (Firmware/Fusion).

---

## 2. Phân Tích 6 Nguồn Sai Số Cốt Lõi

### 2.1. Dão Cơ Học Theo Thời Gian (*Creep*)
* **Bản chất vật lý:** Thanh hợp kim nhôm của load cell bị biến dạng đàn hồi chậm thêm theo thời gian khi chịu tải trọng tĩnh liên tục (ví dụ: đặt 4 lon nước 1,42 kg suốt 24 giờ). Điện trở strain gauge tăng nhẹ khiến số đo trôi dần ngay cả khi không ai chạm vào kệ.
* **Ảnh hưởng:** Tích lũy sai số dương nhỏ (~0.05%–0.1% FS sau vài giờ); nếu cộng dồn nhiều ngày mà không cập nhật điểm zero tương đối (relative baseline), có thể gây lệch khi sản phẩm có khối lượng đơn vị nhỏ (gói snack 50 g).

### 2.2. Độ Trễ Đàn Hồi (*Hysteresis*)
* **Bản chất vật lý:** Đường cong điện áp ngõ ra khi **tăng tải** (đặt hàng lên kệ) và khi **giảm tải** (khách lấy hàng khỏi kệ) không trùng khít hoàn toàn do ma sát nội phân tử của kim loại và lớp keo dán strain gauge.
* **Ảnh hưởng:** Cùng một khối lượng thực tế 700 g, phép đo khi vừa chất thêm hàng và khi vừa rút bớt hàng có thể lệch nhau $\pm 1\text{–}3\text{ g}$. Cần kiểm chứng trong bài đo Linearity 5–6 mức tăng và giảm tải (`S03-H2`).

### 2.3. Trôi Nhiệt & Trôi Điểm Không (*Thermal Drift & Tare Drift*)
* **Bản chất vật lý:** Nhiệt độ môi trường cửa hàng thay đổi (điều hòa bật/tắt, nhiệt tỏa ra từ đèn LED chiếu sáng kệ) làm thay đổi điện trở danh định của 4 nhánh cầu Wheatstone và điện áp tham chiếu của HX711.
* **Ảnh hưởng:** Khi mất điện hoặc khởi động lại vào thời điểm nhiệt độ khác nhau, giá trị không tải (*Zero offset*) bị lệch. Ngoài ra, nếu không lưu `calibrationFactor` và `tareOffset` vào bộ nhớ bền vững (**NVS Flash** trên ESP32), hệ thống sẽ mất chuẩn mỗi lần reset.

### 2.4. Tốc Độ Lấy Mẫu ADC & Nhiễu Điện Từ (*10 SPS vs. 80 SPS Trade-off*)
* **Cơ chế của HX711:** Chân số 15 (`RATE`) quy định tốc độ chuyển đổi của bộ ADC 24-bit Delta-Sigma:
  - `RATE = GND` $\rightarrow$ **10 SPS** (10 mẫu/giây): Bộ lọc số tích hợp bên trong HX711 có điểm triệt tiêu (*notch filter*) đồng thời ở tần số lưới điện **50 Hz và 60 Hz**, cho độ phân giải hiệu dụng cao và nhiễu đỉnh-đỉnh rất thấp.
  - `RATE = VCC` $\rightarrow$ **80 SPS** (80 mẫu/giây): Phản hồi nhanh hơn 8 lần nhưng độ rộng băng thông lớn hơn, nhiễu RMS tăng mạnh và dễ lọt nhiễu nguồn AC.
* **Quyết định thiết kế:** Kệ hàng bán lẻ ưu tiên độ ổn định số đếm thay vì tốc độ biến thiên mili-giây $\rightarrow$ **Cố định chân `RATE` nối `GND` (10 SPS)**, chu kỳ đọc ESP32 là $150\text{ ms}$.

### 2.5. Kẹt Cơ Khí & Truyền Lực Chéo (*Mechanical Binding & Cross-Talk*)
* **Bản chất cơ khí:** Trong kệ 3 ngăn, nếu mặt bàn cân của ngăn `slot_01` chạm nhẹ vào vách ngăn hoặc cạ vào bàn cân `slot_02`, một phần trọng lực bị tiêu tán qua ma sát vách, gây **đếm thiếu trọng lượng** (*under-weighing*) hoặc **nhiễu sang ô bên cạnh**.
* **Yêu cầu lắp đặt:** Mặt bàn cân phải được gắn công-xôn (*cantilever*) trên 2 đệm chêm cứng (*spacers*), đảm bảo khe hở xung quanh tối thiểu **1.5–2.0 mm** và kiểm tra tự do chuyển động trước khi hiệu chuẩn (`S03-H1`).

### 2.6. Ngoại Lực Tạm Thời & Rung Chấn (*Hand-Leaning Spikes & Vibration*)
* **Bản chất vận hành:** Khách hàng tỳ tay lên mép kệ khi với lấy hàng tầng trên, hoặc bước chân/xe đẩy đi qua gây rung động đột biến hàng trăm đến hàng nghìn gram trong $0.3\text{–}1.5\text{ s}$.
* **Ảnh hưởng:** Bộ cân thuần túy (*Weight-only*) sẽ hiểu nhầm là vừa có thêm hàng hóa hoặc biến động tồn kho ảo.

---

## 3. Ma Trận Giải Pháp Khắc Phục Trong Dự Án

| Nguồn sai số | Giải pháp Phần cứng (Hardware / Cơ khí) | Giải pháp Phần mềm (Firmware & Fusion Engine) |
| :--- | :--- | :--- |
| **Creep & Hysteresis** | Chọn load cell nhôm chuẩn 5 kg (dải làm việc tối ưu 10%–70% FS); dùng đệm cao su giảm chấn dưới chân kệ. | Giới hạn dung sai làm tròn số nguyên trong `fusion/weight_estimator.py`; đo kiểm tra Linearity $\le 1\%$ FS (`S03-H2`). |
| **Thermal / Zero Drift** | Dùng tụ lọc nguồn $100\,\mu\text{F} + 0.1\,\mu\text{F}$ sát chân `VCC`/`AVDD` của HX711; cấp 3.3V ổn định. | Lưu `calibrationFactor` và `tareOffset` vào **NVS Flash** (`Preferences.h`) trên ESP32; lệnh Serial `t` hiệu chuẩn lại điểm 0. |
| **Nhiễu ADC & Nguồn AC** | Nối chân `RATE` (Pin 15) của HX711 xuống `GND` để chạy cố định ở **10 SPS**; dùng dây bọc chống nhiễu. | Tầng lọc kép trong firmware: **Median Filter (cửa sổ 5)** triệt xung gai EMI + **Moving Average (cửa sổ 5)** làm mượt nhiễu Gaussian. |
| **Kẹt cơ khí / Cross-talk** | Giữ khe hở độc lập $1.5\text{–}2\text{ mm}$ quanh mỗi tấm mica đặt hàng của 3 slot. | Kiểm tra độ lặp lại 30 lần (`S03-H3`) ở nhiều vị trí đặt lệch tâm trên mặt đĩa cân. |
| **Tỳ tay / Va chạm mạnh** | Gắn gờ chắn nhỏ phía trước kệ hạn chế tỳ tay trực tiếp lên đĩa cân. | Firmware tính độ lệch chuẩn trượt `std_grams` và cờ `is_settled`; khi bất đồng kéo dài, **Disagreement-Aware Engine** tự động ủy quyền tin cậy cho Camera (`Vision-Dominant`). |

---

## 4. Nhật Ký Quyết Định Kỹ Thuật (Brainstorming Decision Log — Sprint 03)

| Quyết định | Phương án đã chọn | Phương án thay thế | Lý do lựa chọn |
| :--- | :--- | :--- | :--- |
| **Lưu trữ hệ số hiệu chuẩn** | Tích hợp `Preferences.h` (NVS) trực tiếp vào `esp32_hx711_mqtt.ino` + thêm chế độ `csv`/`json` Serial. | Tạo sketch `v0_calib.ino` tách rời không có MQTT. | Dùng 1 firmware thống nhất từ Sprint 03 đến hết Sprint 12, tránh lệch cấu trúc payload JSON khi test với Dashboard. |
| **Tốc độ lấy mẫu HX711** | `10 SPS` (`RATE = GND`), chu kỳ ESP32 `150 ms`. | `80 SPS` (`RATE = VCC`). | Triệt tiêu nhiễu lưới điện 50/60 Hz tốt hơn hẳn và giảm phương sai nền (`std_grams`) giúp state machine nhanh đạt `is_settled`. |
| **Script vẽ đồ thị PC (`S03-C3`)** | Hỗ trợ 3 chế độ (`--port`, `--input`, `--demo`) với *lazy import* `pyserial`. | Chỉ hỗ trợ đọc trực tiếp cổng COM (`import serial` cứng). | Đảm bảo chạy được kiểm thử `pytest` và kiểm chứng bộ lọc ngay cả khi chưa cài `pyserial` hoặc chưa cắm mạch ESP32. |
