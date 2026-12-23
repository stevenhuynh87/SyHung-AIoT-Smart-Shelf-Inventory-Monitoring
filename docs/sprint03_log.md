# Sprint 03 Log — Hệ Thống Cân Loadcell 5 kg + HX711 + ESP32

> **Ngày nghiệm thu & đối chứng khối lượng thật:** 2026-12-23  
> **Mục tiêu Sprint 03:** Đọc ổn định khối lượng từ phần cứng thật (`ESP32 + HX711 + Loadcell 5 kg`) trên một mặt kệ thử với sai số tuyến tính $\le 1.0\%\text{ FS}$ ($\le 50\,\text{g}$), lưu hệ số hiệu chuẩn vào NVS Flash, lọc nhiễu thực tế và kiểm định độ lặp lại 30 lần.

---

## 1. Tổng Hợp Hạng Mục Đã Hoàn Thành & Hiện Trạng Linh Kiện

| Mã | Hạng mục | Sản phẩm / Minh chứng | Trạng thái |
| :--- | :--- | :--- | :--- |
| `S03-C1` | Firmware đọc HX711 + lưu NVS (`cal_factor`, `tare_offset`) | [`firmware/esp32_hx711_mqtt/esp32_hx711_mqtt.ino`](../firmware/esp32_hx711_mqtt/esp32_hx711_mqtt.ino) | Hoàn thành |
| `S03-C2` | Bộ lọc số 2 tầng (Median 5 + Moving Avg 5) & Serial CSV/JSON + Proteus | [`firmware/SCHEMATIC_AIOT SMART SHELF.pdsprj`](../firmware/SCHEMATIC_AIOT%20SMART%20SHELF.pdsprj) | Hoàn thành |
| `S03-C3` | Công cụ đọc Serial, vẽ `Raw vs Filtered` thật & đo bench 2 chiều (`up`/`down`) | [`scripts/plot_serial_weight.py`](../scripts/plot_serial_weight.py), [`scripts/run_sprint03_hardware_bench.py`](../scripts/run_sprint03_hardware_bench.py), [`output/sprint03/raw_vs_filtered_real.png`](../output/sprint03/raw_vs_filtered_real.png) | **Hoàn thành** (`40.3%` giảm rung thật) |
| `S03-R3` | Ghi chú 6 nguồn sai số Loadcell + HX711 & quy trình hiệu chuẩn 2 kênh | [`docs/weight_error_sources_note.md`](weight_error_sources_note.md), [`docs/sprint03_hardware_calibration_protocol.md`](sprint03_hardware_calibration_protocol.md) | Hoàn thành |
| `S03-H1` | Gắn **1 load cell + 1 HX711** (`COM9`) lên khung kệ thử với tấm đế mica $25 \times 30\,\text{cm}$; thiết kế CAD 2 ô kệ & ảnh chụp thực tế | [`sprint03_shelf_and_circuit_topview.jpg`](hardware/sprint03_shelf_and_circuit_topview.jpg), [`sprint03_esp32_hx711_closeup.jpg`](hardware/sprint03_esp32_hx711_closeup.jpg), [`smart_shelf_2slot_3d.html`](hardware/smart_shelf_2slot_3d.html) | Hoàn thành (1 load cell S03; load cell 2 lắp ở S04) |
| `S03-H2` | Hiệu chuẩn `c 1384` & đo Linearity **11 bước (`up` + `down`)**, tính lại sai số theo tổng khối lượng thật từng lon cân trên **DODORO C30 (`0.1 g`)** | [`data/calibration/linearity_real.csv`](../data/calibration/linearity_real.csv), [`output/sprint03/linearity_curve_real.png`](../output/sprint03/linearity_curve_real.png) | **PASS** (**$0.119\%\text{ FS}$**, $R^2 = 0.99997$) |
| `S03-H3` | Đo Repeatability 30 lần đặt/nhấc `Lon 1` ($345.2\,\text{g}$) | [`data/calibration/repeatability_real.csv`](../data/calibration/repeatability_real.csv), [`output/sprint03/serial_session_real.log`](../output/sprint03/serial_session_real.log) | **PASS** (**$\sigma = 0.22\,\text{g}$**, $CV = 0.06\%$) |

### Tình Trạng Module HX711 & Cấu Hình Chân Đã Chốt

- **Module HX711:** Sau khi bị hư 2 module trong đợt thử nghiệm đầu, em đã nhận **2 module HX711 thay thế** và hiện đang có **2 module HX711 hoạt động bình thường**. Trong Sprint 03 hiện lắp và đo trước **1 load cell + 1 HX711** (`slot_01`), sang **Sprint 04 (`S04-H2`)** sẽ lắp hoàn thiện load cell thứ 2 cho `slot_02`.
- **Sơ đồ chân chốt cho cấu hình 2 Loadcell + 2 HX711 (tách riêng chân `SCK`):**
  - **`HX711 #1 (slot_01)`**: `DOUT -> GPIO 16`, `SCK -> GPIO 4`, `VCC -> 3.3V`, `GND -> GND`, `RATE -> GND` (`10 SPS`)
  - **`HX711 #2 (slot_02)`**: `DOUT -> GPIO 17`, `SCK -> GPIO 5`, `VCC -> 3.3V`, `GND -> GND`, `RATE -> GND` (`10 SPS`)

---

## 2. Kết Quả Thực Nghiệm Phần Cứng Thật & Đối Chứng Khối Lượng Thật (`2026-12-23`)

### 2.1. Đối chứng khối lượng từng lon bằng cân nhà bếp & giới hạn phép kiểm

- **Thiết bị cân đối chứng:** **Cân tiểu ly điện tử nhà bếp `DODORO C30`**, tải tối đa **`3.0 kg`**, độ phân giải **`0.1 g`**.
- **Giới hạn phép kiểm:** Dù cân `DODORO C30` có độ phân giải mịn **`0.1 g`** (không bị giới hạn mức `1 g` như cân thô), đây vẫn là cân tiêu dùng chưa hiệu chuẩn bằng quả cân chuẩn công nghiệp F1/M1; khi cộng dồn 5 lần cân riêng lẻ, sai số đọc tích lũy tối thiểu theo độ chia là $\pm 0.25\,\text{g}$ cộng sai số nội tại của cân nhà bếp.
- **Bảng khối lượng cân riêng từng lon bia Heineken (đo trực tiếp trên `DODORO C30`):**

| Vật chuẩn | Khối lượng cân thật ($\text{g}$) | Ghi chú sử dụng trong phép đo |
| :--- | :---: | :--- |
| **Lon 1** | **`345.2 g`** | Mức 1 (tăng/giảm) & vật mẫu 30 lần Repeatability (`S03-H3`) |
| **Lon 2** | **`344.8 g`** | Ghép với Lon 1 thành Mức 2 (`690.0 g`) |
| **Lon 3** | **`345.5 g`** | Ghép thêm thành Mức 3 (`1035.5 g`) |
| **Lon 4** | **`344.6 g`** | Ghép thêm thành Mức 4 (`1380.1 g`) — tổ hợp 4 lon dùng lúc chạy `c 1384` |
| **Lon 5** | **`345.1 g`** | Ghép thêm thành Mức 5 (`1725.2 g`) |
| **Tổng 4 lon (`1..4`)** | **`1380.1 g`** | Chênh `-3.9 g` (`-0.283%`) so với giả định `1384.0 g` lúc gõ `c 1384` |
| **Tổng 5 lon (`1..5`)** | **`1725.2 g`** | Chênh `-4.8 g` so với giả định `1730.0 g` trước đó |

- **Tham số lưu trên NVS từ `[STATUS]` trước phiên đo ([`serial_session_real.log`](../output/sprint03/serial_session_real.log)):**
  - `calibrationFactor = -415.1055`, `tareOffset = 296855` (được tạo từ lệnh `c 1384` trên 4 lon có tổng thật là `1380.1 g`).

### 2.2. Tính lại độ tuyến tính 2 chiều `up` + `down` theo khối lượng thật (`S03-H2`)

Giữ nguyên 100% giá trị `measured_g` đo được từ mạch ESP32 + HX711 (`COM9`) và thay cột `reference_g` bằng **tổng khối lượng thật từng mức** cân từ `DODORO C30`:

| Bước (`level_id`) | Chiều | Tổ hợp lon | Tổng khối lượng thật ($\text{g}$) | ESP32 đo được ($\text{g}$) | Sai số thật ($\text{g}$) |
| :---: | :---: | :--- | :---: | :---: | :---: |
| `0` | `up` | Khay trống | `0.0` | `0.21` | `+0.21` |
| `1` | `up` | Lon 1 | `345.2` | `346.13` | `+0.93` |
| `2` | `up` | Lon 1–2 | `690.0` | `692.84` | `+2.84` |
| `3` | `up` | Lon 1–3 | `1035.5` | `1038.08` | `+2.58` |
| `4` | `up` | Lon 1–4 | `1380.1` | `1384.07` | `+3.97` |
| `5` | `up` | Lon 1–5 | `1725.2` | `1731.17` | `+5.97` |
| `6` | `down` | Lon 1–4 | `1380.1` | `1384.15` | `+4.05` |
| `7` | `down` | Lon 1–3 | `1035.5` | `1038.25` | `+2.75` |
| `8` | `down` | Lon 1–2 | `690.0` | `688.46` | `-1.54` |
| `9` | `down` | Lon 1 | `345.2` | `344.16` | `-1.04` |
| `10` | `down` | Khay trống | `0.0` | `-0.14` | `-0.14` |

- **Sai số cực đại đối chiếu khối lượng thật (Max Abs Error):** **`5.97 g`** tương ứng **`0.119% FS`** trên thang `5000 g` (vẫn thấp hơn ngưỡng DoD $\le 1.0\%\text{ FS}$ tới **8.4 lần** $\rightarrow$ **PASS**).
- **RMSE:** **`2.93 g`**.
- **Hệ số tương quan ($R^2$):** **`0.99997`**.
- **Phân tích nguyên nhân sai số dốc nhỏ (`+0.346%`):** Đường hồi quy tuyến tính OLS cho `slope = 1.00346`, `intercept = -0.842 g`, phần dư phi tuyến tối đa chỉ **`3.08 g`**. Độ lệch `+3.97..+4.05 g` tại Mức 4 (`1380.1 g`) khớp trực tiếp với độ chênh `+3.9 g` (`+0.283%`) khi lệnh `c 1384` quy ước 4 lon là `1384.0 g` thay vì `1380.1 g`. Ngoại suy đến toàn thang `5000 g`, sai số ước tính là **`+16.45 g` (`0.329% FS`)**, vẫn an toàn dưới ngưỡng `50 g` (`1.0% FS`).
- **Biểu đồ kiểm định:** [`output/sprint03/linearity_curve_real.png`](../output/sprint03/linearity_curve_real.png).

### 2.3. Tính lại độ lặp lại 30 lần theo khối lượng thật của Lon 1 (`S03-H3`)

- **Vật chuẩn sử dụng:** `Lon 1` = **`345.20 g`** (cân trên `DODORO C30`), `trials = 30`.
- **Trung bình $\pm$ Độ lệch chuẩn (`Mean ± Std`):** **`346.02 ± 0.22 g`** (**`CV = 0.06%`**).
- **Độ lệch hệ thống / Sai số lớn nhất theo khối lượng thật:** **`Bias = +0.82 g` / `Max Abs Error = 1.17 g`** *(độ lệch `+0.82 g` khớp với độ lệch `+0.283%` của hệ số hiệu chuẩn `c 1384` so với `1380.1 g` thật)*.
- **Dữ liệu & log gốc:** [`data/calibration/repeatability_real.csv`](../data/calibration/repeatability_real.csv) và [`output/sprint03/serial_session_real.log`](../output/sprint03/serial_session_real.log).

### 2.4. Kiểm định lọc nhiễu `Raw vs. Filtered` trên phần cứng thật (`S03-C3`)

Thu trực tiếp từ `COM9` trong 25 giây bằng [`scripts/plot_serial_weight.py`](../scripts/plot_serial_weight.py) (`167` mẫu thực tế, có thao tác rung tay ở $t \approx 10.4\,\text{s}$ và nhấc lon về $0\,\text{g}$ ở $t \approx 21\,\text{s}$):

- **Tệp dữ liệu & biểu đồ:** [`output/sprint03/weight_stream_real.csv`](../output/sprint03/weight_stream_real.csv), [`output/sprint03/raw_vs_filtered_real.png`](../output/sprint03/raw_vs_filtered_real.png) và [`output/sprint03/plot_serial_real.log`](../output/sprint03/plot_serial_real.log).
- **Số liệu lọc nhiễu thực tế (con số chính):**
  - Độ lệch chuẩn rung cao tần (`Jitter σ`): **`13.16 g`** (Raw) $\rightarrow$ **`7.85 g`** (Filtered), tương ứng **giảm `40.3%`** biên độ rung lắc; tỷ lệ thời gian trạng thái ổn định (`settled_ratio`): **`87.4%`**.
  - Ở vùng giữ tải tĩnh sau khi ổn định (`t = 14–20 s`), độ lệch chuẩn cửa sổ lọc `std_grams` đạt **`0.01–0.15 g`**, và gai nhiễu ấn tay $374.52\,\text{g}$ lúc $t \approx 10.4\,\text{s}$ được bộ lọc làm phẳng xuống sát `~355 g`.

### 2.5. Ảnh Chụp Thực Tế Phần Cứng Đã Lắp Ráp

- **Ảnh tổng quan khay mica gắn trên khung kệ + mạch ESP32/HX711:** [`docs/hardware/sprint03_shelf_and_circuit_topview.jpg`](hardware/sprint03_shelf_and_circuit_topview.jpg)
- **Ảnh cận cảnh bo mạch ESP32 Terminal Adapter, 2 module HX711 và 2 Loadcell 5 kg:** [`docs/hardware/sprint03_esp32_hx711_closeup.jpg`](hardware/sprint03_esp32_hx711_closeup.jpg)

---

## 3. Lưu Ý Kỹ Thuật & Bước Tiếp Theo Sang Sprint 04

1. **Tầm quan trọng của đối chứng từng vật chuẩn:** Việc cân riêng từng lon bằng `DODORO C30 (0.1 g)` phát hiện tổng thật 4 lon chỉ là `1380.1 g` (ít hơn `3.9 g` so với `1384 g`), giải thích triệt để độ lệch `+3.97 g` tại mức 4 và `+0.82 g` trong bài repeatability.
2. **Mục mở rộng ở Sprint 04 (`S04-H1`, `S04-H2`, hạn 27/12):**
   - Trong `S04-H1` (drift 24 giờ), thực hiện hiệu chuẩn lại theo đúng tổng khối lượng thật từ cân đối chứng (`DODORO C30`), và bổ sung thêm một mức tải nặng gần $5\,\text{kg}$ để phủ rộng hơn thang đo (`S03` hiện phủ tới `1725.2 g`, $\approx 34.5\%\text{ FS}$).
   - Lắp hoàn thiện load cell & HX711 thứ 2 (`DOUT=GPIO 17, SCK=GPIO 5`) cho ô `slot_02` (`S04-H2`) và bật Wi-Fi/MQTT truyền telemetry lên Dashboard.
