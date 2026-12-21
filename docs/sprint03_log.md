# Sprint 03 Log — Hệ Thống Cân Loadcell 5 kg + HX711 + ESP32

> **Ngày nghiệm thu & cập nhật số liệu mới:** 2026-12-21  
> **Mục tiêu Sprint 03:** Đọc ổn định khối lượng từ phần cứng thật (`ESP32 + HX711 + Loadcell 5 kg`) trên một mặt kệ thử với sai số tuyến tính $\le 1.0\%\text{ FS}$ ($\le 50\,\text{g}$), lưu hệ số hiệu chuẩn vào NVS Flash, lọc nhiễu thực tế và kiểm định độ lặp lại 30 lần.

---

## 1. Tổng Hợp Hạng Mục Đã Hoàn Thành & Hiện Trạng Linh Kiện

| Mã | Hạng mục | Sản phẩm / Minh chứng | Trạng thái |
| :--- | :--- | :--- | :--- |
| `S03-C1` | Firmware đọc HX711 + lưu NVS (`cal_factor`, `tare_offset`) | [`firmware/esp32_hx711_mqtt/esp32_hx711_mqtt.ino`](../firmware/esp32_hx711_mqtt/esp32_hx711_mqtt.ino) | Hoàn thành |
| `S03-C2` | Bộ lọc số 2 tầng (Median 5 + Moving Avg 5) & Serial CSV/JSON + Proteus | [`firmware/SCHEMATIC_AIOT SMART SHELF.pdsprj`](../firmware/SCHEMATIC_AIOT%20SMART%20SHELF.pdsprj) | Hoàn thành |
| `S03-C3` | Công cụ đọc Serial, vẽ `Raw vs Filtered` thật & đo bench 2 chiều (`up`/`down`) | [`scripts/plot_serial_weight.py`](../scripts/plot_serial_weight.py), [`scripts/run_sprint03_hardware_bench.py`](../scripts/run_sprint03_hardware_bench.py), [`output/sprint03/raw_vs_filtered_real.png`](../output/sprint03/raw_vs_filtered_real.png) | **Hoàn thành** |
| `S03-R3` | Ghi chú 6 nguồn sai số Loadcell + HX711 & quy trình hiệu chuẩn 2 kênh | [`docs/weight_error_sources_note.md`](weight_error_sources_note.md), [`docs/sprint03_hardware_calibration_protocol.md`](sprint03_hardware_calibration_protocol.md) | Hoàn thành |
| `S03-H1` | Gắn **1 load cell + 1 HX711** (`COM9`) lên khung kệ thử với tấm đế mica $25 \times 30\,\text{cm}$; thiết kế CAD 2 ô kệ & ảnh chụp thực tế | [`sprint03_shelf_and_circuit_topview.jpg`](hardware/sprint03_shelf_and_circuit_topview.jpg), [`sprint03_esp32_hx711_closeup.jpg`](hardware/sprint03_esp32_hx711_closeup.jpg), [`smart_shelf_2slot_3d.html`](hardware/smart_shelf_2slot_3d.html) | Hoàn thành (1 load cell S03; load cell 2 lắp ở S04) |
| `S03-H2` | Hiệu chuẩn mức $1384\,\text{g}$ (`c 1384`) & đo Linearity **11 điểm (`up` + `down`)** | [`data/calibration/linearity_real.csv`](../data/calibration/linearity_real.csv), [`output/sprint03/linearity_curve_real.png`](../output/sprint03/linearity_curve_real.png) | **PASS** (**$0.071\%\text{ FS}$**, $R^2 = 0.99999$) |
| `S03-H3` | Đo Repeatability 30 lần đặt/nhấc lon bia Heineken ($346.0\,\text{g}$) | [`data/calibration/repeatability_real.csv`](../data/calibration/repeatability_real.csv), [`output/sprint03/serial_session_real.log`](../output/sprint03/serial_session_real.log) | **PASS** (**$\sigma = 0.22\,\text{g}$**, $CV = 0.06\%$) |

### Tình Trạng Module HX711 & Cấu Hình Chân Đã Chốt

- **Module HX711:** Sau khi bị hư 2 module trong đợt thử nghiệm đầu, em đã nhận **2 module HX711 thay thế** và hiện đang có **2 module HX711 hoạt động bình thường**. Trong Sprint 03 hiện lắp và đo trước **1 load cell + 1 HX711** (`slot_01`), sang **Sprint 04 (`S04-H2`)** sẽ lắp hoàn thiện load cell thứ 2 cho `slot_02`.
- **Sơ đồ chân chốt cho cấu hình 2 Loadcell + 2 HX711 (tách riêng chân `SCK`):**
  - **`HX711 #1 (slot_01)`**: `DOUT -> GPIO 16`, `SCK -> GPIO 4`, `VCC -> 3.3V`, `GND -> GND`, `RATE -> GND` (`10 SPS`)
  - **`HX711 #2 (slot_02)`**: `DOUT -> GPIO 17`, `SCK -> GPIO 5`, `VCC -> 3.3V`, `GND -> GND`, `RATE -> GND` (`10 SPS`)

---

## 2. Kết Quả Thực Nghiệm Phần Cứng Thật Mới Nhất (`2026-12-21`)

### 2.1. Thông tin vật tham chiếu & tham số hiệu chuẩn NVS

- **Vật chuẩn cơ sở:** **Lon bia Heineken**, khối lượng tham chiếu **`346.0 g`** (cân đối chứng bằng **cân nhà bếp**).
- **Cách ghép các mức tải (`0` đến `1730 g` và chiều giảm về `0 g`):** Mức `346 g` dùng 1 lon bia Heineken; các mức `692 g`, `1038 g`, `1384 g` và `1730 g` được tạo bằng cách **ghép lần lượt 2, 3, 4 và 5 lon bia Heineken giống nhau** ($2 \times 346 = 692$, $3 \times 346 = 1038$, $4 \times 346 = 1384$, $5 \times 346 = 1730\,\text{g}$).
- **Hiệu chuẩn lại với tải lớn (~1.38 kg):** Sau khi `--reset-nvs` và `--tare` lúc khay trống, em đã hiệu chuẩn bằng **4 lon bia Heineken (`c 1384`)** thay cho mức nhẹ `346 g` trước đó, giúp triệt tiêu sai số độ dốc $+1.0\%$ cũ.
- **Tham số đọc từ `[STATUS]` trên NVS trước phiên đo ([`serial_session_real.log`](../output/sprint03/serial_session_real.log)):**
  - `calibrationFactor = -415.1055`
  - `tareOffset = 296855`

### 2.2. Kiểm định độ tuyến tính 2 chiều `up` + `down` (`S03-H2`)

Thực hiện trên `COM9` (`115200 baud`) bằng [`scripts/run_sprint03_hardware_bench.py`](../scripts/run_sprint03_hardware_bench.py) và chấm điểm bởi [`scripts/evaluate_scale_calibration.py`](../scripts/evaluate_scale_calibration.py):

| Bước (`level_id`) | Chiều (`direction`) | Cấu hình vật tải | Khối lượng chuẩn ($\text{g}$) | Đo được ($\text{g}$) | Sai số ($\text{g}$) |
| :---: | :---: | :--- | :---: | :---: | :---: |
| `0` | `up` | Khay trống | `0.00` | `0.21` | `+0.21` |
| `1` | `up` | 1 lon bia Heineken | `346.00` | `346.13` | `+0.13` |
| `2` | `up` | Ghép 2 lon Heineken giống nhau | `692.00` | `692.84` | `+0.84` |
| `3` | `up` | Ghép 3 lon Heineken giống nhau | `1038.00` | `1038.08` | `+0.08` |
| `4` | `up` | Ghép 4 lon Heineken giống nhau | `1384.00` | `1384.07` | `+0.07` |
| `5` | `up` | Ghép 5 lon Heineken giống nhau | `1730.00` | `1731.17` | `+1.17` |
| `6` | `down` | Nhấc còn 4 lon Heineken | `1384.00` | `1384.15` | `+0.15` |
| `7` | `down` | Nhấc còn 3 lon Heineken | `1038.00` | `1038.25` | `+0.25` |
| `8` | `down` | Nhấc còn 2 lon Heineken | `692.00` | `688.46` | `-3.54` |
| `9` | `down` | Nhấc còn 1 lon Heineken | `346.00` | `344.16` | `-1.84` |
| `10` | `down` | Khay trống hoàn toàn | `0.00` | `-0.14` | `-0.14` |

- **Sai số cực đại (Max Abs Error):** **`3.54 g`** tương ứng **`0.071% FS`** trên thang `5000 g` (tốt hơn ngưỡng DoD $\le 1.0\%\text{ FS}$ tới ~14 lần $\rightarrow$ **PASS**).
- **RMSE:** **`1.29 g`**.
- **Hệ số tương quan ($R^2$):** **`0.99999`**.
- **Biểu đồ kiểm định:** [`output/sprint03/linearity_curve_real.png`](../output/sprint03/linearity_curve_real.png).

### 2.3. Kiểm định độ lặp lại 30 lần (`S03-H3`)

- **Vật chuẩn sử dụng:** 1 lon bia Heineken $346.00\,\text{g}$ (`trials = 30`, đặt/nhấc liên tiếp có chờ ổn định `is_settled = true`).
- **Trung bình $\pm$ Độ lệch chuẩn (`Mean ± Std`):** **`346.02 ± 0.22 g`** (**`CV = 0.06%`**, chi tiết từ log bench: `Std = 0.216 g`, `CV = 0.062%`).
- **Độ lệch hệ thống / Sai số lớn nhất:** **`+0.02 g / 0.59 g`**.
- **Dữ liệu & log gốc:** [`data/calibration/repeatability_real.csv`](../data/calibration/repeatability_real.csv) và [`output/sprint03/serial_session_real.log`](../output/sprint03/serial_session_real.log).

### 2.4. Kiểm định lọc nhiễu `Raw vs. Filtered` trên phần cứng thật (`S03-C3`)

Thu trực tiếp từ `COM9` trong 25 giây bằng [`scripts/plot_serial_weight.py`](../scripts/plot_serial_weight.py) (`167` mẫu thực tế, có thao tác rung nhẹ ở $t \approx 10.4\,\text{s}$ và nhấc lon về $0\,\text{g}$ ở $t \approx 21\,\text{s}$):

- **Tệp dữ liệu & biểu đồ:** [`output/sprint03/weight_stream_real.csv`](../output/sprint03/weight_stream_real.csv), [`output/sprint03/raw_vs_filtered_real.png`](../output/sprint03/raw_vs_filtered_real.png) và [`output/sprint03/plot_serial_real.log`](../output/sprint03/plot_serial_real.log).
- **Kết quả đo trên toàn phiên 25 s (gồm rung nhiễu + nhấc tải):**
  - Độ lệch chuẩn rung cao tần (`Jitter σ`): **`13.16 g`** (Raw) $\rightarrow$ **`7.85 g`** (Filtered), tương ứng **giảm `40.3%`** biên độ rung lắc; tỷ lệ thời gian trạng thái ổn định (`settled_ratio`): **`87.4%`**.
  - Ở vùng giữ tải tĩnh sau khi ổn định (`t = 14–20 s`), độ lệch chuẩn cửa sổ lọc `std_grams` đạt **`0.01–0.15 g`**, và gai nhiễu ấn tay $374.52\,\text{g}$ lúc $t \approx 10.4\,\text{s}$ được bộ lọc Median 5 + Moving Avg 5 làm phẳng xuống sát `~355 g`.

### 2.5. Ảnh Chụp Thực Tế Phần Cứng Đã Lắp Ráp

- **Ảnh tổng quan khay mica gắn trên khung kệ + mạch ESP32/HX711:** [`docs/hardware/sprint03_shelf_and_circuit_topview.jpg`](hardware/sprint03_shelf_and_circuit_topview.jpg)
- **Ảnh cận cảnh bo mạch ESP32 Terminal Adapter, 2 module HX711 và 2 Loadcell 5 kg:** [`docs/hardware/sprint03_esp32_hx711_closeup.jpg`](hardware/sprint03_esp32_hx711_closeup.jpg)

---

## 3. Lưu Ý Kỹ Thuật & Bước Tiếp Theo Sang Sprint 04

1. **Hiệu quả của hiệu chuẩn tải nặng (`1384 g`) vs. tải nhẹ (`346 g`):** Khi hiệu chuẩn ở `1384 g` (`calibrationFactor = -415.1055`), sai số tuyến tính lớn nhất giảm mạnh từ `18.00 g (0.360% FS)` xuống chỉ còn **`3.54 g (0.071% FS)`**, đồng thời `Bias` lặp lại giảm từ `+2.15 g` xuống còn **`+0.02 g`**.
2. **Chống kẹt cơ khí & cô lập lực lên đầu tự do Loadcell:** Bắt cố định chắc 2 đầu thanh Loadcell và dùng long đen/trụ nâng tấm mica phía trên hở $5\text{–}8\,\text{mm}$ so với mặt bàn/khung sắt; luôn chạy `--reset-nvs` + `--tare` lúc khay trống trước `--cal`.
3. **Bước tiếp theo sang Sprint 04 (`S04-H1`, `S04-H2`, hạn 27/12):** Chạy thử nghiệm độ trôi 24 giờ có ghi nhiệt độ (`S04-H1`), lắp load cell & HX711 thứ 2 (`DOUT=GPIO 17, SCK=GPIO 5`) cho ô `slot_02` (`S04-H2`) và bật Wi-Fi/MQTT truyền telemetry lên Dashboard.
