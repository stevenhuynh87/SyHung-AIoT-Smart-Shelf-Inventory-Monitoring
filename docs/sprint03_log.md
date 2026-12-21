# Sprint 03 Log — Hệ Thống Cân Loadcell 5 kg + HX711 + ESP32

> **Ngày nghiệm thu:** 2026-12-20 (bổ sung chi tiết kỹ thuật ngày 2026-12-21)  
> **Mục tiêu Sprint 03:** Đọc ổn định khối lượng từ phần cứng thật (`ESP32 + HX711 + Loadcell 5 kg`) trên một mặt kệ thử với sai số tuyến tính $\le 1.0\%\text{ FS}$ ($\le 50\,\text{g}$), lưu hệ số hiệu chuẩn vào NVS Flash, lọc nhiễu và kiểm định độ lặp lại 30 lần.

---

## 1. Tổng Hợp Hạng Mục Đã Hoàn Thành & Hiện Trạng Linh Kiện

| Mã | Hạng mục | Sản phẩm / Minh chứng | Trạng thái |
| :--- | :--- | :--- | :--- |
| `S03-C1` | Firmware đọc HX711 + lưu NVS (`cal_factor`, `tare_offset`) | [`firmware/esp32_hx711_mqtt/esp32_hx711_mqtt.ino`](../firmware/esp32_hx711_mqtt/esp32_hx711_mqtt.ino) | Hoàn thành |
| `S03-C2` | Bộ lọc số 2 tầng (Median 5 + Moving Avg 5) & Serial CSV/JSON + Proteus | [`firmware/SCHEMATIC_AIOT SMART SHELF.pdsprj`](../firmware/SCHEMATIC_AIOT%20SMART%20SHELF.pdsprj) | Hoàn thành |
| `S03-C3` | Công cụ đọc Serial, vẽ `Raw vs Filtered` & đo phần cứng tự động | [`scripts/plot_serial_weight.py`](../scripts/plot_serial_weight.py), [`scripts/run_sprint03_hardware_bench.py`](../scripts/run_sprint03_hardware_bench.py) | Hoàn thành |
| `S03-R3` | Ghi chú 6 nguồn sai số Loadcell + HX711 & quy trình hiệu chuẩn 2 kênh | [`docs/weight_error_sources_note.md`](weight_error_sources_note.md), [`docs/sprint03_hardware_calibration_protocol.md`](sprint03_hardware_calibration_protocol.md) | Hoàn thành |
| `S03-H1` | Gắn **1 load cell + 1 HX711** (`COM9`) lên khung kệ thử với tấm đế mica $25 \times 30\,\text{cm}$; thiết kế CAD 2 ô kệ | [`scripts/export_coreldraw_cad.py`](../scripts/export_coreldraw_cad.py), [`docs/hardware/smart_shelf_2slot_3d.html`](hardware/smart_shelf_2slot_3d.html) | Hoàn thành (1 load cell S03; load cell 2 lắp ở S04) |
| `S03-H2` | Hiệu chuẩn (`c 346`) & đo Linearity 6 mức tải tham chiếu | [`data/calibration/linearity_real.csv`](../data/calibration/linearity_real.csv), [`output/sprint03/linearity_curve_real.png`](../output/sprint03/linearity_curve_real.png) | Đã đo chiều tăng (`0.360% FS`); bổ sung chiều giảm |
| `S03-H3` | Đo Repeatability 30 lần đặt/nhấc lon bia Heineken ($346.0\,\text{g}$) | [`data/calibration/repeatability_real.csv`](../data/calibration/repeatability_real.csv) | **PASS** ($\sigma = 0.50\,\text{g}$) |

### Tình Trạng Module HX711 & Cấu Hình Chân Đã Chốt

- **Module HX711:** Sau khi bị hư 2 module trong đợt thử nghiệm đầu, em đã nhận **2 module HX711 thay thế** và hiện đang có **2 module HX711 hoạt động bình thường**. Trong Sprint 03 hiện lắp và đo trước **1 load cell + 1 HX711** (`slot_01`), sang **Sprint 04 (`S04-H2`)** sẽ lắp hoàn thiện load cell thứ 2 cho `slot_02`.
- **Sơ đồ chân chốt cho cấu hình 2 Loadcell + 2 HX711 (tách riêng chân `SCK`):**
  - **`HX711 #1 (slot_01)`**: `DOUT -> GPIO 16`, `SCK -> GPIO 4`, `VCC -> 3.3V`, `GND -> GND`, `RATE -> GND` (`10 SPS`)
  - **`HX711 #2 (slot_02)`**: `DOUT -> GPIO 17`, `SCK -> GPIO 5`, `VCC -> 3.3V`, `GND -> GND`, `RATE -> GND` (`10 SPS`)

---

## 2. Kết Quả Thực Nghiệm Phần Cứng Thật (`S03-H2` & `S03-H3`)

### 2.1. Thông tin vật tham chiếu & lệnh hiệu chuẩn

- **Vật chuẩn cơ sở:** **Lon bia Heineken**, khối lượng thực tế **`346.0 g`**.
- **Thiết bị cân đối chứng:** **Cân nhà bếp**.
- **Cách ghép các mức tải (0 đến 1730 g):** Mức `346 g` dùng 1 lon bia Heineken; các mức `692 g`, `1038 g`, `1384 g` và `1730 g` được tạo bằng cách **ghép lần lượt 2, 3, 4 và 5 lon bia Heineken giống nhau** ($2 \times 346 = 692$, $3 \times 346 = 1038$, $4 \times 346 = 1384$, $5 \times 346 = 1730\,\text{g}$).
- **Lệnh hiệu chuẩn đã dùng:** `c 346` (`--cal 346` trên [`scripts/run_sprint03_hardware_bench.py`](../scripts/run_sprint03_hardware_bench.py) sau khi `--reset-nvs` và `--tare` ở khay trống).

### 2.2. Kiểm định độ tuyến tính 6 mức tải (`S03-H2`)

Thực hiện qua USB Serial (`COM9`, `115200 baud`) bằng [`scripts/run_sprint03_hardware_bench.py`](../scripts/run_sprint03_hardware_bench.py) và chấm điểm bởi [`scripts/evaluate_scale_calibration.py`](../scripts/evaluate_scale_calibration.py):

| Mức (`level_id`) | Cấu hình vật tải | Khối lượng chuẩn ($\text{g}$) | Giá trị đo trung bình ($\text{g}$) | Sai số tuyệt đối ($\text{g}$) |
| :---: | :--- | :---: | :---: | :---: |
| `0` | Khay trống | `0.00` | `1.91` | `+1.91` |
| `1` | 1 lon bia Heineken | `346.00` | `347.40` | `+1.40` |
| `2` | Ghép 2 lon bia Heineken giống nhau | `692.00` | `696.07` | `+4.07` |
| `3` | Ghép 3 lon bia Heineken giống nhau | `1038.00` | `1046.63` | `+8.63` |
| `4` | Ghép 4 lon bia Heineken giống nhau | `1384.00` | `1396.43` | `+12.43` |
| `5` | Ghép 5 lon bia Heineken giống nhau | `1730.00` | `1748.00` | `+18.00` |

- **Sai số cực đại (Max Abs Error):** `18.00 g` tương ứng **`0.360% FS`** trên thang `5000 g` ($\le 1.0\%\text{ FS}$).
- **RMSE:** `9.79 g`.
- **Hệ số tương quan ($R^2$):** **`0.99973`**.
- **Biểu đồ kiểm định:** [`output/sprint03/linearity_curve_real.png`](../output/sprint03/linearity_curve_real.png).

### 2.3. Kiểm định độ lặp lại 30 lần (`S03-H3`)

- **Vật chuẩn sử dụng:** 1 lon bia Heineken $346.00\,\text{g}$ (`trials = 30`, đặt/nhấc liên tiếp có chờ ổn định `is_settled = true`).
- **Trung bình $\pm$ Độ lệch chuẩn (`Mean ± Std`):** **`348.15 ± 0.50 g`** (**`CV = 0.14%`**).
- **Độ lệch hệ thống / Sai số lớn nhất:** **`+2.15 g / 3.50 g`**.

### 2.4. Ghi chú về số liệu lọc nhiễu (`Raw vs. Filtered`)

- Kết quả lọc nhiễu trên **dữ liệu mô phỏng/demo**: độ lệch chuẩn giảm từ $3.26\,\text{g}$ xuống $1.21\,\text{g}$, tương ứng **giảm $62.9\%$ độ rung lắc** (đính chính lỗi gõ `2.7%` trước đó).
- Đồ thị nhiễu **trên phần cứng thật** (`output/sprint03/raw_vs_filtered_real.png` từ `plot_serial_weight.py --port COM9`) đang được bổ sung cùng lượt đo lại chiều tăng/giảm tải và hiệu chuẩn lại ở mức $1\text{–}1.5\,\text{kg}$.

---

## 3. Lưu Ý Kỹ Thuật & Việc Cần Bổ Sung Tiếp

1. **Chống kẹt cơ khí & cô lập lực lên đầu tự do Loadcell:** Bắt cố định chắc 2 đầu thanh Loadcell và dùng long đen/trụ nâng tấm mica phía trên hở $5\text{–}8\,\text{mm}$ so với mặt bàn/khung sắt; chỉ cần mặt khay cạ nhẹ hoặc ốc lỏng sẽ gây trôi điểm 0 và sai lệch lực lớn khi đặt/nhấc lặp lại.
2. **Trình tự chuẩn hóa NVS an toàn:** Luôn chạy `--reset-nvs` và `--tare` khi khay **trống hoàn toàn** trước khi đặt vật chuẩn chạy `--cal <grams>`, vì khi `tareOffset == 0`, firmware sẽ tự tare ngay tại thời điểm khởi động `setup()`.
3. **Bổ sung hoàn tất S03 (hạn Thứ Năm 24/12) & S04 (27/12):**
   - Hiệu chuẩn lại bằng vật nặng $1\text{–}1.5\,\text{kg}$ để khử độ dốc dư (~$+1.0\%$), bổ sung **chiều giảm tải (`down`)** và mức $> 1730\,\text{g}$ cho `linearity_real.csv`.
   - Thu `output/sprint03/raw_vs_filtered_real.png`, lưu log serial gốc + `--status` (`calibrationFactor`, `tareOffset`), kết quả `evaluate_scale_calibration.py`, và ảnh chụp thực tế mạch & kệ đã lắp.
   - Chuyển sang **Sprint 04 (`S04-H2`)**: lắp load cell & HX711 thứ 2 (`GPIO 17 / GPIO 5`) cho ô `slot_02` và bật truyền Wi-Fi/MQTT lên Dashboard.
