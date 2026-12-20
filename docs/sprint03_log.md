# Sprint 03 Log — Hệ Thống Cân Loadcell 5 kg + HX711 + ESP32

> **Ngày nghiệm thu:** 2026-12-20  
> **Mục tiêu Sprint 03:** Đọc ổn định khối lượng từ phần cứng thật (`ESP32 + HX711 + Loadcell 5 kg`) với sai số tuyến tính $\le 1.0\%\text{ FS}$ ($\le 50\,\text{g}$), lưu hệ số hiệu chuẩn vào NVS Flash, lọc nhiễu và kiểm định độ lặp lại 30 lần.

---

## 1. Tổng Hợp Hạng Mục Đã Hoàn Thành

| Mã | Hạng mục | Sản phẩm / Minh chứng | Trạng thái |
| :--- | :--- | :--- | :--- |
| `S03-C1` | Firmware đọc HX711 + lưu NVS (`cal_factor`, `tare_offset`) | [`firmware/esp32_hx711_mqtt/esp32_hx711_mqtt.ino`](../firmware/esp32_hx711_mqtt/esp32_hx711_mqtt.ino) | Hoàn thành |
| `S03-C2` | Bộ lọc số 2 tầng (Median 5 + Moving Avg 5) & Serial CSV/JSON + Proteus | [`firmware/SCHEMATIC_AIOT SMART SHELF.pdsprj`](../firmware/SCHEMATIC_AIOT%20SMART%20SHELF.pdsprj) | Hoàn thành |
| `S03-C3` | Công cụ đọc Serial, vẽ `Raw vs Filtered` & đo phần cứng tự động | [`scripts/plot_serial_weight.py`](../scripts/plot_serial_weight.py), [`scripts/run_sprint03_hardware_bench.py`](../scripts/run_sprint03_hardware_bench.py) | Hoàn thành |
| `S03-R3` | Ghi chú 6 nguồn sai số Loadcell + HX711 & quy trình hiệu chuẩn | [`docs/weight_error_sources_note.md`](weight_error_sources_note.md), [`docs/sprint03_hardware_calibration_protocol.md`](sprint03_hardware_calibration_protocol.md) | Hoàn thành |
| `S03-H1` | Đấu nối mạch thật (`COM9`), lắp khay cân & thiết kế CAD mica $25 \times 30\,\text{cm}$ | [`scripts/export_coreldraw_cad.py`](../scripts/export_coreldraw_cad.py), [`docs/hardware/smart_shelf_2slot_3d.html`](hardware/smart_shelf_2slot_3d.html) | Hoàn thành |
| `S03-H2` | Hiệu chuẩn & đo Linearity 6 mức tải tham chiếu | [`data/calibration/linearity_real.csv`](../data/calibration/linearity_real.csv), [`output/sprint03/linearity_curve_real.png`](../output/sprint03/linearity_curve_real.png) | **PASS** ($0.360\%\text{ FS}$) |
| `S03-H3` | Đo Repeatability 30 lần đặt/nhấc vật mẫu ($346.0\,\text{g}$) | [`data/calibration/repeatability_real.csv`](../data/calibration/repeatability_real.csv) | **PASS** ($\sigma = 0.50\,\text{g}$) |

---

## 2. Kết Quả Thực Nghiệm Phần Cứng Thật (`S03-H2` & `S03-H3`)

### 2.1. Kiểm định độ tuyến tính 6 mức tải (`S03-H2`)

Thực hiện bằng lệnh tự động qua USB Serial (`COM9`, `115200 baud`) bằng [`scripts/run_sprint03_hardware_bench.py`](../scripts/run_sprint03_hardware_bench.py) và chấm điểm bởi [`scripts/evaluate_scale_calibration.py`](../scripts/evaluate_scale_calibration.py):

| Mức (`level_id`) | Khối lượng chuẩn ($\text{g}$) | Giá trị đo trung bình ($\text{g}$) | Sai số tuyệt đối ($\text{g}$) |
| :---: | :---: | :---: | :---: |
| `0` | `0.00` | `1.91` | `+1.91` |
| `1` | `346.00` | `347.40` | `+1.40` |
| `2` | `692.00` | `696.07` | `+4.07` |
| `3` | `1038.00` | `1046.63` | `+8.63` |
| `4` | `1384.00` | `1396.43` | `+12.43` |
| `5` | `1730.00` | `1748.00` | `+18.00` |

- **Sai số cực đại (Max Abs Error):** `18.00 g` tương ứng **`0.360% FS`** trên thang `5000 g` ($\le 1.0\%\text{ FS}$ $\rightarrow$ **PASS**).
- **RMSE:** `9.79 g`.
- **Hệ số tương quan ($R^2$):** **`0.99973`**.
- **Biểu đồ kiểm định:** [`output/sprint03/linearity_curve_real.png`](../output/sprint03/linearity_curve_real.png).

### 2.2. Kiểm định độ lặp lại 30 lần (`S03-H3`)

- **Vật chuẩn sử dụng:** $346.00\,\text{g}$ (`trials = 30`, đặt/nhấc liên tiếp có chờ ổn định `is_settled = true`).
- **Trung bình $\pm$ Độ lệch chuẩn (`Mean ± Std`):** **`348.15 ± 0.50 g`** (**`CV = 0.14%`**).
- **Độ lệch hệ thống / Sai số lớn nhất:** **`+2.15 g / 3.50 g`**.

---

## 3. Lưu Ý Kỹ Thuật & Bài Học Thực Tế Khi Hiệu Chuẩn Phần Cứng

1. **Chống kẹt cơ khí & cô lập lực lên đầu tự do Loadcell:** Cần bắt cố định chắc 2 đầu thanh Loadcell và dùng long đen/trụ nâng tấm mica phía trên hở $5\text{–}8\,\text{mm}$ so với mặt bàn/khung sắt; chỉ cần mặt khay cạ nhẹ hoặc ốc lỏng sẽ gây trôi điểm 0 và sai lệch lực lớn khi đặt/nhấc lặp lại.
2. **Trình tự chuẩn hóa NVS an toàn:** Luôn chạy `--reset-nvs` và `--tare` khi khay **trống hoàn toàn** trước khi đặt vật chuẩn chạy `--cal <grams>`, vì khi `tareOffset == 0`, firmware sẽ tự tare ngay tại thời điểm khởi động `setup()`.
3. **Bước tiếp theo sang Sprint 04 (Phần cứng):** Nâng cấp đấu nối thực tế lên **2 kênh HX711 + Loadcell cho 2 ô kệ** (`S04-H2`) và cấu hình thông số Wi-Fi/MQTT trong firmware để đẩy dữ liệu thực lên Dashboard.
