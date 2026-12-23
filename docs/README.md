# Documentation

Thư mục lưu trữ toàn bộ tài liệu kỹ thuật của dự án:
- `architecture.md`: Thiết kế kiến trúc tổng thể phần cứng và phần mềm.
- `hardware_schematic/`: Sơ đồ nguyên lý đấu nối ESP32, cảm biến tải trọng HX711, camera.
- `api_spec.md`: Đặc tả giao thức MQTT topic và payload định dạng JSON.
- `dataset_spec.md`: Đặc tả tập dữ liệu đa phương thức (Multimodal Dataset Schema: Camera + Load Cell).
- `literature_matrix.md`: Bảng ma trận tổng quan tài liệu nghiên cứu (Literature Review Matrix: Paper, Method, Sensors, Dataset, Metric, Gap).
- `literature/`: Thư viện trích dẫn khoa học cho Zotero (`smart_shelf_library.bib`, `smart_shelf_library.ris`).
- `yolov8n_baseline_evaluation_design.md`: Thiết kế chi tiết quy trình đánh giá hiệu năng cơ sở YOLOv8n pretrained trên 33 ảnh kệ hàng.
- `metrics_design.md`: Thiết kế chi tiết và công thức toán học cho module đánh giá hiệu năng `metrics.py` (S02-C1).
- `labeling_guideline.md`: Hướng dẫn cài đặt Label Studio, quy tắc gán nhãn và quy trình xuất nhãn YOLO (S02-C2).
- `../notebooks/S02_C3_yolov8n_sku110k_colab.ipynb`: Notebook Google Colab huấn luyện thử nghiệm `YOLOv8n` trên tập con `SKU-110K` tích hợp `fusion.metrics` (S02-C3).
- `experiment_protocol.md`: Kịch bản thử nghiệm đánh giá độ chính xác trong các điều kiện (chiếu sáng yếu, che khuất một phần, đặt nhầm sản phẩm).
- `hardware/BOM_v1_Smart_Shelf_Components.xlsx`: Bảng dự toán linh kiện phần cứng BOM v1.
- `related_work_draft.md`: Bản nháp 1 trang tổng quan tài liệu nghiên cứu (S02-W1).
- `slides_M0_meeting.md`: Slide 5 trang báo cáo định hướng nghiên cứu cho buổi họp M0 (S02-W2).
- `weight_error_sources_note.md`: Ghi chú 1 trang phân tích 6 nguồn sai số cân Load Cell + HX711 và ma trận giải pháp (S03-R3).
- `sprint03_hardware_calibration_protocol.md`: Quy trình lắp kệ, hiệu chuẩn NVS, đo Linearity & Repeatability (S03-H1/H2/H3).
- `sprint03_log.md`: Nhật ký nghiệm thu Sprint 03 và bảng số liệu đo thực nghiệm phần cứng thật đối chứng cân `DODORO C30 (0.1 g)` (`S03-H2` 2 chiều đạt $0.119\%\text{ FS}$, `S03-H3` `346.02 ± 0.22 g`, `S03-C3` giảm rung thật `40.3%`).
- `cusum_and_event_sampling_note.md`: Ghi chú lý thuyết CUSUM, Event-Based Sampling, Debounce và Hysteresis (S04-R1/R2).
- `sprint04_hardware_protocol.md`: Quy trình đấu nối kênh 2, nạp firmware v2, kiểm tra MQTT, đo độ trôi 24h và kiểm định 50 sự kiện thực tế (S04-H1/H2/H3).
- `sprint04_log.md`: Nhật ký tiến độ Sprint 04 và trạng thái sẵn sàng phần cứng.
- `label_qc_and_data_leakage_note.md`: Ghi chú kiểm soát chất lượng nhãn 3 lớp và chống rò rỉ dữ liệu khi chia theo session (S05-R1).
- `retail_datasets_comparison_note.md`: Tài liệu đọc và so sánh bộ dữ liệu RP2K, SKU-110K, RPC và SmartShelf-VW (S05-R2).
- `../thesis/manuscript/chapter3_weight_filter_and_state_machine_draft.md`: Bản nháp Methodology mô tả bộ lọc hai tầng và State Machine 4 pha (S04-W1).
- `../thesis/manuscript/chapter3_dataset_design_draft.md`: Bản nháp mục Dataset Design mô tả chi tiết các kịch bản thực nghiệm A–F (S05-W1).
