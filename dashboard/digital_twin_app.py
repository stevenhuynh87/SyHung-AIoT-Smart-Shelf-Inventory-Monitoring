"""Streamlit Digital Twin Dashboard with Per-Slot Conflict & Red Alert Visualization (Milestone M3).

Connects:
- `vision/slot_stream.py` (Live Camera/RTSP/Video/Image-Dir stream & per-slot ROI confidence)
- `fusion/slot_fusion.py` (Disagreement-Aware Slot & Shelf Fusion Engine)
- `dashboard/mqtt_ingest.py` & `firmware/esp32_hx711_mqtt/esp32_hx711_mqtt.ino` (Live MQTT & Replay)
- `dashboard/twin_state.py` (`DigitalTwinController`)

Launch with:
    .\\.venv\\Scripts\\streamlit.exe run dashboard/digital_twin_app.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.mqtt_ingest import MqttConfig, ReplayWeightSource
from dashboard.twin_state import DigitalTwinController, DigitalTwinSnapshot, SlotTwinState


SCENARIO_LABELS: dict[str, str] = {
    "normal_agreement": "1. Đồng thuận toàn kệ (Normal Agreement - 4 lon [2, 1, 1])",
    "occlusion_tier2": "2. Che khuất nhẹ Slot 2 -> Tier-2 khôi phục (5 lon [2, 2, 1])",
    "severe_occlusion_fusion": "3. Xung đột Che khuất Slot 2 -> CẢNH BÁO ĐỎ (Vision=4, Weight=5)",
    "hand_leaning": "4. Xung đột Khách tỳ tay Slot 2 -> CẢNH BÁO ĐỎ (Unstable Weight Spike)",
    "foreign_object": "5. Xung đột Dị vật Slot 3 -> CẢNH BÁO ĐỎ (Foreign Object 165g)",
    "slot_conflict": "6. Xung đột Trực tiếp tại Slot 2 -> CẢNH BÁO ĐỎ (Vision=1 vs Weight=3)",
    "low_stock": "7. Sắp hết hàng (Low Stock - Còn 1 lon tại Slot 1)",
    "stock_out": "8. Hết hàng toàn kệ (Stock-Out - 0 lon)",
}


def _init_twin_controller() -> DigitalTwinController:
    if "twin_controller" not in st.session_state:
        jsonl_log = REPO_ROOT / "output" / "dashboard_logs" / "digital_twin_decisions.jsonl"
        ctrl = DigitalTwinController(
            shelf_id="shelf_01",
            num_slots=3,
            unit_weight_g=350.0,
            labeling_dir=REPO_ROOT / "data" / "labeling",
            jsonl_path=jsonl_log,
        )
        ctrl.run_demo_sequence()
        # Run a conflict scenario as the active view so red alert capability is immediately visible
        ctrl.step_scenario("slot_conflict")
        st.session_state.twin_controller = ctrl
    return st.session_state.twin_controller


def _render_alert_banner(snap: DigitalTwinSnapshot) -> None:
    if snap.has_red_alert or snap.alert_level == "RED":
        st.error(snap.banner_message)
        st.markdown(
            f"""
            <div style="background:linear-gradient(90deg,#8b0000,#e74c3c);color:#ffffff;
                        padding:16px 20px;border-radius:10px;border:3px solid #ff4d4d;
                        font-weight:700;font-size:1.08rem;margin-bottom:14px;
                        box-shadow:0 0 14px rgba(231,76,60,0.65);">
                {snap.banner_message}
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif snap.alert_level == "WARNING":
        st.warning(snap.banner_message)
    else:
        st.success(snap.banner_message)


def _render_slot_card(slot: SlotTwinState) -> None:
    is_red = slot.is_conflict or slot.alert_level == "RED"
    bg_color = "rgba(231, 76, 60, 0.16)" if is_red else (
        "rgba(243, 156, 18, 0.14)" if slot.alert_level == "WARNING" else "rgba(46, 204, 113, 0.12)"
    )
    badge_text = "🚨 XUNG ĐỘT (CONFLICT)" if is_red else (
        "⚠️ CẢNH BÁO" if slot.alert_level == "WARNING" else "✅ ĐỒNG THUẬN"
    )
    w_str = f"{slot.weight_count}" if slot.weight_count is not None else "N/A (Shelf Agg)"
    reasons_html = (
        "<br/>".join(f"• {r}" for r in slot.conflict_reasons)
        if slot.conflict_reasons
        else "• Không có xung đột"
    )
    st.markdown(
        f"""
        <div style="border:3px solid {slot.border_color_hex};background:{bg_color};
                    border-radius:12px;padding:14px 16px;margin-bottom:10px;">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <span style="font-size:1.15rem;font-weight:800;">🗄️ {slot.slot_id.upper()} ({slot.sku})</span>
                <span style="background:{slot.border_color_hex};color:white;padding:3px 10px;
                             border-radius:6px;font-size:0.82rem;font-weight:700;">{badge_text}</span>
            </div>
            <hr style="margin:8px 0;border-color:rgba(255,255,255,0.15);"/>
            <div style="font-size:1.45rem;font-weight:800;margin:6px 0;">
                Tồn kho chốt: {slot.final_count} lon
                <span style="font-size:0.9rem;font-weight:500;">({slot.event_type} Δ={slot.delta_count:+d})</span>
            </div>
            <div style="font-size:0.92rem;line-height:1.55;">
                👁️ <b>Vision:</b> {slot.vision_count} lon (Conf: <b>{slot.vision_confidence:.2f}</b>)<br/>
                ⚖️ <b>Loadcell:</b> {w_str} (Conf: <b>{slot.weight_confidence:.2f}</b>)<br/>
                ⚡ <b>Disagreement D_t:</b> {slot.disagreement_score:.1f} ({slot.disagreement_type.value})<br/>
                🚦 <b>Trạng thái Slot:</b> {slot.shelf_status.value}
            </div>
            <div style="margin-top:8px;font-size:0.84rem;opacity:0.92;">
                <b>Chẩn đoán:</b><br/>{reasons_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _build_slot_comparison_chart(snap: DigitalTwinSnapshot) -> go.Figure:
    slot_ids = [s.slot_id.upper() for s in snap.slots]
    v_counts = [s.vision_count for s in snap.slots]
    w_counts = [s.weight_count if s.weight_count is not None else 0 for s in snap.slots]
    f_counts = [s.final_count for s in snap.slots]
    confs = [s.vision_confidence for s in snap.slots]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Vision Count", x=slot_ids, y=v_counts, marker_color="#3498db"))
    fig.add_trace(go.Bar(name="Weight Count", x=slot_ids, y=w_counts, marker_color="#f39c12"))
    fig.add_trace(
        go.Bar(
            name="Final Fused Count",
            x=slot_ids,
            y=f_counts,
            marker_color=["#e74c3c" if s.is_conflict else "#2ecc71" for s in snap.slots],
            text=[f"Conf={c:.2f}" for c in confs],
            textposition="auto",
        )
    )
    fig.update_layout(
        title="Đối Chiếu Số Lượng & Độ Tin Cậy Theo Từng Slot Kệ Hàng (Digital Twin)",
        barmode="group",
        height=320,
        margin=dict(l=20, r=20, t=45, b=20),
        template="plotly_dark",
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="AIoT Smart Shelf Digital Twin — Per-Slot Fusion & Conflict Monitor",
        page_icon="🟥",
        layout="wide",
    )
    ctrl = _init_twin_controller()

    with st.sidebar:
        st.header("🛰️ Điều Khiển Digital Twin & MQTT")
        mode_choice = st.radio(
            "Chế độ nguồn dữ liệu:",
            options=["replay", "mqtt"],
            format_func=lambda m: (
                "🧪 Replay / Giả lập Kịch bản (Offline)"
                if m == "replay"
                else "📡 Kết nối Live ESP32 MQTT (firmware/)"
            ),
        )

        if mode_choice == "replay":
            selected_key = st.selectbox(
                "Chọn kịch bản kiểm thử:",
                options=list(ReplayWeightSource.SCENARIO_KEYS),
                format_func=lambda k: SCENARIO_LABELS.get(k, k),
            )
            col_b1, col_b2 = st.columns(2)
            with col_b1:
                if st.button("▶️ Chạy Kịch Bản", use_container_width=True, type="primary"):
                    ctrl.step_scenario(selected_key)
            with col_b2:
                if st.button("🚨 Test Xung Đột Đỏ", use_container_width=True):
                    ctrl.step_scenario("slot_conflict")
        else:
            st.subheader("Cấu hình MQTT Broker (ESP32 HX711)")
            host = st.text_input("MQTT Broker Host", value=ctrl.mqtt_source.config.broker_host)
            port = st.number_input(
                "MQTT Port", min_value=1, max_value=65535, value=int(ctrl.mqtt_source.config.broker_port)
            )
            topic = st.text_input("Topic Subscribe", value=ctrl.mqtt_source.config.topic)

            c_m1, c_m2 = st.columns(2)
            with c_m1:
                if st.button("🔌 Kết nối MQTT", use_container_width=True):
                    ctrl.mqtt_source.config = MqttConfig(
                        broker_host=host,
                        broker_port=int(port),
                        shelf_id=ctrl.shelf_id,
                        topic=topic,
                    )
                    ctrl.mqtt_source.connect()
            with c_m2:
                if st.button("📥 Đọc gói MQTT", use_container_width=True, type="primary"):
                    ctrl.step_live_mqtt()

            st.caption(
                f"Trạng thái Broker: {'🟢 Đã kết nối' if ctrl.mqtt_source.is_connected else '🟠 Offline / Chờ gói tin'}"
            )
            sample_json = json.dumps(
                ctrl.replay_source.build_scenario_payload("slot_conflict"),
                ensure_ascii=False,
            )
            custom_payload = st.text_area(
                "Bơm gói tin JSON chuẩn `esp32_hx711_mqtt.ino`:",
                value=sample_json,
                height=110,
            )
            if st.button("⚡ Bơm gói MQTT & Cập nhật Digital Twin", use_container_width=True):
                env = ctrl.mqtt_source.inject_message(
                    topic=f"smart_shelf/{ctrl.shelf_id}/weight",
                    payload=custom_payload,
                )
                ctrl.step_live_mqtt(envelope=env)

        st.divider()
        if st.button("🔄 Chạy Chuỗi 8 Kịch Bản & Reset", use_container_width=True):
            ctrl.reset()
            ctrl.run_demo_sequence()

    # ---------------------- MAIN VIEW ----------------------
    st.title("🟥 AIoT Smart Shelf Digital Twin — Per-Slot Fusion & Conflict Monitor")
    st.caption(
        "Mô hình Bản sao số (Digital Twin) giám sát từng ngăn/slot kệ hàng theo thời gian thực — "
        "tích hợp Camera Stream (`vision/slot_stream.py`), Disagreement-Aware Slot Fusion (`fusion/slot_fusion.py`) "
        "và Firmware ESP32 HX711 (`firmware/esp32_hx711_mqtt/esp32_hx711_mqtt.ino`)."
    )

    snap = ctrl.latest()
    if snap is None:
        st.info("Chưa có dữ liệu Digital Twin.")
        return

    _render_alert_banner(snap)

    fs = snap.fusion_snapshot
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("📦 Tổng Tồn Kho Kệ", f"{fs.total_final_count} lon", f"Vision={fs.total_vision_count} | Weight={fs.total_weight_count}")
    k2.metric("⚖️ Trọng Lượng ESP32", f"{fs.weight_grams:.1f} g", f"Settled={fs.is_settled} (r_w={fs.residual_ratio:.2f})")
    k3.metric("🚨 Số Slot Xung Đột", f"{sum(1 for s in snap.slots if s.is_conflict)} / {len(snap.slots)} slots", snap.alert_level)
    k4.metric("🔍 Phân Loại Bất Đồng", fs.disagreement_type.value, "Tier-2 Verified" if fs.verification_triggered else "Tier-1 Fast")
    k5.metric("📡 Nguồn Dữ Liệu", snap.mode.upper(), snap.scenario_name)

    st.subheader("🗄️ Mô Hình Digital Twin Kệ Hàng Theo Từng Slot (Per-Slot Digital Twin)")
    slot_cols = st.columns(len(snap.slots))
    for col, slot_state in zip(slot_cols, snap.slots):
        with col:
            _render_slot_card(slot_state)

    col_cam, col_chart = st.columns([1.15, 1.0])
    with col_cam:
        st.subheader("📷 Luồng Camera Thực Tế & Vùng ROI Từng Slot")
        st.image(
            snap.annotated_rgb,
            caption=(
                f"Nguồn: {snap.frame_analysis.source_type} ({snap.frame_analysis.source_uri}) | "
                f"Tier-{snap.frame_analysis.tier}"
            ),
            use_container_width=True,
        )
    with col_chart:
        st.subheader("📊 Biểu Đồ Đối Chiếu Vision vs. Weight Theo Slot")
        st.plotly_chart(_build_slot_comparison_chart(snap), use_container_width=True)

    tab_slots, tab_mqtt, tab_timeline = st.tabs(
        ["📋 Bảng Chi Tiết Slot", "📡 Gói Tin ESP32 MQTT (`firmware/`)", "📈 Lịch Sử Chu Kỳ Digital Twin"]
    )
    with tab_slots:
        st.dataframe(ctrl.to_slot_dataframe(), use_container_width=True, hide_index=True)
    with tab_mqtt:
        st.json(snap.mqtt_envelope.to_dict())
    with tab_timeline:
        st.dataframe(
            ctrl.to_timeline_dataframe().sort_values("step_index", ascending=False),
            use_container_width=True,
            hide_index=True,
        )


if __name__ == "__main__":
    main()
