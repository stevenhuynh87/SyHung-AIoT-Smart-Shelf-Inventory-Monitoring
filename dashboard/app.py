"""Streamlit + Plotly Real-time Dashboard for Disagreement-Aware AIoT Smart Shelf.

Launch with:
    .\\.venv\\Scripts\\streamlit.exe run dashboard/app.py
"""

from __future__ import annotations

from pathlib import Path
import sys

# Ensure repository root is importable when invoked via `streamlit run dashboard/app.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from dashboard.simulator import SCENARIO_CATALOG, SmartShelfSimulator
from dashboard.state_store import ShelfStateStore
from fusion.disagreement_fusion import FusionConfig
from fusion.pipeline_service import SmartShelfPipeline
from fusion.schemas import DisagreementType, ShelfStatus, VisionEstimate, WeightReading
from vision.detector_service import ShelfVisionDetector


STATUS_COLORS = {
    ShelfStatus.NORMAL.value: "#2ecc71",
    ShelfStatus.LOW_STOCK.value: "#f39c12",
    ShelfStatus.STOCK_OUT.value: "#e74c3c",
    ShelfStatus.ALERT.value: "#e67e22",
}

DISAGREEMENT_BADGES = {
    DisagreementType.AGREEMENT.value: ("ĐỒNG THUẬN (AGREEMENT)", "#27ae60"),
    DisagreementType.VISION_OCCLUSION_SUSPECTED.value: ("CHE KHUẤT (OCCLUSION SUSPECTED)", "#d35400"),
    DisagreementType.FOREIGN_OBJECT_OR_LEANING.value: ("DỊ VẬT / LỰC TỲ (FOREIGN / LEANING)", "#c0392b"),
    DisagreementType.VISION_OVERCOUNT_OR_LIGHT_SWAP.value: ("VISION > WEIGHT (OVERCOUNT / SWAP)", "#8e44ad"),
    DisagreementType.WEIGHT_UNSTABLE.value: ("CÂN DAO ĐỘNG (WEIGHT UNSTABLE)", "#f39c12"),
    DisagreementType.LOW_CONFIDENCE_VISION.value: ("CONFIDENCE THẤP (LOW CONF VISION)", "#2980b9"),
}


def _init_session_state() -> None:
    if "fusion_config" not in st.session_state:
        st.session_state.fusion_config = FusionConfig(
            unit_weight_g=350.0,
            disagreement_threshold=0.5,
            vision_conf_threshold=0.55,
            residual_anomaly_threshold=0.22,
            low_stock_threshold=2,
            enable_tier2_verification=True,
        )
    if "state_store" not in st.session_state:
        jsonl_file = REPO_ROOT / "output" / "dashboard_logs" / "fusion_decisions.jsonl"
        st.session_state.state_store = ShelfStateStore(max_records=200, jsonl_path=jsonl_file)
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = SmartShelfPipeline(
            fusion_config=st.session_state.fusion_config,
            shelf_id="shelf_01",
        )
    if "simulator" not in st.session_state:
        st.session_state.simulator = SmartShelfSimulator(
            pipeline=st.session_state.pipeline,
            store=st.session_state.state_store,
            labeling_dir=REPO_ROOT / "data" / "labeling",
        )
        # Seed initial timeline with the 7 core scenarios on first load
        if st.session_state.state_store.latest() is None:
            st.session_state.simulator.run_full_demo_sequence()


def _build_count_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["step_index"],
            y=df["vision_count"],
            mode="lines+markers",
            name="Vision Count (N_v)",
            line=dict(color="#3498db", width=2, dash="dot"),
            marker=dict(size=8),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["step_index"],
            y=df["weight_count"],
            mode="lines+markers",
            name="Weight Count (N_w)",
            line=dict(color="#f39c12", width=2, dash="dash"),
            marker=dict(size=8),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["step_index"],
            y=df["final_count"],
            mode="lines+markers",
            name="Final Fused Count (N_final)",
            line=dict(color="#2ecc71", width=3.5),
            marker=dict(size=10, symbol="diamond"),
        )
    )

    tier2_df = df[df["verification_triggered"] == True]  # noqa: E712
    if not tier2_df.empty:
        fig.add_trace(
            go.Scatter(
                x=tier2_df["step_index"],
                y=tier2_df["final_count"],
                mode="markers",
                name="Tier-2 Verification Triggered",
                marker=dict(
                    color="#e74c3c",
                    size=15,
                    symbol="star",
                    line=dict(width=1.5, color="#ffffff"),
                ),
            )
        )

    fig.update_layout(
        title="Biến Thiên Số Lượng Tồn Kho: Vision vs. Loadcell vs. Disagreement-Aware Fusion",
        xaxis_title="Chu kỳ sự kiện (Step t)",
        yaxis_title="Số lượng sản phẩm (Lon)",
        height=340,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_dark",
    )
    return fig


def _build_weight_disagreement_chart(df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=df["step_index"],
            y=df["weight_grams"],
            mode="lines+markers",
            name="Trọng lượng lọc W_t (g)",
            line=dict(color="#1abc9c", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(26, 188, 156, 0.12)",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(
            x=df["step_index"],
            y=df["disagreement_score"],
            name="Disagreement D_t = |N_v - N_w|",
            marker_color="#e74c3c",
            opacity=0.65,
        ),
        secondary_y=True,
    )
    fig.update_layout(
        title="Tín Hiệu Trọng Lượng Loadcell (g) & Chỉ Số Bất Đồng D_t",
        xaxis_title="Chu kỳ sự kiện (Step t)",
        height=340,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_dark",
    )
    fig.update_yaxes(title_text="Trọng lượng W_t (grams)", secondary_y=False)
    fig.update_yaxes(title_text="Điểm bất đồng D_t (sản phẩm)", secondary_y=True)
    return fig


def main() -> None:
    st.set_page_config(
        page_title="AIoT Smart Shelf - Disagreement-Aware Fusion Dashboard",
        page_icon="🛒",
        layout="wide",
    )
    _init_session_state()

    pipeline: SmartShelfPipeline = st.session_state.pipeline
    store: ShelfStateStore = st.session_state.state_store
    simulator: SmartShelfSimulator = st.session_state.simulator

    # ---------------------- SIDEBAR ----------------------
    with st.sidebar:
        st.header("⚙️ Cấu Hình Fusion Engine")
        cfg: FusionConfig = st.session_state.fusion_config

        unit_w = st.number_input(
            "Khối lượng chuẩn 1 SKU w_p (g)",
            min_value=50.0,
            max_value=2000.0,
            value=float(cfg.unit_weight_g),
            step=10.0,
        )
        tau_d = st.slider(
            "Ngưỡng bất đồng τ_D (sản phẩm)",
            min_value=0.0,
            max_value=3.0,
            value=float(cfg.disagreement_threshold),
            step=0.5,
        )
        tau_c = st.slider(
            "Ngưỡng tin cậy Vision τ_c",
            min_value=0.20,
            max_value=0.95,
            value=float(cfg.vision_conf_threshold),
            step=0.05,
        )
        tau_res = st.slider(
            "Ngưỡng sai số dư trọng lượng r_w",
            min_value=0.05,
            max_value=0.45,
            value=float(cfg.residual_anomaly_threshold),
            step=0.02,
        )
        low_stock = st.number_input(
            "Ngưỡng cảnh báo Sắp hết hàng (Low Stock)",
            min_value=1,
            max_value=10,
            value=int(cfg.low_stock_threshold),
        )
        enable_t2 = st.checkbox(
            "Kích hoạt Tier-2 High-Res Verification",
            value=bool(cfg.enable_tier2_verification),
        )

        # Apply updated config live
        cfg.unit_weight_g = float(unit_w)
        cfg.disagreement_threshold = float(tau_d)
        cfg.vision_conf_threshold = float(tau_c)
        cfg.residual_anomaly_threshold = float(tau_res)
        cfg.low_stock_threshold = int(low_stock)
        cfg.enable_tier2_verification = bool(enable_t2)
        pipeline.engine.weight_estimator.unit_weight_g = float(unit_w)
        pipeline.engine.weight_estimator.max_residual_ratio = float(tau_res)

        st.divider()
        st.subheader("🧪 Chạy Kịch Bản Mô Phỏng (Simulator)")
        selected_spec = st.selectbox(
            "Chọn kịch bản thực nghiệm:",
            options=SCENARIO_CATALOG,
            format_func=lambda s: s.title,
        )
        st.caption(selected_spec.description)

        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("▶️ Chạy Kịch Bản", use_container_width=True, type="primary"):
                simulator.run_scenario(selected_spec.key)
        with col_btn2:
            if st.button("🔄 Chạy Đủ 7 Kịch Bản", use_container_width=True):
                simulator.run_full_demo_sequence()

        if st.button("🗑️ Xóa Lịch Sử (Reset)", use_container_width=True):
            store.clear()
            pipeline.engine.reset_state()
            simulator.run_scenario("normal_agreement")

    # ---------------------- HEADER & KPI CARDS ----------------------
    st.title("🛒 AIoT Smart Shelf — Disagreement-Aware Vision & Weight Sensor Fusion")
    st.caption(
        "Hệ thống giám sát tồn kho kệ hàng thông minh kết hợp Camera (Two-Tier YOLOv8n) "
        "và Cảm biến tải trọng (ESP32 + HX711 Loadcell) có nhận thức sự bất đồng."
    )

    latest_rec = store.latest()
    if latest_rec is None:
        st.info("Chưa có dữ liệu. Hãy nhấn 'Chạy Kịch Bản' ở thanh bên trái.")
        return

    d = latest_rec.decision
    v = latest_rec.vision
    w = latest_rec.weight

    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
    kpi1.metric(
        label="📦 Tồn Kho Chốt (Final Count)",
        value=f"{d.final_count} sản phẩm",
        delta=f"{d.delta_count:+d} ({d.event_type})",
    )
    kpi2.metric(
        label="👁️ Vision vs ⚖️ Loadcell",
        value=f"V: {d.vision_count} | W: {d.weight_count}",
        delta=f"W = {d.weight_grams:.0f}g",
        delta_color="off",
    )
    kpi3.metric(
        label="⚡ Điểm Bất Đồng D_t",
        value=f"{d.disagreement_score:.1f}",
        delta="Tier-2 Verified" if d.verification_triggered else "Tier-1 Fast Accept",
        delta_color="inverse" if d.verification_triggered else "normal",
    )
    kpi4.metric(
        label="🎯 Độ Tin Cậy (C_v / C_w)",
        value=f"{d.vision_confidence:.2f} / {d.weight_confidence:.2f}",
        delta=f"Sai số dư r_w = {d.residual_ratio:.2f}",
        delta_color="off",
    )
    kpi5.metric(
        label="🚦 Trạng Thái Kệ Hàng",
        value=d.shelf_status.value,
        delta=f"Latency: {v.latency_ms:.1f} ms (Tier-{d.active_tier})",
        delta_color="off",
    )

    st.divider()

    # ---------------------- CAMERA OVERLAY & AI DIAGNOSTICS ----------------------
    col_cam, col_diag = st.columns([1.25, 1.0])

    with col_cam:
        st.subheader("📷 Hình Ảnh Camera Kệ Hàng & Bounding Box (YOLOv8n)")
        if v.image_path and Path(v.image_path).exists():
            annotated_rgb = ShelfVisionDetector.annotate_frame(
                image=v.image_path,
                estimate=v,
                final_count=d.final_count,
                disagreement_text=d.disagreement_type.value,
            )
            st.image(
                annotated_rgb,
                caption=(
                    f"Ảnh kệ: {Path(v.image_path).name} | "
                    f"Tier-{v.tier} | {len(v.boxes)} bounding boxes"
                ),
                use_container_width=True,
            )
        else:
            canvas = np.full((380, 640, 3), 28, dtype=np.uint8)
            annotated_rgb = ShelfVisionDetector.annotate_frame(
                image=canvas,
                estimate=v,
                final_count=d.final_count,
                disagreement_text=d.disagreement_type.value,
            )
            st.image(
                annotated_rgb,
                caption="Khung hình mô phỏng (Synthetic Frame)",
                use_container_width=True,
            )

    with col_diag:
        st.subheader("🧠 AI Diagnostics & Phân Tích Bất Đồng")
        badge_label, badge_color = DISAGREEMENT_BADGES.get(
            d.disagreement_type.value, (d.disagreement_type.value, "#34495e")
        )
        st.markdown(
            f"""
            <div style="padding:14px 18px;border-radius:10px;background:{badge_color};color:white;font-weight:700;font-size:1.05rem;margin-bottom:12px;">
                🔍 Phân loại trạng thái: {badge_label}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(f"**Giải thích quyết định (Fusion Explanation):**\n> {d.explanation}")

        diag_table = pd.DataFrame(
            [
                ("Mã kệ (Shelf ID)", d.shelf_id),
                ("Kịch bản / Nguồn", d.scenario_name or "live"),
                ("Số đếm Camera (N_hat_v)", f"{d.vision_count} sản phẩm (C_v = {d.vision_confidence:.2f})"),
                ("Số đếm Loadcell (N_hat_w)", f"{d.weight_count} sản phẩm (C_w = {d.weight_confidence:.2f})"),
                ("Trọng lượng lọc / Độ lệch chuẩn", f"{d.weight_grams:.1f} g (σ = {w.std_grams:.2f} g, settled={w.is_settled})"),
                ("Sai số dư bội số SKU (r_w)", f"{d.residual_ratio:.3f} (ngưỡng ≤ {st.session_state.fusion_config.residual_anomaly_threshold:.2f})"),
                ("Kích hoạt Tier-2 Verification", "CÓ (High-Res Re-Inference)" if d.verification_triggered else "KHÔNG (Tier-1 Fast Path)"),
                ("Sự kiện tồn kho (Event)", f"{d.event_type.upper()} (Δ = {d.delta_count:+d})"),
                ("Trạng thái cảm biến", f"Camera: {'🟢 Online' if v.camera_online else '🔴 Offline'} | ESP32 HX711: {'🟢 Online' if w.sensor_online else '🔴 Offline'}"),
            ],
            columns=["Thông số chẩn đoán", "Giá trị thời gian thực"],
        )
        st.dataframe(diag_table, use_container_width=True, hide_index=True)

    # ---------------------- REAL-TIME CHARTS ----------------------
    df_hist = store.to_dataframe()
    if not df_hist.empty:
        c_chart1, c_chart2 = st.columns(2)
        with c_chart1:
            st.plotly_chart(_build_count_chart(df_hist), use_container_width=True)
        with c_chart2:
            st.plotly_chart(_build_weight_disagreement_chart(df_hist), use_container_width=True)

    # ---------------------- ALERTS, EVENT LOG & MANUAL SANDBOX ----------------------
    tab_alerts, tab_history, tab_manual = st.tabs(
        ["🚨 Bảng Cảnh Báo (Alerts)", "📜 Lịch Sử Sự Kiện (Event History)", "🎛️ Thử Nghiệm Tùy Chỉnh (Custom Sandbox)"]
    )

    with tab_alerts:
        recent_alerts = store.alerts(limit=30)
        if not recent_alerts:
            st.success("Không có cảnh báo bất thường nào.")
        else:
            alert_rows = [a.to_dict() for a in recent_alerts]
            st.dataframe(pd.DataFrame(alert_rows), use_container_width=True, hide_index=True)

    with tab_history:
        st.dataframe(
            df_hist.sort_values("step_index", ascending=False),
            use_container_width=True,
            hide_index=True,
        )

    with tab_manual:
        st.markdown("Nhập thông số giả lập tùy ý để kiểm nghiệm trực tiếp phản ứng của `DisagreementFusionEngine`:")
        m_col1, m_col2, m_col3 = st.columns(3)
        with m_col1:
            man_nv1 = st.number_input("Vision Tier-1 Count", min_value=0, max_value=20, value=3)
            man_nv2 = st.number_input("Vision Tier-2 Count (khi Re-Infer)", min_value=0, max_value=20, value=4)
            man_cv = st.slider("Vision Confidence C_v", 0.10, 0.99, 0.82, 0.02)
        with m_col2:
            man_w = st.number_input("Trọng lượng Loadcell W (grams)", min_value=0.0, max_value=10000.0, value=1400.0, step=25.0)
            man_std = st.number_input("Độ lệch chuẩn σ_W (grams)", min_value=0.0, max_value=50.0, value=1.2, step=0.5)
            man_settled = st.checkbox("Trạng thái cân đã ổn định (is_settled)", value=True)
        with m_col3:
            man_foreign = st.number_input("Số lượng vật thể lạ (foreign_object)", min_value=0, max_value=5, value=0)
            if st.button("⚡ Chạy Fusion Thử Nghiệm Tùy Chỉnh", type="primary"):
                w_manual = WeightReading(
                    shelf_id="shelf_01",
                    raw_grams=float(man_w),
                    filtered_grams=float(man_w),
                    std_grams=float(man_std),
                    is_settled=bool(man_settled),
                    sensor_online=True,
                )
                v1_manual = VisionEstimate(
                    shelf_id="shelf_01",
                    count=int(man_nv1),
                    mean_conf=float(man_cv),
                    foreign_object_count=int(man_foreign),
                    tier=1,
                    latency_ms=17.5,
                )
                v2_manual = VisionEstimate(
                    shelf_id="shelf_01",
                    count=int(man_nv2),
                    mean_conf=min(0.99, float(man_cv) + 0.06),
                    foreign_object_count=int(man_foreign),
                    tier=2,
                    latency_ms=42.0,
                )
                dec_man, act_vis = pipeline.step(
                    weight=w_manual,
                    tier1_vision_fn=lambda: v1_manual,
                    tier2_vision_fn=lambda: v2_manual,
                    force_vision=True,
                    scenario_name="custom_sandbox",
                )
                store.append(decision=dec_man, vision=act_vis, weight=w_manual)
                st.rerun()


if __name__ == "__main__":
    main()
