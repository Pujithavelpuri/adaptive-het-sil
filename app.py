from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from control.safety_gate import HETSafetyGate, SafetyLimits
from sim.kalman_filter import HETTelemetryKalmanFilter
from sim.virtual_thruster import VirtualHETPlant
from twin.forward_twin import HETForwardDigitalTwin
from twin.inverse_twin import HETInverseDigitalTwin

st.set_page_config(
    page_title="Adaptive AI HET Testbed — SIL Workbench",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.3rem; padding-bottom: 1.5rem; }
    .metric-card {
        background: #111827;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 12px 14px;
    }
    .metric-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-bottom: 4px;
    }
    .metric-value {
        font-size: 1.35rem;
        font-weight: 700;
        color: #f8fafc;
        font-variant-numeric: tabular-nums;
    }
    .metric-sub {
        font-size: 0.75rem;
        color: #22d3ee;
        margin-top: 2px;
        font-variant-numeric: tabular-nums;
    }
    .lcd-box {
        background: #071312;
        border: 1px solid #155e75;
        border-radius: 8px;
        padding: 12px 14px;
        font-family: "Consolas", "Courier New", monospace;
        font-size: 0.85rem;
        line-height: 1.45;
        color: #67e8f9;
        white-space: pre;
    }
    .badge-ok {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background: rgba(16, 185, 129, 0.16);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .badge-warn {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background: rgba(245, 158, 11, 0.16);
        color: #fbbf24;
        border: 1px solid rgba(245, 158, 11, 0.35);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_models_and_plant() -> tuple[HETForwardDigitalTwin, HETInverseDigitalTwin, HETSafetyGate, VirtualHETPlant, HETTelemetryKalmanFilter]:
    data_path = ROOT_DIR / "data" / "het_operating_envelope.csv"
    df = pd.read_csv(data_path)

    fwd = HETForwardDigitalTwin(random_state=42)
    fwd.fit(df)

    inv = HETInverseDigitalTwin(fwd)
    gate = HETSafetyGate(fwd, SafetyLimits(max_oscillation_index=0.50))
    plant = VirtualHETPlant(seed=42, lag_alpha=0.45)
    kf = HETTelemetryKalmanFilter()
    return fwd, inv, gate, plant, kf


def metric_card(label: str, value: str, sub: str = "") -> str:
    sub_html = f'<div class="metric-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'{sub_html}'
        f'</div>'
    )


def format_20x4_lcd(state: dict[str, float], kf_vals: dict[str, float], gate_approved: bool) -> str:
    gate_tag = "SAFE" if gate_approved else "HOLD"
    lines = [
        f"HET SIL [{gate_tag}] S:{int(state['step']):03d}",
        f"T:{state['thrust_mn_true']:05.1f}mN n:{state['anode_efficiency_true']:.2f}",
        f"Id:{kf_vals['discharge_current_a_kf']:04.2f}A V:{kf_vals['discharge_voltage_v_kf']:05.1f}V",
        f"OSC:{state['oscillation_index']:.2f} P:{state['chamber_pressure_torr']:.1e}",
    ]
    return "\n".join(line[:20].ljust(20) for line in lines)


_, inv_twin, safety_gate, plant, kf = load_models_and_plant()

if "history" not in st.session_state:
    init_state = plant.reset()
    init_kf = kf.step(init_state)
    st.session_state.history = [{**init_state, **init_kf, "gate_approved": True, "gate_reasons": "INIT"}]
    st.session_state.target_setpoints = {
        "discharge_voltage_v": init_state["discharge_voltage_v"],
        "anode_mass_flow_mg_s": init_state["anode_mass_flow_mg_s"],
        "coil_current_a": init_state["coil_current_a"],
    }
    st.session_state.running = False


def step_simulation(target_thrust: float, target_eff: float, max_osc: float, pressure_torr: float) -> None:
    current_sp = {
        "discharge_voltage_v": plant.state.discharge_voltage_v,
        "anode_mass_flow_mg_s": plant.state.anode_mass_flow_mg_s,
        "coil_current_a": plant.state.coil_current_a,
    }
    proposed_sp = st.session_state.target_setpoints
    verdict = safety_gate.evaluate_command(
        current_setpoints=current_sp,
        proposed_setpoints=proposed_sp,
        chamber_pressure_torr=pressure_torr,
    )
    safe_sp = verdict["safe_setpoints"]
    next_state = plant.step(safe_sp, chamber_pressure_torr=pressure_torr)
    next_kf = kf.step(next_state)

    st.session_state.history.append(
        {
            **next_state,
            **next_kf,
            "gate_approved": bool(verdict["approved"]),
            "gate_reasons": ", ".join(verdict["reasons"]) if verdict["reasons"] else "NOMINAL",
        }
    )
    st.session_state.history = st.session_state.history[-120:]


# Sidebar Controls
with st.sidebar:
    st.markdown("### Mission & Twin Targets")
    preset = st.selectbox(
        "Scenario Preset",
        ["Custom", "Nominal Cruise (45 mN)", "High-Thrust Push (72 mN)", "Pressure Stress (8.5e-5 Torr)"],
    )

    default_thrust = 45.0
    default_eff = 0.56
    default_osc = 0.50
    default_press_exp = -4.60

    if preset == "High-Thrust Push (72 mN)":
        default_thrust, default_eff, default_osc, default_press_exp = 72.0, 0.58, 0.50, -4.60
    elif preset == "Pressure Stress (8.5e-5 Torr)":
        default_thrust, default_eff, default_osc, default_press_exp = 58.0, 0.52, 0.45, -4.07

    target_thrust = st.slider("Target Thrust (mN)", 12.0, 85.0, float(default_thrust), step=1.0)
    target_eff = st.slider("Target Anode Efficiency", 0.30, 0.68, float(default_eff), step=0.01)
    max_osc = st.slider("Safety Gate Max Oscillation", 0.25, 0.75, float(default_osc), step=0.01)
    pressure_exp = st.slider("log10 Chamber Pressure (Torr)", -5.3, -4.0, float(default_press_exp), step=0.05)
    pressure_torr = float(10.0 ** pressure_exp)

    safety_gate.limits.max_oscillation_index = max_osc

    if st.button("Solve via Inverse Digital Twin", use_container_width=True, type="primary"):
        sol = inv_twin.solve_setpoints(
            target_thrust_mn=target_thrust,
            target_efficiency=target_eff,
            chamber_pressure_torr=pressure_torr,
            max_oscillation_index=max_osc,
        )
        st.session_state.target_setpoints = {
            "discharge_voltage_v": float(sol["discharge_voltage_v"]),
            "anode_mass_flow_mg_s": float(sol["anode_mass_flow_mg_s"]),
            "coil_current_a": float(sol["coil_current_a"]),
        }

    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    if c1.button("Step", use_container_width=True):
        st.session_state.running = False
        step_simulation(target_thrust, target_eff, max_osc, pressure_torr)
    if c2.button("Run" if not st.session_state.running else "Pause", use_container_width=True):
        st.session_state.running = not st.session_state.running
    if c3.button("Reset", use_container_width=True):
        st.session_state.running = False
        kf.reset()
        init_state = plant.reset(chamber_pressure_torr=pressure_torr)
        init_kf = kf.step(init_state)
        st.session_state.history = [{**init_state, **init_kf, "gate_approved": True, "gate_reasons": "RESET"}]
        st.session_state.target_setpoints = {
            "discharge_voltage_v": init_state["discharge_voltage_v"],
            "anode_mass_flow_mg_s": init_state["anode_mass_flow_mg_s"],
            "coil_current_a": init_state["coil_current_a"],
        }


# Header & Top KPI Row
hist_df = pd.DataFrame(st.session_state.history)
latest = hist_df.iloc[-1]

top_left, top_right = st.columns([4, 1.5])
with top_left:
    st.markdown("## Adaptive AI HET Testbed — Software-in-the-Loop")
    st.caption("Inverse Digital Twin • Kalman Sensor Denoising • Pre-Actuation Safety Gate • Virtual HET Plant")
with top_right:
    badge = '<span class="badge-ok">SAFETY GATE: NOMINAL</span>' if latest["gate_approved"] else '<span class="badge-warn">SAFETY GATE: INTERVENTION</span>'
    st.markdown(f"<div style='text-align:right; padding-top:12px;'>{badge}</div>", unsafe_allow_html=True)

k1, k2, k3, k4, k5 = st.columns(5)
k1.markdown(metric_card("Thrust", f"{latest['thrust_mn_true']:.2f} mN", f"Target: {target_thrust:.1f} mN"), unsafe_allow_html=True)
k2.markdown(metric_card("Anode Efficiency", f"{latest['anode_efficiency_true']:.3f}", f"Target: {target_eff:.2f}"), unsafe_allow_html=True)
k3.markdown(metric_card("Filtered Current", f"{latest['discharge_current_a_kf']:.3f} A", f"Raw: {latest['discharge_current_a_noisy']:.3f} A"), unsafe_allow_html=True)
k4.markdown(metric_card("Oscillation Index", f"{latest['oscillation_index']:.3f}", f"Limit: {max_osc:.2f}"), unsafe_allow_html=True)
k5.markdown(metric_card("Discharge Power", f"{latest['discharge_power_w_true']:.1f} W", f"Isp: {latest['isp_s_true']:.0f} s"), unsafe_allow_html=True)

st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

# Main Workbench: Left = Local 20x4 LCD & Solved Setpoints | Right = Telemetry Charts & Event Log
left_col, right_col = st.columns([1.25, 2.75], gap="medium")

with left_col:
    st.markdown("#### Local 20x4 LCD Readout")
    lcd_text = format_20x4_lcd(latest.to_dict(), latest.to_dict(), bool(latest["gate_approved"]))
    st.markdown(f'<div class="lcd-box">{lcd_text}</div>', unsafe_allow_html=True)

    st.markdown("#### Active vs. Twin Setpoints")
    sp = st.session_state.target_setpoints
    sp_df = pd.DataFrame(
        {
            "Actuator": ["Discharge V (V)", "Mass Flow (mg/s)", "Coil Current (A)"],
            "Applied": [
                round(float(latest["discharge_voltage_v"]), 2),
                round(float(latest["anode_mass_flow_mg_s"]), 3),
                round(float(latest["coil_current_a"]), 3),
            ],
            "Twin Target": [
                round(float(sp["discharge_voltage_v"]), 2),
                round(float(sp["anode_mass_flow_mg_s"]), 3),
                round(float(sp["coil_current_a"]), 3),
            ],
        }
    )
    st.dataframe(sp_df, hide_index=True, use_container_width=True)

with right_col:
    fig_curr = go.Figure()
    fig_curr.add_trace(
        go.Scatter(
            x=hist_df["step"],
            y=hist_df["discharge_current_a_noisy"],
            name="Raw Sensor Current (A)",
            mode="lines",
            line=dict(color="rgba(148, 163, 184, 0.45)", width=1.2),
        )
    )
    fig_curr.add_trace(
        go.Scatter(
            x=hist_df["step"],
            y=hist_df["discharge_current_a_kf"],
            name="Kalman Filtered Current (A)",
            mode="lines",
            line=dict(color="#22d3ee", width=2.4),
        )
    )
    fig_curr.update_layout(
        title="Discharge Current: Raw Telemetry vs. Kalman Filter",
        xaxis_title="Simulation Step",
        yaxis_title="Current (A)",
        template="plotly_dark",
        paper_bgcolor="rgba(17,24,39,0.85)",
        plot_bgcolor="rgba(15,23,42,0.6)",
        height=245,
        margin=dict(l=45, r=20, t=40, b=35),
        legend=dict(orientation="h", y=1.16),
    )
    st.plotly_chart(fig_curr, use_container_width=True)

    fig_osc = go.Figure()
    fig_osc.add_trace(
        go.Scatter(
            x=hist_df["step"],
            y=hist_df["oscillation_index"],
            name="Oscillation Index",
            mode="lines+markers",
            marker=dict(size=4),
            line=dict(color="#34d399", width=2.2),
        )
    )
    fig_osc.add_hline(
        y=max_osc,
        line_dash="dash",
        line_color="#fbbf24",
        annotation_text="Safety Limit",
        annotation_position="top left",
    )
    fig_osc.update_layout(
        title="Breathing-Mode Oscillation Index & Safety Threshold",
        xaxis_title="Simulation Step",
        yaxis_title="Index (0–1)",
        yaxis=dict(range=[0, 1.0]),
        template="plotly_dark",
        paper_bgcolor="rgba(17,24,39,0.85)",
        plot_bgcolor="rgba(15,23,42,0.6)",
        height=230,
        margin=dict(l=45, r=20, t=38, b=35),
    )
    st.plotly_chart(fig_osc, use_container_width=True)

st.markdown("#### Recent Telemetry & Safety Gate Log")
log_cols = ["step", "thrust_mn_true", "anode_efficiency_true", "oscillation_index", "gate_approved", "gate_reasons"]
st.dataframe(hist_df[log_cols].tail(6).iloc[::-1], hide_index=True, use_container_width=True)

csv_bytes = hist_df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Telemetry CSV",
    data=csv_bytes,
    file_name=f"het_sil_telemetry_step_{int(latest['step'])}.csv",
    mime="text/csv",
    use_container_width=False,
)