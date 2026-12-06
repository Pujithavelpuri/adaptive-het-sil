"""
Step 1: Synthetic Hall Effect Thruster (HET) Operating Envelope & Telemetry Generator
Generates clean ground-truth and noisy sensor channels for Software-in-the-Loop (SIL)
training of the Forward Digital Twin, Inverse Digital Twin, Kalman Filter, and RL controller.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def simulate_het_envelope(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # 1. Actuator Setpoints & Chamber Context (Lab-Scale Xenon HET Envelope)
    discharge_voltage_v = rng.uniform(150.0, 350.0, n_samples)     # V_d [V]
    anode_mass_flow_mg_s = rng.uniform(1.0, 5.5, n_samples)        # m_dot [mg/s]
    coil_current_a = rng.uniform(1.0, 4.5, n_samples)              # I_coil [A]
    chamber_pressure_torr = 10 ** rng.uniform(-5.3, -4.1, n_samples) # P [Torr]

    # Magnetic flux density inside channel (nonlinear saturation with coil current)
    magnetic_field_gauss = 65.0 * (1.0 - np.exp(-0.65 * coil_current_a)) * 4.2  # ~130-260 G

    # 2. Reduced-Order Plasma & Propulsion Physics (Goebel & Katz scaling approximations)
    m_dot_kg_s = anode_mass_flow_mg_s * 1e-6
    g0 = 9.80665

    # Magnetic confinement efficiency peaks around an optimal B-field (~185 Gauss)
    b_opt = 185.0
    confinement_factor = np.exp(-0.5 * ((magnetic_field_gauss - b_opt) / 55.0) ** 2)

    # Mass utilization & voltage utilization efficiencies
    eta_mass = np.clip(0.72 + 0.18 * (1.0 - np.exp(-0.6 * anode_mass_flow_mg_s)) * confinement_factor, 0.45, 0.94)
    eta_volt = np.clip(0.84 - 18.0 / discharge_voltage_v, 0.65, 0.90)

    # Discharge current (A): proportional to mass flow + electron leakage when B-field is off-peak
    leakage_current = 0.35 * (1.0 - confinement_factor) * (discharge_voltage_v / 250.0)
    discharge_current_a = (anode_mass_flow_mg_s * 0.74 * eta_mass) + leakage_current

    # Discharge power (W)
    discharge_power_w = discharge_voltage_v * discharge_current_a

    # Thrust (mN) and Specific Impulse (s)
    # T = eta_mass * m_dot * sqrt(2 * e * V_eff / M_xe), simplified calibrated scaling:
    thrust_mn = (
        1.18
        * anode_mass_flow_mg_s
        * np.sqrt(np.maximum(discharge_voltage_v - 28.0, 10.0))
        * eta_mass
        * np.sqrt(eta_volt)
    )
    isp_s = (thrust_mn * 1e-3) / (m_dot_kg_s * g0)

    # Anode efficiency: eta_a = T^2 / (2 * m_dot * P_d)
    anode_efficiency = np.clip(
        ((thrust_mn * 1e-3) ** 2) / (2.0 * m_dot_kg_s * np.maximum(discharge_power_w, 1.0)),
        0.10,
        0.72,
    )

    # Optical plume intensity (normalized photodiode reading 0-5 V)
    plume_photodiode_v = np.clip(
        0.45 * discharge_current_a + 0.004 * discharge_voltage_v * confinement_factor,
        0.2,
        5.0,
    )
    
    # 3. Plasma Breathing-Mode Oscillation & Instability Risk (Claim 3 Safety Gate target)
    # Higher discharge current, off-optimal magnetic confinement, and higher chamber pressure
    # push the thruster toward breathing-mode instability (~15-20% flagged in envelope).
    oscillation_index = (
        0.42 * np.clip((discharge_current_a - 2.4) / 2.2, 0.0, 1.0)
        + 0.38 * np.clip(1.0 - confinement_factor, 0.0, 1.0)
        + 0.25 * np.clip((np.log10(chamber_pressure_torr) + 5.3) / 1.2, 0.0, 1.0)
    )
    oscillation_index = np.clip(oscillation_index + rng.normal(0.0, 0.03, n_samples), 0.0, 1.0)
    is_unstable = (oscillation_index > 0.55).astype(int)

    # 4. Noisy Sensor Measurements (Input to Claim 4 Kalman Filter)
    # Breathing oscillations add ripple to discharge current and photodiode channels
    ripple_amp = 0.04 + 0.38 * (oscillation_index ** 2)
    phase = rng.uniform(0.0, 2.0 * np.pi, n_samples)

    discharge_voltage_noisy = discharge_voltage_v + rng.normal(0.0, 1.8, n_samples)
    discharge_current_noisy = (
        discharge_current_a
        + ripple_amp * np.sin(phase)
        + rng.normal(0.0, 0.06, n_samples)
    )
    magnetic_field_noisy = magnetic_field_gauss + rng.normal(0.0, 2.5, n_samples)
    plume_photodiode_noisy = (
        plume_photodiode_v
        + 0.25 * ripple_amp * np.sin(phase + 0.4)
        + rng.normal(0.0, 0.05, n_samples)
    )

    df = pd.DataFrame(
        {
            # Actuator & environment inputs
            "discharge_voltage_v": np.round(discharge_voltage_v, 3),
            "anode_mass_flow_mg_s": np.round(anode_mass_flow_mg_s, 4),
            "coil_current_a": np.round(coil_current_a, 4),
            "chamber_pressure_torr": np.round(chamber_pressure_torr, 8),
            # Clean ground-truth states
            "magnetic_field_gauss_true": np.round(magnetic_field_gauss, 3),
            "discharge_current_a_true": np.round(discharge_current_a, 4),
            "discharge_power_w_true": np.round(discharge_power_w, 2),
            "thrust_mn_true": np.round(thrust_mn, 4),
            "isp_s_true": np.round(isp_s, 2),
            "anode_efficiency_true": np.round(anode_efficiency, 4),
            "plume_photodiode_v_true": np.round(plume_photodiode_v, 4),
            "oscillation_index": np.round(oscillation_index, 4),
            "is_unstable": is_unstable,
            # Noisy sensor channels (for Kalman Filter benchmarking)
            "discharge_voltage_v_noisy": np.round(discharge_voltage_noisy, 3),
            "discharge_current_a_noisy": np.round(discharge_current_noisy, 4),
            "magnetic_field_gauss_noisy": np.round(magnetic_field_noisy, 3),
            "plume_photodiode_v_noisy": np.round(plume_photodiode_noisy, 4),
        }
    )

    return df


if __name__ == "__main__":
    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "het_operating_envelope.csv"

    dataset = simulate_het_envelope(n_samples=5000, seed=42)
    dataset.to_csv(out_path, index=False)

    print(f"Saved {len(dataset)} rows to {out_path}")
    print(f"Unstable operating points flagged: {dataset['is_unstable'].sum()} ({dataset['is_unstable'].mean():.1%})")
    print("\nSample rows:")
    print(dataset.head(5).to_string(index=False))