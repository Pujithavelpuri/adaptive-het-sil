"""
Step 3B: Stateful Virtual Hall Effect Thruster (HET) Plant for Software-in-the-Loop
Advances thruster physical state step-by-step from applied actuator commands,
including first-order actuator/plasma lag, breathing-mode oscillations, and noisy sensors.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class ThrusterState:
    step: int = 0
    discharge_voltage_v: float = 240.0
    anode_mass_flow_mg_s: float = 2.8
    coil_current_a: float = 2.0
    chamber_pressure_torr: float = 2.5e-5
    magnetic_field_gauss_true: float = 185.0
    discharge_current_a_true: float = 2.0
    discharge_power_w_true: float = 480.0
    thrust_mn_true: float = 40.0
    isp_s_true: float = 1400.0
    anode_efficiency_true: float = 0.54
    plume_photodiode_v_true: float = 1.5
    oscillation_index: float = 0.15
    is_unstable: int = 0
    discharge_voltage_v_noisy: float = 240.0
    discharge_current_a_noisy: float = 2.0
    magnetic_field_gauss_noisy: float = 185.0
    plume_photodiode_v_noisy: float = 1.5


class VirtualHETPlant:
    def __init__(self, seed: int = 42, lag_alpha: float = 0.45) -> None:
        self.rng = np.random.default_rng(seed)
        self.lag_alpha = float(np.clip(lag_alpha, 0.05, 1.0))
        self.state = ThrusterState()
        self._compute_telemetry(pressure=self.state.chamber_pressure_torr)

    def reset(
        self,
        discharge_voltage_v: float = 240.0,
        anode_mass_flow_mg_s: float = 2.8,
        coil_current_a: float = 2.0,
        chamber_pressure_torr: float = 2.5e-5,
    ) -> dict[str, float]:
        self.state = ThrusterState(
            step=0,
            discharge_voltage_v=float(discharge_voltage_v),
            anode_mass_flow_mg_s=float(anode_mass_flow_mg_s),
            coil_current_a=float(coil_current_a),
            chamber_pressure_torr=float(chamber_pressure_torr),
        )
        return self._compute_telemetry(pressure=float(chamber_pressure_torr))

    def _compute_telemetry(self, pressure: float) -> dict[str, float]:
        vd = self.state.discharge_voltage_v
        mdot = self.state.anode_mass_flow_mg_s
        icoil = self.state.coil_current_a
        p_torr = float(np.clip(pressure, 1e-6, 1e-3))

        b_gauss = 65.0 * (1.0 - np.exp(-0.65 * icoil)) * 4.2
        b_opt = 185.0
        confinement = np.exp(-0.5 * ((b_gauss - b_opt) / 55.0) ** 2)

        eta_mass = float(np.clip(0.72 + 0.18 * (1.0 - np.exp(-0.6 * mdot)) * confinement, 0.45, 0.94))
        eta_volt = float(np.clip(0.84 - 18.0 / max(vd, 50.0), 0.65, 0.90))

        leakage = 0.35 * (1.0 - confinement) * (vd / 250.0)
        id_true = float(mdot * 0.74 * eta_mass + leakage)
        power_true = float(vd * id_true)

        thrust_mn = float(
            1.18 * mdot * np.sqrt(max(vd - 28.0, 10.0)) * eta_mass * np.sqrt(eta_volt)
        )
        isp_s = float((thrust_mn * 1e-3) / (max(mdot * 1e-6, 1e-9) * 9.80665))
        eta_anode = float(
            np.clip(((thrust_mn * 1e-3) ** 2) / (2.0 * max(mdot * 1e-6, 1e-9) * max(power_true, 1.0)), 0.10, 0.72)
        )
        plume_true = float(np.clip(0.45 * id_true + 0.004 * vd * confinement, 0.2, 5.0))

        osc_idx = float(
            np.clip(
                0.42 * np.clip((id_true - 2.4) / 2.2, 0.0, 1.0)
                + 0.38 * np.clip(1.0 - confinement, 0.0, 1.0)
                + 0.25 * np.clip((np.log10(p_torr) + 5.3) / 1.2, 0.0, 1.0)
                + float(self.rng.normal(0.0, 0.015)),
                0.0,
                1.0,
            )
        )
        unstable = int(osc_idx > 0.55)

        ripple_amp = 0.04 + 0.38 * (osc_idx ** 2)
        phase = float(self.rng.uniform(0.0, 2.0 * np.pi))

        vd_noisy = float(vd + self.rng.normal(0.0, 1.8))
        id_noisy = float(id_true + ripple_amp * np.sin(phase) + self.rng.normal(0.0, 0.06))
        b_noisy = float(b_gauss + self.rng.normal(0.0, 2.5))
        plume_noisy = float(plume_true + 0.25 * ripple_amp * np.sin(phase + 0.4) + self.rng.normal(0.0, 0.05))

        self.state.chamber_pressure_torr = p_torr
        self.state.magnetic_field_gauss_true = b_gauss
        self.state.discharge_current_a_true = id_true
        self.state.discharge_power_w_true = power_true
        self.state.thrust_mn_true = thrust_mn
        self.state.isp_s_true = isp_s
        self.state.anode_efficiency_true = eta_anode
        self.state.plume_photodiode_v_true = plume_true
        self.state.oscillation_index = osc_idx
        self.state.is_unstable = unstable
        self.state.discharge_voltage_v_noisy = vd_noisy
        self.state.discharge_current_a_noisy = id_noisy
        self.state.magnetic_field_gauss_noisy = b_noisy
        self.state.plume_photodiode_v_noisy = plume_noisy

        return self.as_dict()

    def step(
        self,
        command: dict[str, float],
        chamber_pressure_torr: float | None = None,
    ) -> dict[str, float]:
        a = self.lag_alpha
        self.state.step += 1
        self.state.discharge_voltage_v = float(
            (1.0 - a) * self.state.discharge_voltage_v + a * command["discharge_voltage_v"]
        )
        self.state.anode_mass_flow_mg_s = float(
            (1.0 - a) * self.state.anode_mass_flow_mg_s + a * command["anode_mass_flow_mg_s"]
        )
        self.state.coil_current_a = float(
            (1.0 - a) * self.state.coil_current_a + a * command["coil_current_a"]
        )
        pressure = (
            chamber_pressure_torr
            if chamber_pressure_torr is not None
            else self.state.chamber_pressure_torr
        )
        return self._compute_telemetry(pressure=pressure)

    def as_dict(self) -> dict[str, float]:
        s = self.state
        return {
            "step": s.step,
            "discharge_voltage_v": s.discharge_voltage_v,
            "anode_mass_flow_mg_s": s.anode_mass_flow_mg_s,
            "coil_current_a": s.coil_current_a,
            "chamber_pressure_torr": s.chamber_pressure_torr,
            "magnetic_field_gauss_true": s.magnetic_field_gauss_true,
            "discharge_current_a_true": s.discharge_current_a_true,
            "discharge_power_w_true": s.discharge_power_w_true,
            "thrust_mn_true": s.thrust_mn_true,
            "isp_s_true": s.isp_s_true,
            "anode_efficiency_true": s.anode_efficiency_true,
            "plume_photodiode_v_true": s.plume_photodiode_v_true,
            "oscillation_index": s.oscillation_index,
            "is_unstable": s.is_unstable,
            "discharge_voltage_v_noisy": s.discharge_voltage_v_noisy,
            "discharge_current_a_noisy": s.discharge_current_a_noisy,
            "magnetic_field_gauss_noisy": s.magnetic_field_gauss_noisy,
            "plume_photodiode_v_noisy": s.plume_photodiode_v_noisy,
        }


if __name__ == "__main__":
    plant = VirtualHETPlant(seed=42)
    out = plant.step({"discharge_voltage_v": 275.0, "anode_mass_flow_mg_s": 3.45, "coil_current_a": 1.75})
    print(f"Step {out['step']} -> Thrust: {out['thrust_mn_true']:.2f} mN | Efficiency: {out['anode_efficiency_true']:.3f} | Osc: {out['oscillation_index']:.3f}")