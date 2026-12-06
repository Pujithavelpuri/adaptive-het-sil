"""
Step 3A: Pre-Actuation Safety Gate for HET Closed-Loop Control (Claim 3)
Validates candidate setpoints via the Forward Digital Twin and step/slew limits
before commands are applied to the virtual thruster.
"""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

from twin.forward_twin import HETForwardDigitalTwin


@dataclass
class SafetyLimits:
    vd_bounds: tuple[float, float] = (150.0, 350.0)
    mdot_bounds: tuple[float, float] = (1.0, 5.5)
    icoil_bounds: tuple[float, float] = (1.0, 4.5)
    max_delta_vd: float = 25.0
    max_delta_mdot: float = 0.45
    max_delta_icoil: float = 0.35
    max_oscillation_index: float = 0.50
    max_discharge_power_w: float = 1200.0


class HETSafetyGate:
    def __init__(
        self,
        forward_twin: HETForwardDigitalTwin,
        limits: SafetyLimits | None = None,
    ) -> None:
        if not forward_twin.is_fitted:
            raise RuntimeError("Forward digital twin must be fitted before initializing HETSafetyGate.")
        self.forward_twin = forward_twin
        self.limits = limits or SafetyLimits()

    @staticmethod
    def _clamp(val: float, low: float, high: float) -> float:
        return float(np.clip(val, low, high))

    def evaluate_command(
        self,
        current_setpoints: dict[str, float],
        proposed_setpoints: dict[str, float],
        chamber_pressure_torr: float,
    ) -> dict[str, object]:
        lim = self.limits
        reasons: list[str] = []

        # 1. Hard actuator bounds
        vd_b = self._clamp(proposed_setpoints["discharge_voltage_v"], *lim.vd_bounds)
        mdot_b = self._clamp(proposed_setpoints["anode_mass_flow_mg_s"], *lim.mdot_bounds)
        icoil_b = self._clamp(proposed_setpoints["coil_current_a"], *lim.icoil_bounds)
        if (vd_b, mdot_b, icoil_b) != (
            proposed_setpoints["discharge_voltage_v"],
            proposed_setpoints["anode_mass_flow_mg_s"],
            proposed_setpoints["coil_current_a"],
        ):
            reasons.append("Clamped to hard actuator bounds")

        # 2. Step/slew-rate limiting relative to current operating setpoints
        vd_s = self._clamp(
            vd_b,
            current_setpoints["discharge_voltage_v"] - lim.max_delta_vd,
            current_setpoints["discharge_voltage_v"] + lim.max_delta_vd,
        )
        mdot_s = self._clamp(
            mdot_b,
            current_setpoints["anode_mass_flow_mg_s"] - lim.max_delta_mdot,
            current_setpoints["anode_mass_flow_mg_s"] + lim.max_delta_mdot,
        )
        icoil_s = self._clamp(
            icoil_b,
            current_setpoints["coil_current_a"] - lim.max_delta_icoil,
            current_setpoints["coil_current_a"] + lim.max_delta_icoil,
        )
        if (vd_s, mdot_s, icoil_s) != (vd_b, mdot_b, icoil_b):
            reasons.append("Rate-limited step change")

        # 3. Digital Twin pre-flight check for plasma oscillations and power envelope
        pred = self.forward_twin.predict_state(
            discharge_voltage_v=vd_s,
            anode_mass_flow_mg_s=mdot_s,
            coil_current_a=icoil_s,
            chamber_pressure_torr=chamber_pressure_torr,
        )
        approx_power_w = vd_s * (pred["thrust_mn"] / max(pred["isp_s"] * 0.00980665, 1e-3)) * 0.001

        approved = True
        safe_vd, safe_mdot, safe_icoil = vd_s, mdot_s, icoil_s

        if pred["oscillation_index"] > lim.max_oscillation_index:
            approved = False
            reasons.append(
                f"Predicted oscillation_index {pred['oscillation_index']:.3f} > {lim.max_oscillation_index:.2f}"
            )
            # Fallback toward safer nominal coil confinement & lower mass flow
            safe_mdot = self._clamp(current_setpoints["anode_mass_flow_mg_s"] - 0.15, *lim.mdot_bounds)
            safe_icoil = self._clamp(2.15, *lim.icoil_bounds)
            safe_vd = self._clamp(current_setpoints["discharge_voltage_v"] - 10.0, *lim.vd_bounds)
            pred = self.forward_twin.predict_state(
                discharge_voltage_v=safe_vd,
                anode_mass_flow_mg_s=safe_mdot,
                coil_current_a=safe_icoil,
                chamber_pressure_torr=chamber_pressure_torr,
            )

        if approx_power_w > lim.max_discharge_power_w:
            reasons.append(f"High power envelope (~{approx_power_w:.0f} W)")

        return {
            "approved": approved,
            "reasons": reasons,
            "safe_setpoints": {
                "discharge_voltage_v": round(safe_vd, 2),
                "anode_mass_flow_mg_s": round(safe_mdot, 4),
                "coil_current_a": round(safe_icoil, 4),
            },
            "forecast": pred,
        }


if __name__ == "__main__":
    df = pd.read_csv(Path("data/het_operating_envelope.csv"))
    fwd = HETForwardDigitalTwin(random_state=42)
    fwd.fit(df)

    gate = HETSafetyGate(fwd)
    current = {"discharge_voltage_v": 250.0, "anode_mass_flow_mg_s": 3.0, "coil_current_a": 2.1}
    aggressive = {"discharge_voltage_v": 348.0, "anode_mass_flow_mg_s": 5.4, "coil_current_a": 1.1}

    verdict = gate.evaluate_command(current, aggressive, chamber_pressure_torr=8e-5)
    print("Safety Gate Verdict:", verdict)