"""
Inverse Digital Twin for Hall Effect Thruster (HET)
Given target thrust, target anode efficiency, and max oscillation index,
solves for recommended actuator setpoints (V_d, m_dot, I_coil).
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from twin.forward_twin import HETForwardDigitalTwin

BOUNDS = [
    (150.0, 350.0),  # discharge_voltage_v [V]
    (1.0, 5.5),      # anode_mass_flow_mg_s [mg/s]
    (1.0, 4.5),      # coil_current_a [A]
]


class HETInverseDigitalTwin:
    def __init__(self, forward_twin: HETForwardDigitalTwin) -> None:
        if not forward_twin.is_fitted:
            raise RuntimeError("Forward digital twin must be fitted before initializing inverse twin.")
        self.forward_twin = forward_twin

    def solve_setpoints(
        self,
        target_thrust_mn: float,
        target_efficiency: float,
        chamber_pressure_torr: float,
        max_oscillation_index: float = 0.50,
    ) -> dict[str, float | bool]:
        seeds = [
            np.array([250.0, 3.0, 2.2]),
            np.array([200.0, 2.0, 2.0]),
            np.array([310.0, 4.0, 2.4]),
        ]

        best_res = None
        best_cost = np.inf

        for x0 in seeds:
            def objective(x: np.ndarray) -> float:
                vd, m_dot, i_coil = float(x[0]), float(x[1]), float(x[2])
                pred = self.forward_twin.predict_state(
                    discharge_voltage_v=vd,
                    anode_mass_flow_mg_s=m_dot,
                    coil_current_a=i_coil,
                    chamber_pressure_torr=chamber_pressure_torr,
                )

                thrust_err = ((pred["thrust_mn"] - target_thrust_mn) / max(target_thrust_mn, 1.0)) ** 2
                eff_err = ((pred["anode_efficiency"] - target_efficiency) / max(target_efficiency, 0.05)) ** 2

                osc_excess = max(0.0, pred["oscillation_index"] - max_oscillation_index)
                safety_penalty = 50.0 * (osc_excess ** 2) + (10.0 * osc_excess if osc_excess > 0 else 0.0)

                return float(2.0 * thrust_err + 1.5 * eff_err + safety_penalty)

            res = minimize(
                objective,
                x0=x0,
                method="SLSQP",
                bounds=BOUNDS,
                options={"maxiter": 60, "ftol": 1e-6},
            )
            if res.fun < best_cost:
                best_cost = float(res.fun)
                best_res = res

        opt_vd, opt_mdot, opt_icoil = [float(v) for v in best_res.x]
        pred_state = self.forward_twin.predict_state(
            discharge_voltage_v=opt_vd,
            anode_mass_flow_mg_s=opt_mdot,
            coil_current_a=opt_icoil,
            chamber_pressure_torr=chamber_pressure_torr,
        )
        is_safe = pred_state["oscillation_index"] <= max_oscillation_index

        return {
            "discharge_voltage_v": round(opt_vd, 2),
            "anode_mass_flow_mg_s": round(opt_mdot, 4),
            "coil_current_a": round(opt_icoil, 4),
            "predicted_thrust_mn": round(pred_state["thrust_mn"], 3),
            "predicted_isp_s": round(pred_state["isp_s"], 1),
            "predicted_efficiency": round(pred_state["anode_efficiency"], 4),
            "predicted_oscillation_index": round(pred_state["oscillation_index"], 4),
            "is_safe": bool(is_safe),
            "objective_cost": round(best_cost, 6),
        }


if __name__ == "__main__":
    df = pd.read_csv(Path("data/het_operating_envelope.csv"))
    fwd = HETForwardDigitalTwin(random_state=42)
    fwd.fit(df)

    inv = HETInverseDigitalTwin(fwd)
    sol = inv.solve_setpoints(
        target_thrust_mn=45.0,
        target_efficiency=0.55,
        chamber_pressure_torr=2.5e-5,
        max_oscillation_index=0.50,
    )
    print("Inverse Digital Twin Solution:", sol)