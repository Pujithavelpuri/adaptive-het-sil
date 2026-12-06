from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
"""
Step 2A: Kalman Filter for HET Sensor Telemetry Denoising (Claim 4)
Filters noisy voltage, discharge current, magnetic field, and photodiode signals.
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class ScalarKalmanFilter:
    process_var: float
    meas_var: float
    x: float | None = None
    p: float = 1.0

    def update(self, z: float) -> float:
        if self.x is None:
            self.x = float(z)
            self.p = self.meas_var
            return self.x

        # Prediction step
        x_pred = self.x
        p_pred = self.p + self.process_var

        # Measurement update step
        k_gain = p_pred / (p_pred + self.meas_var)
        self.x = x_pred + k_gain * (float(z) - x_pred)
        self.p = (1.0 - k_gain) * p_pred
        return self.x


class HETTelemetryKalmanFilter:
    def __init__(self) -> None:
        self.filters = {
            "discharge_voltage_v": ScalarKalmanFilter(process_var=0.25, meas_var=3.24),      # ~1.8 V std
            "discharge_current_a": ScalarKalmanFilter(process_var=0.002, meas_var=0.015),    # current + ripple
            "magnetic_field_gauss": ScalarKalmanFilter(process_var=0.40, meas_var=6.25),     # ~2.5 G std
            "plume_photodiode_v": ScalarKalmanFilter(process_var=0.001, meas_var=0.008),     # photodiode + ripple
        }

    def reset(self) -> None:
        for kf in self.filters.values():
            kf.x = None
            kf.p = 1.0

    def step(self, reading: dict[str, float]) -> dict[str, float]:
        return {
            f"{name}_kf": self.filters[name].update(reading[f"{name}_noisy"])
            for name in self.filters
        }

    def filter_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        self.reset()
        rows = []
        for row in df.itertuples(index=False):
            payload = {
                "discharge_voltage_v_noisy": row.discharge_voltage_v_noisy,
                "discharge_current_a_noisy": row.discharge_current_a_noisy,
                "magnetic_field_gauss_noisy": row.magnetic_field_gauss_noisy,
                "plume_photodiode_v_noisy": row.plume_photodiode_v_noisy,
            }
            rows.append(self.step(payload))
        return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


if __name__ == "__main__":
    # Test on a smooth/stepped time series (200 steps at a steady operating point, then a step)
    n_steps = 200
    true_current = np.concatenate([np.full(100, 1.8), np.full(100, 3.2)])
    noisy_current = true_current + np.random.default_rng(42).normal(0.0, 0.08, n_steps)

    kf = ScalarKalmanFilter(process_var=0.02, meas_var=0.0064)
    filtered_current = [kf.update(z) for z in noisy_current]

    raw_rmse = np.sqrt(np.mean((noisy_current - true_current) ** 2))
    kf_rmse = np.sqrt(np.mean((np.array(filtered_current) - true_current) ** 2))
    print(f"Stepped Trajectory RMSE -> Noisy: {raw_rmse:.4f} A | Kalman Filtered: {kf_rmse:.4f} A")