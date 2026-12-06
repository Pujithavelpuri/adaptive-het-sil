"""
Step 2B: Forward Digital Twin for Hall Effect Thruster (HET)
Predicts thrust, specific impulse, anode efficiency, and oscillation risk
from actuator setpoints and chamber pressure.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "discharge_voltage_v",
    "anode_mass_flow_mg_s",
    "coil_current_a",
    "chamber_pressure_torr",
]

TARGET_COLS = [
    "thrust_mn_true",
    "isp_s_true",
    "anode_efficiency_true",
    "oscillation_index",
]


class HETForwardDigitalTwin:
    def __init__(self, random_state: int = 42) -> None:
        base_mlp = MLPRegressor(
            hidden_layer_sizes=(128, 128),
            activation="relu",
            max_iter=1200,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            random_state=random_state,
        )
        self.model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", MultiOutputRegressor(base_mlp)),
            ]
        )
        self.is_fitted = False

    def fit(self, df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> dict[str, dict[str, float]]:
        X = df[FEATURE_COLS].to_numpy(dtype=np.float64)
        y = df[TARGET_COLS].to_numpy(dtype=np.float64)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        self.model.fit(X_train, y_train)
        self.is_fitted = True

        preds = self.model.predict(X_test)
        metrics: dict[str, dict[str, float]] = {}
        for idx, col in enumerate(TARGET_COLS):
            metrics[col] = {
                "mae": float(mean_absolute_error(y_test[:, idx], preds[:, idx])),
                "r2": float(r2_score(y_test[:, idx], preds[:, idx])),
            }
        return metrics

    def predict_state(
        self,
        discharge_voltage_v: float,
        anode_mass_flow_mg_s: float,
        coil_current_a: float,
        chamber_pressure_torr: float,
    ) -> dict[str, float]:
        if not self.is_fitted:
            raise RuntimeError("Forward digital twin must be fitted before calling predict_state().")

        x = np.array(
            [[discharge_voltage_v, anode_mass_flow_mg_s, coil_current_a, chamber_pressure_torr]],
            dtype=np.float64,
        )
        pred = self.model.predict(x)[0]
        return {
            "thrust_mn": float(pred[0]),
            "isp_s": float(pred[1]),
            "anode_efficiency": float(np.clip(pred[2], 0.0, 1.0)),
            "oscillation_index": float(np.clip(pred[3], 0.0, 1.0)),
        }


if __name__ == "__main__":
    data_path = Path("data/het_operating_envelope.csv")
    df = pd.read_csv(data_path)

    twin = HETForwardDigitalTwin(random_state=42)
    metrics = twin.fit(df)

    print("Forward Digital Twin Holdout Metrics:")
    for target, m in metrics.items():
        print(f"  {target:22s} -> MAE: {m['mae']:.4f} | R2: {m['r2']:.4f}")

    sample_pred = twin.predict_state(
        discharge_voltage_v=280.0,
        anode_mass_flow_mg_s=3.2,
        coil_current_a=2.2,
        chamber_pressure_torr=2.5e-5,
    )
    print("\nSample Forward Prediction:", sample_pred)