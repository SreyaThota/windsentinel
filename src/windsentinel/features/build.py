"""Feature engineering for the Normal Behaviour Model (no target leakage)."""

from __future__ import annotations

import pandas as pd

from windsentinel.config import TURBINE_IDS

FEATURE_COLUMNS: list[str] = [
    "wind_speed",
    "wind_speed_std",
    "power_kw",
    "rotor_rpm",
    "generator_rpm",
    "nacelle_ambient_temp",
    "nacelle_temp",
    "blade_pitch_a",
    "power_kw_roll_mean_1h",
    "power_kw_roll_mean_3h",
    "nacelle_temp_roll_mean_1h",
    "nacelle_ambient_temp_roll_mean_3h",
    "wind_speed_roll_mean_1h",
    "turbine_idx",
]

FEATURE_LABELS: dict[str, str] = {
    "wind_speed": "Wind speed (m/s)",
    "wind_speed_std": "Wind speed std dev (m/s)",
    "power_kw": "Active power (kW)",
    "rotor_rpm": "Rotor speed (RPM)",
    "generator_rpm": "Generator speed (RPM)",
    "nacelle_ambient_temp": "Nacelle ambient temp (°C)",
    "nacelle_temp": "Nacelle internal temp (°C)",
    "blade_pitch_a": "Blade pitch angle A (°)",
    "power_kw_roll_mean_1h": "1h avg active power (kW)",
    "power_kw_roll_mean_3h": "3h avg active power (kW)",
    "nacelle_temp_roll_mean_1h": "1h avg nacelle temp (°C)",
    "nacelle_ambient_temp_roll_mean_3h": "3h avg ambient temp (°C)",
    "wind_speed_roll_mean_1h": "1h avg wind speed (m/s)",
    "turbine_idx": "Turbine ID",
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add input-only thermal inertia rolling features and turbine index."""
    out = df.sort_values(["turbine_id", "timestamp"]).copy()
    turbine_map = {tid: idx for idx, tid in enumerate(TURBINE_IDS)}
    out["turbine_idx"] = out["turbine_id"].map(turbine_map).fillna(-1).astype(int)

    grp = out.groupby("turbine_id", sort=False)
    out["power_kw_roll_mean_1h"] = grp["power_kw"].transform(
        lambda s: s.rolling(window=6, min_periods=1).mean()
    )
    out["power_kw_roll_mean_3h"] = grp["power_kw"].transform(
        lambda s: s.rolling(window=18, min_periods=1).mean()
    )
    out["nacelle_temp_roll_mean_1h"] = grp["nacelle_temp"].transform(
        lambda s: s.rolling(window=6, min_periods=1).mean()
    )
    out["nacelle_ambient_temp_roll_mean_3h"] = grp["nacelle_ambient_temp"].transform(
        lambda s: s.rolling(window=18, min_periods=1).mean()
    )
    out["wind_speed_roll_mean_1h"] = grp["wind_speed"].transform(
        lambda s: s.rolling(window=6, min_periods=1).mean()
    )

    return out
