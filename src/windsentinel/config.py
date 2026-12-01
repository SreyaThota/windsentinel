"""Central configuration and Kelmarsh SCADA schema constants."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DATA_DIR = ROOT_DIR / "data" / "processed"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

TURBINE_IDS = ["KWF1", "KWF2", "KWF3", "KWF4", "KWF5", "KWF6"]
YEARS = ["2021", "2022"]

# Exact Greenbyte SCADA column names verified from Kelmarsh 2021-2022 files
RAW_TIMESTAMP_COL = "Date and time"
TARGET_RAW_COL = "Generator bearing front temperature (°C)"

SCADA_COLUMN_MAP: dict[str, str] = {
    "Date and time": "timestamp",
    "Wind speed (m/s)": "wind_speed",
    "Wind speed, Standard deviation (m/s)": "wind_speed_std",
    "Power (kW)": "power_kw",
    "Rotor speed (RPM)": "rotor_rpm",
    "Generator RPM (RPM)": "generator_rpm",
    "Nacelle ambient temperature (°C)": "nacelle_ambient_temp",
    "Nacelle temperature (°C)": "nacelle_temp",
    "Front bearing temperature (°C)": "front_bearing_temp",
    "Rear bearing temperature (°C)": "rear_bearing_temp",
    "Generator bearing front temperature (°C)": "gen_bearing_front_temp",
    "Generator bearing rear temperature (°C)": "gen_bearing_rear_temp",
    "Gear oil temperature (°C)": "gear_oil_temp",
    "Stator temperature 1 (°C)": "stator_temp_1",
    "Blade angle (pitch position) A (°)": "blade_pitch_a",
    "Data Availability": "data_availability",
}

TARGET_COL = "gen_bearing_front_temp"
TARGET_DISPLAY_NAME = "Generator Bearing Front Temp (°C)"

# Strict chronological splits (no leakage)
TRAIN_END = "2021-12-31 23:50:00"
VAL_START = "2022-01-01 00:00:00"
VAL_END = "2022-04-30 23:50:00"
TEST_START = "2022-05-01 00:00:00"

# Anomaly & power curve defaults
EWMA_SPAN = 6  # 6 x 10-min = 1 hour thermal smoothing
RESIDUAL_PERCENTILE = 99.0
PERSISTENCE_STEPS = 6  # 6 consecutive 10-min intervals = 1 hour sustained anomaly
POWER_CURVE_BIN_WIDTH = 0.5  # m/s
POWER_CURVE_MIN_WIND = 4.0
POWER_CURVE_MAX_WIND = 13.0
POWER_CURVE_MIN_SAMPLES = 20
POWER_CURVE_PERSISTENCE = 6  # 1 hour sustained under-performance
