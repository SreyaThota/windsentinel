# WindSentinel

**Early-warning anomaly detection for wind turbines combining a LightGBM Normal Behaviour Model, empirical power-curve monitoring, SHAP attributions, and plain-language field technician alerts.**

> **Live Demo:** Deploy directly to Streamlit Community Cloud (`app/streamlit_app.py`) using the precomputed `artifacts/*.parquet` files — zero raw data download or API key required.  

![WindSentinel replay: KWF2 generator fan overload, Oct 2022. The thermal alert fires about 68 hours before the logged stop.](docs/demo.gif)

*Replay of turbine KWF2, 22–28 Oct 2022: the bearing temperature drifts above the model's expected value and alert ALT-0154 fires about 68 hours before the "Overload generator fan 1" stop.*

---

## Problem

Unplanned wind turbine outages drive high O&M dispatch costs and lost generation. Standard SCADA threshold alarms typically trigger **after** a component overheats or trips offline. **WindSentinel** detects subtle thermal drift and sustained aerodynamic under-performance hours to days before a forced stop, and translates each alert into an explainable technician brief.

---

## Approach

1. **Status-Aligned Cleaning:** Aligns 2 years (2021–2022, 630,720 10-minute rows across 6 Senvion MM92 turbines) onto a 10-minute UTC grid, flags physical sensor rails (e.g., `324.1 °C` open-circuit spikes), and labels healthy operating periods using Greenbyte status/event logs (excluding stops, forced outages, warnings, communication losses, and ±1–2 h fault buffers).
2. **Normal Behaviour Model (NBM):** Trains a LightGBM regressor **strictly on healthy 2021 data** (`178,805` rows) to predict `Generator bearing front temperature (°C)` from wind speed, active power, rotor/generator RPM, ambient/nacelle temperatures, blade pitch, and input-only 1h/3h thermal rolling averages (no target lags, zero leakage).
3. **Residual Scoring & Persistence:** Smooths `actual − predicted` residuals with a 1-hour EWMA (`span=6`), calibrates the positive alert threshold at the **99.5th percentile of healthy Jan–Apr 2022 validation residuals (`+4.02 °C`)**, and requires **6 consecutive 10-minute intervals (`1.0 h`)** to suppress transient spikes.
4. **Power-Curve Check:** Bins active power by `0.5 m/s` wind-speed intervals per turbine on healthy 2021 data and flags sustained output below the 10th percentile (`>= 150 kW` deficit, non-curtailed `blade_pitch <= 5°`).
5. **Explainability & Technician Notes:** Computes per-alert `shap.TreeExplainer` contributions (top 3 drivers + full feature breakdown) and passes structured context (expected vs actual temperature, residual trend, power-curve deviation) to a pluggable LLM interface (`GeminiExplainerProvider` via `GEMINI_API_KEY`, with automatic deterministic `TemplateExplainerProvider` fallback).

---

## Honest Results (Out-of-Sample 2022)

### 1. Normal Behaviour Model (`Generator bearing front temperature (°C)`)

| Chronological Split | Healthy Rows | MAE (°C) | RMSE (°C) | R² | P99 Residual (°C) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train (`2021 Jan–Dec`) | 178,805 | 1.06 | 1.44 | 0.933 | 3.93 |
| Validation (`2022 Jan–Apr`) | 79,223 | 1.21 | 1.65 | 0.911 | 3.85 |
| Test (`2022 May–Dec`) | 118,848 | 1.43 | 2.04 | 0.777 | 6.70 |

### 2. Event-Based Early Warning (72 h Lookback, Forced Outages ≥ 0.5 h)

| Detector | Window | Forced Outages Preceded | Thermal / Drivetrain Outages Preceded | Median Lead Time (h) | False Alerts / Turbine-Month (Strict / Any Stop) |
| --- | --- | ---: | ---: | ---: | ---: |
| **Thermal NBM** | May–Dec 2022 (Test) | 4 / 19 (21.1%) | 3 / 10 (30.0%) | **34.95** | 2.77 / 2.22 |
| **Thermal + Power Curve** | May–Dec 2022 (Test) | 7 / 19 (36.8%) | 4 / 10 (40.0%) | **14.86** | 5.67 / 4.60 |
| **Thermal NBM** | Full 2022 (Val + Test) | 5 / 49 (10.2%) | 3 / 13 (23.1%) | **68.44** | 2.11 / 1.74 |
| **Thermal + Power Curve** | Full 2022 (Val + Test) | 8 / 49 (16.3%) | 4 / 13 (30.8%) | **38.55** | 4.18 / 3.43 |

Notable detected events in unseen 2022 data:
- **`KWF2` — `Overload generator fan 1` (`2022-10-27 12:26 UTC`, 4.0 h outage):** Preceded by thermal alert `ALT-0154` with **68.4 h** lead time (`+19.0 °C` peak residual).
- **`KWF3`, `KWF5`, `KWF6` — UK Heatwave `Max.temp.conv.inl.>perm.out.t.` (`2022-07-19`):** All three turbines flagged **14.9 h**, **7.6 h**, and **1.5 h** ahead of forced converter temperature stops.

---

## Architecture

```mermaid
flowchart LR
    A["Kelmarsh SCADA + Status Logs<br/>(2021–2022, 10-min UTC)"] --> B["Cleaning & Healthy Labeling<br/>(exclude stops, outages, ±2h buffer)"]
    B --> C["LightGBM NBM<br/>(predicts Gen Bearing Front Temp)"]
    B --> D["Per-Turbine Power Curves<br/>(0.5 m/s bins, P10 bound)"]
    C --> E["1h EWMA Residual > +4.02°C<br/>(6-step / 1h persistence)"]
    D --> E
    E --> F["SHAP TreeExplainer<br/>(top-3 drivers + context)"]
    F --> G["Pluggable Explainer<br/>(Gemini API or Rule-Based Template)"]
    G --> H["Streamlit + Plotly App<br/>(precomputed /artifacts parquet)"]
```

---

## Run Locally

### Option A: Launch the Live Dashboard Immediately (Precomputed Artifacts)

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux:        source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps

# Optional: add GEMINI_API_KEY in .env (template fallback works automatically without it)
cp .env.example .env

streamlit run app/streamlit_app.py
```

### Option B: Run the Full Offline ML Pipeline from Raw Zenodo Data

```bash
python scripts/download_data.py --years 2021 2022
python scripts/train_nbm.py
python scripts/score_and_evaluate.py
python scripts/generate_explanations.py
```

### Option C: Run via Docker

```bash
docker build -t windsentinel .
docker run -p 8501:8501 --env-file .env windsentinel
```

---

## Deploy Free (Streamlit Community Cloud)

1. Push this repository to GitHub (the precomputed `artifacts/*.parquet` files are included and lightweight, while raw `data/` and `.env` are gitignored).
2. Go to [share.streamlit.io](https://share.streamlit.io), click **New app**, select your repo/branch, and set **Main file path** to `app/streamlit_app.py`.
3. Under **Advanced settings**, ensure Python **3.11** is selected. *(Optional)* Add `GEMINI_API_KEY = "..."` in **Secrets**; if omitted, the app runs live with the rule-based technician note fallback.
4. Click **Deploy** — recruiters can open the public URL with zero setup.

---

## Limitations & Next Steps

- **Physical sensor scope:** A single-target generator-bearing NBM cannot anticipate non-thermal faults such as anemometer defects, blade pitch limit switches, or tower wind oscillations without dedicated subsystem models.
- **10-minute resolution:** Averaged SCADA telemetry misses high-frequency vibration transients and sudden electrical trips (`Frequency converter error`).
- **False-alert trade-off:** Year-over-year thermal drift (`test R² = 0.777` vs `val R² = 0.911`) produces ~2.1–2.8 strict false thermal alerts per turbine-month; adaptive baseline recalibration or multi-signal Mahalanobis aggregation across gearbox, stator, and front/rear bearings is the natural next step.

---

## Data Attribution & Disclaimer

- **Dataset:** *Kelmarsh wind farm data* (6 × Senvion MM92, 12.3 MW), published by **Cubico Sustainable Investments** (Charlie Plumley & Roberta Takeuchi) on Zenodo ([DOI: 10.5281/zenodo.16807551](https://doi.org/10.5281/zenodo.16807551)) under the **Creative Commons Attribution 4.0 International (CC-BY-4.0)** license.
- **Disclaimer:** Independent prototype built on open data. Not affiliated with any turbine manufacturer or energy company.
