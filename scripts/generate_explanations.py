"""Phase 4 pipeline: compute per-alert SHAP drivers and precompute technician notes."""

from __future__ import annotations

import argparse

import pandas as pd

from windsentinel.config import ARTIFACTS_DIR, PROCESSED_DATA_DIR
from windsentinel.explain.shap_explainer import compute_alert_shap
from windsentinel.llm.gemini import get_explainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute SHAP values and technician notes for alerts.")
    parser.add_argument(
        "--use-gemini",
        action="store_true",
        help="Use Gemini API for precomputing top alerts when GEMINI_API_KEY is configured.",
    )
    parser.add_argument(
        "--gemini-limit",
        type=int,
        default=15,
        help="Max number of highest-severity alerts to pre-explain with Gemini (rest use template).",
    )
    args = parser.parse_args()

    print("[1/3] Loading alerts and scored SCADA features...")
    alerts_df = pd.read_parquet(ARTIFACTS_DIR / "alerts.parquet")
    scored_df = pd.read_parquet(PROCESSED_DATA_DIR / "scada_scored.parquet")
    print(f"  Loaded {len(alerts_df)} alerts")

    print("[2/3] Computing per-alert SHAP values via TreeExplainer...")
    shap_df, contexts = compute_alert_shap(alerts_df, scored_df)
    shap_df.to_parquet(ARTIFACTS_DIR / "alert_shap.parquet", index=False)
    print(f"  Saved alert_shap.parquet ({len(shap_df)} rows)")

    print("[3/3] Generating technician notes...")
    explainer = get_explainer(prefer_gemini=args.use_gemini)
    fallback = get_explainer(prefer_gemini=False)
    print(f"  Primary provider: {explainer.name}, fallback: {fallback.name}")

    notes = []
    for idx, ctx in enumerate(contexts):
        if args.use_gemini and idx < args.gemini_limit:
            note = explainer.explain(ctx)
        else:
            note = fallback.explain(ctx)
        notes.append(note.to_dict())

    notes_df = pd.DataFrame(notes)
    notes_df.to_parquet(ARTIFACTS_DIR / "alert_notes.parquet", index=False)
    print(f"  Saved alert_notes.parquet ({len(notes_df)} rows)")


if __name__ == "__main__":
    main()
