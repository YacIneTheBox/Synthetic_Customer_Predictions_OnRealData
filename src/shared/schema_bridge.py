"""Bridge between Option 1 granular Parquet predictions and Student A's 4-column CSV format."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.shared.paths import PREDICTIONS_DIR

REQUIRED_COLS = [
    "customer_id",
    "model_name",
    "model_size_b",
    "experiment",
    "prompt_version",
    "prompt_mode",
    "treatment",
    "sample_id",
    "pred_visit",
    "pred_conversion",
    "parse_ok",
]
OPTIONAL_COLS = [
    "pred_spend",
    "pred_visit_prob",
    "pred_conversion_prob",
    "latency_ms",
]
KEY_COLS = [
    "customer_id",
    "model_name",
    "experiment",
    "prompt_version",
    "prompt_mode",
    "treatment",
    "sample_id",
]
RUN_GROUP_COLS = ["model_name", "experiment", "prompt_version", "prompt_mode"]
TREATMENT_TO_EMAIL = {
    "No E-Mail": "no_email",
    "Mens E-Mail": "mens_email",
    "Womens E-Mail": "womens_email",
}


def validate_option1_predictions(df: pd.DataFrame) -> None:
    missing = sorted(set(REQUIRED_COLS) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required Option 1 columns: {missing}")

    invalid_treatments = sorted(set(df["treatment"].dropna().unique()) - set(TREATMENT_TO_EMAIL))
    if invalid_treatments:
        raise ValueError(
            f"Invalid treatment values: {invalid_treatments}. "
            f"Allowed: {sorted(TREATMENT_TO_EMAIL)}."
        )

    if df.duplicated(subset=KEY_COLS).any():
        raise ValueError(f"Duplicate rows found for composite key {KEY_COLS}.")


def to_student_a_predictions(df: pd.DataFrame, use_probs: bool = False) -> pd.DataFrame:
    """Aggregate Option 1 granular rows into Student A's (customer_id, email, p_visit, p_buy)."""
    validate_option1_predictions(df)

    n_runs = df[RUN_GROUP_COLS].drop_duplicates().shape[0]
    if n_runs != 1:
        raise ValueError(
            f"Expected a single run over {RUN_GROUP_COLS}, found {n_runs}. "
            "Filter to one run before exporting to Student A's CSV format."
        )

    df_ok = df[df["parse_ok"].astype(bool)].copy()
    if use_probs:
        for prob_col, bin_col in [
            ("pred_visit_prob", "pred_visit"),
            ("pred_conversion_prob", "pred_conversion"),
        ]:
            if prob_col not in df_ok.columns:
                raise ValueError(f"Column {prob_col!r} is required when use_probs=True.")
            df_ok[f"_{prob_col}_eff"] = pd.to_numeric(df_ok[prob_col], errors="coerce").fillna(
                pd.to_numeric(df_ok[bin_col], errors="raise")
            )
        visit_col, buy_col = "_pred_visit_prob_eff", "_pred_conversion_prob_eff"
    else:
        visit_col, buy_col = "pred_visit", "pred_conversion"
        df_ok[visit_col] = pd.to_numeric(df_ok[visit_col], errors="raise")
        df_ok[buy_col] = pd.to_numeric(df_ok[buy_col], errors="raise")

    agg = (
        df_ok.groupby(["customer_id", "treatment"], as_index=False)
        .agg(p_visit=(visit_col, "mean"), p_buy=(buy_col, "mean"))
    )
    agg["email"] = agg["treatment"].map(TREATMENT_TO_EMAIL)
    return (
        agg[["customer_id", "email", "p_visit", "p_buy"]]
        .sort_values(["customer_id", "email"])
        .reset_index(drop=True)
    )


def save_predictions_bundle(
    df: pd.DataFrame,
    method_name: str,
    predictions_dir: Path = PREDICTIONS_DIR,
    parquet_filename: str | None = None,
    use_probs: bool = False,
) -> tuple[Path, Path]:
    """Validate and save both full Option 1 Parquet and Student A's 4-column CSV."""
    student_a_df = to_student_a_predictions(df, use_probs=use_probs)
    predictions_dir.mkdir(parents=True, exist_ok=True)

    parquet_df = df.copy()
    for col in OPTIONAL_COLS:
        if col not in parquet_df.columns:
            parquet_df[col] = pd.Series([pd.NA] * len(parquet_df), dtype="Float32")
    parquet_df["customer_id"] = parquet_df["customer_id"].astype("int64")
    parquet_df["model_size_b"] = parquet_df["model_size_b"].astype("float32")
    parquet_df["sample_id"] = parquet_df["sample_id"].astype("int32")
    parquet_df["pred_visit"] = parquet_df["pred_visit"].astype("Int8")
    parquet_df["pred_conversion"] = parquet_df["pred_conversion"].astype("Int8")
    parquet_df["parse_ok"] = parquet_df["parse_ok"].astype("bool")
    for col in OPTIONAL_COLS:
        parquet_df[col] = pd.to_numeric(parquet_df[col], errors="coerce").astype("Float32")

    ordered_cols = REQUIRED_COLS + OPTIONAL_COLS + [
        c for c in parquet_df.columns if c not in REQUIRED_COLS + OPTIONAL_COLS
    ]
    parquet_path = predictions_dir / (parquet_filename or f"{method_name}.parquet")
    csv_path = predictions_dir / f"{method_name}_predictions.csv"

    parquet_df[ordered_cols].to_parquet(parquet_path, index=False, compression="snappy")
    student_a_df.to_csv(csv_path, index=False)
    return parquet_path, csv_path
