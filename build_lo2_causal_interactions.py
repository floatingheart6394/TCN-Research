# build_lo2_causal_interactions.py

import pandas as pd
import numpy as np

# ============================================================
# CONFIG
# ============================================================

INPUT_FILE = r"D:\Reshma\light-oauth2-logs\light-oauth2-logs\lo2_temporal_interactions.csv"

OUTPUT_FILE = r"D:\Reshma\light-oauth2-logs\light-oauth2-logs\lo2_causal_interactions.csv"

# ============================================================
# LOAD
# ============================================================

print("=" * 70)
print("LO2 CAUSAL TEMPORAL INTERACTION BUILDER")
print("=" * 70)

print("\nLoading:")
print(INPUT_FILE)

df = pd.read_csv(INPUT_FILE)

print(f"\nRows loaded: {len(df):,}")
print(f"Columns loaded: {len(df.columns)}")

# ============================================================
# SHOW ORIGINAL COLUMNS
# ============================================================

print("\nOriginal columns:")
for i, col in enumerate(df.columns):
    print(f"{i:2d}. {col}")

# ============================================================
# FUTURE / NON-CAUSAL FEATURES
# ============================================================

future_columns = [
    "delta_next",

    "next_normalized_api_path",
    "next_service",
    "next_http_method",
    "next_status_code",
    "next_handler",
    "next_exception_type",
    "next_error_code",
    "next_error_flag",
    "next_exception_flag",
    "next_validation_flag",

    "api_changed_next"
]

print("\nRemoving future-event features:")

for col in future_columns:
    if col in df.columns:
        print("  REMOVE:", col)

df = df.drop(
    columns=[
        c for c in future_columns
        if c in df.columns
    ]
)

# ============================================================
# ADD / VERIFY CAUSAL FEATURES
# ============================================================

# These are features that describe the transition from the
# PREVIOUS event to the CURRENT event.

causal_transition_features = [
    "api_changed_prev",
    "handler_changed_prev",
    "exception_transition_prev",
    "error_transition_prev",
    "status_error_transition"
]

print("\nCausal transition features:")

for col in causal_transition_features:
    if col in df.columns:
        print("  KEEP:", col)

# ============================================================
# VERIFY NO FUTURE FEATURES REMAIN
# ============================================================

remaining_future = []

for col in df.columns:

    name = col.lower()

    if (
        name.startswith("next_")
        or "future" in name
        or name == "delta_next"
        or name == "api_changed_next"
    ):
        remaining_future.append(col)

if remaining_future:

    print("\nERROR: Future features still present:")

    for col in remaining_future:
        print(" ", col)

    raise ValueError(
        "Future-event features remain in the causal dataset."
    )

print("\n✓ No future-event columns remain.")

# ============================================================
# DATA CLEANING
# ============================================================

# Timestamp
if "timestamp" in df.columns:

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

# Label
df["label"] = pd.to_numeric(
    df["label"],
    errors="coerce"
)

df = df.dropna(
    subset=["label"]
).copy()

df["label"] = df["label"].astype(int)

# ============================================================
# NUMERIC CLEANING
# ============================================================

numeric_columns = df.select_dtypes(
    include=[np.number]
).columns

for col in numeric_columns:

    df[col] = (
        df[col]
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
        .fillna(0)
    )

# ============================================================
# CATEGORICAL CLEANING
# ============================================================

categorical_columns = df.select_dtypes(
    include=["object"]
).columns

for col in categorical_columns:

    df[col] = (
        df[col]
        .fillna("NONE")
        .astype(str)
    )

# ============================================================
# SORT
# ============================================================

sort_columns = [
    c for c in [
        "run_id",
        "test_type",
        "service",
        "timestamp"
    ]
    if c in df.columns
]

if sort_columns:

    df = df.sort_values(
        sort_columns
    ).reset_index(drop=True)

# ============================================================
# DIAGNOSTICS
# ============================================================

print("\n" + "=" * 70)
print("CAUSAL DATASET DIAGNOSTICS")
print("=" * 70)

print(
    f"\nRows: {len(df):,}"
)

print(
    f"Columns: {len(df.columns)}"
)

print(
    f"Runs: {df['run_id'].nunique():,}"
)

print(
    f"Tests: {df['test_type'].nunique():,}"
)

print(
    f"Services: {df['service'].nunique():,}"
)

print("\nLabel distribution:")

label_counts = (
    df["label"]
    .value_counts()
    .sort_index()
)

print(label_counts)

# ============================================================
# LABEL DISTRIBUTION BY RUN
# ============================================================

print("\nLabel distribution by run:")

run_stats = (
    df
    .groupby(
        ["run_id", "label"]
    )
    .size()
    .unstack(
        fill_value=0
    )
)

print(run_stats)

# ============================================================
# CAUSAL FEATURE CHECK
# ============================================================

print("\nCausal temporal features:")

causal_features = [
    "delta_prev",
    "local_event_count",
    "local_error_density",
    "local_exception_density",
    "local_validation_density",
    "local_time_span",
    "api_changed_prev",
    "handler_changed_prev",
    "exception_transition_prev",
    "error_transition_prev",
    "status_error_transition"
]

for col in causal_features:

    if col in df.columns:

        print(
            f"  {col:<35} "
            f"min={df[col].min():.4f} "
            f"max={df[col].max():.4f} "
            f"mean={df[col].mean():.4f}"
        )

# ============================================================
# NORMAL VS ANOMALY FEATURE SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("NORMAL VS ANOMALY CAUSAL FEATURES")
print("=" * 70)

available_summary_features = [
    c for c in causal_features
    if c in df.columns
]

if available_summary_features:

    summary = (
        df
        .groupby("label")[
            available_summary_features
        ]
        .mean()
        .T
    )

    summary.columns = [
        "normal"
        if c == 0
        else "anomaly"
        for c in summary.columns
    ]

    print(
        summary.round(6)
    )

# ============================================================
# SAVE
# ============================================================

print("\n" + "=" * 70)
print("SAVING CAUSAL DATASET")
print("=" * 70)

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print(
    f"\nSaved successfully:\n{OUTPUT_FILE}"
)

print(
    f"\nFinal rows: {len(df):,}"
)

print(
    f"Final columns: {len(df.columns)}"
)

print("\nFinal columns:")

for i, col in enumerate(df.columns):
    print(f"{i:2d}. {col}")

print("\n" + "=" * 70)
print("DONE")
print("=" * 70)