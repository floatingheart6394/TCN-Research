import pandas as pd
import numpy as np

INPUT_FILE = "lo2_causal_final.csv"
OUTPUT_FILE = "lo2_rich_causal.csv"

print("=" * 70)
print("BUILDING RICH CAUSAL API EVENT REPRESENTATION")
print("=" * 70)

# ============================================================
# LOAD
# ============================================================

df = pd.read_csv(INPUT_FILE)

print(f"\nLoaded rows: {len(df):,}")

# ============================================================
# NUMERIC CONVERSION
# ============================================================

numeric_cols = [
    "delta_prev",
    "past_event_count",
    "past_time_span",
    "past_error_density",
    "past_exception_density",
    "past_validation_density",
    "past_error_count",
    "past_exception_count",
    "past_validation_count",

    "error_flag",
    "exception_flag",
    "authentication_failure",
    "validation_flag",

    "prev_error_flag",
    "prev_exception_flag",
    "prev_validation_flag",

    "api_changed_prev",
    "handler_changed_prev",
    "exception_transition_prev",
    "error_transition_prev",
    "status_error_transition",

    "current_error_after_clean",
    "current_exception_after_clean",
    "current_validation_after_error",
]

for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        ).fillna(0)

# ============================================================
# SORT
# ============================================================

if "timestamp" in df.columns:
    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

    df = df.sort_values(
        ["run_id", "test_type", "service", "timestamp"],
        kind="stable"
    ).reset_index(drop=True)

# ============================================================
# BASIC CAUSAL EVENT FEATURES
# ============================================================

print("\nCreating causal event features...")

# ------------------------------------------------------------
# Time-gap transformations
# ------------------------------------------------------------

df["delta_prev_log"] = np.log1p(
    df["delta_prev"].clip(lower=0)
)

df["delta_prev_sq"] = (
    df["delta_prev"] ** 2
)

# ------------------------------------------------------------
# Temporal density transformations
# ------------------------------------------------------------

df["past_event_count_log"] = np.log1p(
    df["past_event_count"].clip(lower=0)
)

df["past_time_span_log"] = np.log1p(
    df["past_time_span"].clip(lower=0)
)

df["event_rate_1s"] = (
    df["past_event_count"]
    /
    (df["past_time_span"] + 1e-3)
)

df["event_rate_log"] = np.log1p(
    df["event_rate_1s"].clip(lower=0)
)

# ============================================================
# EVENT STATE
# ============================================================

df["current_event_pressure"] = (
    df["error_flag"]
    +
    df["exception_flag"]
    +
    df["validation_flag"]
)

df["previous_event_pressure"] = (
    df["prev_error_flag"]
    +
    df["prev_exception_flag"]
    +
    df["prev_validation_flag"]
)

df["pressure_change"] = (
    df["current_event_pressure"]
    -
    df["previous_event_pressure"]
)

# ============================================================
# ERROR / EXCEPTION / VALIDATION INTERACTIONS
# ============================================================

df["error_x_validation"] = (
    df["error_flag"]
    *
    df["validation_flag"]
)

df["exception_x_validation"] = (
    df["exception_flag"]
    *
    df["validation_flag"]
)

df["error_x_exception"] = (
    df["error_flag"]
    *
    df["exception_flag"]
)

df["past_error_x_density"] = (
    df["past_error_count"]
    *
    df["past_error_density"]
)

df["past_exception_x_density"] = (
    df["past_exception_count"]
    *
    df["past_exception_density"]
)

df["past_validation_x_density"] = (
    df["past_validation_count"]
    *
    df["past_validation_density"]
)

# ============================================================
# CAUSAL STATE TRANSITIONS
# ============================================================

df["error_started"] = (
    (
        df["error_flag"] == 1
    )
    &
    (
        df["prev_error_flag"] == 0
    )
).astype(np.int8)

df["exception_started"] = (
    (
        df["exception_flag"] == 1
    )
    &
    (
        df["prev_exception_flag"] == 0
    )
).astype(np.int8)

df["validation_started"] = (
    (
        df["validation_flag"] == 1
    )
    &
    (
        df["prev_validation_flag"] == 0
    )
).astype(np.int8)

df["clean_to_error"] = (
    (
        df["error_flag"] == 1
    )
    &
    (
        df["previous_event_pressure"] == 0
    )
).astype(np.int8)

df["clean_to_exception"] = (
    (
        df["exception_flag"] == 1
    )
    &
    (
        df["previous_event_pressure"] == 0
    )
).astype(np.int8)

df["validation_to_error"] = (
    (
        df["error_flag"] == 1
    )
    &
    (
        df["prev_validation_flag"] == 1
    )
).astype(np.int8)

# ============================================================
# TEMPORAL × STATE INTERACTIONS
# ============================================================

df["short_gap_error"] = (
    (
        df["delta_prev"] <= 0.05
    )
    &
    (
        df["error_flag"] == 1
    )
).astype(np.int8)

df["short_gap_exception"] = (
    (
        df["delta_prev"] <= 0.05
    )
    &
    (
        df["exception_flag"] == 1
    )
).astype(np.int8)

df["short_gap_validation"] = (
    (
        df["delta_prev"] <= 0.05
    )
    &
    (
        df["validation_flag"] == 1
    )
).astype(np.int8)

df["high_rate_error"] = (
    (
        df["event_rate_1s"] > 20
    )
    &
    (
        df["error_flag"] == 1
    )
).astype(np.int8)

df["high_rate_exception"] = (
    (
        df["event_rate_1s"] > 20
    )
    &
    (
        df["exception_flag"] == 1
    )
).astype(np.int8)

# ============================================================
# PAST-DOMINANCE FEATURES
# ============================================================

df["past_error_fraction"] = (
    df["past_error_count"]
    /
    (df["past_event_count"] + 1e-3)
)

df["past_exception_fraction"] = (
    df["past_exception_count"]
    /
    (df["past_event_count"] + 1e-3)
)

df["past_validation_fraction"] = (
    df["past_validation_count"]
    /
    (df["past_event_count"] + 1e-3)
)

# ============================================================
# CURRENT VS PAST
# ============================================================

df["error_vs_past"] = (
    df["error_flag"]
    *
    (1.0 + df["past_error_density"])
)

df["exception_vs_past"] = (
    df["exception_flag"]
    *
    (1.0 + df["past_exception_density"])
)

df["validation_vs_past"] = (
    df["validation_flag"]
    *
    (1.0 + df["past_validation_density"])
)

# ============================================================
# API / HANDLER CHANGE INTERACTIONS
# ============================================================

df["api_change_x_short_gap"] = (
    df["api_changed_prev"]
    *
    (df["delta_prev"] <= 0.05).astype(np.int8)
)

df["handler_change_x_short_gap"] = (
    df["handler_changed_prev"]
    *
    (df["delta_prev"] <= 0.05).astype(np.int8)
)

df["api_change_x_error"] = (
    df["api_changed_prev"]
    *
    df["error_flag"]
)

df["api_change_x_exception"] = (
    df["api_changed_prev"]
    *
    df["exception_flag"]
)

df["handler_change_x_error"] = (
    df["handler_changed_prev"]
    *
    df["error_flag"]
)

# ============================================================
# REMOVE NON-CAUSAL / IDENTIFIER COLUMNS
# ============================================================

# We retain identifiers required to reconstruct sequences.
keep_columns = [
    "run_id",
    "test_type",
    "service",
    "timestamp",
    "label",
]

# Original causal features
keep_columns += [
    col
    for col in numeric_cols
    if col in df.columns
]

# New rich causal features
rich_features = [
    "delta_prev_log",
    "delta_prev_sq",

    "past_event_count_log",
    "past_time_span_log",

    "event_rate_1s",
    "event_rate_log",

    "current_event_pressure",
    "previous_event_pressure",
    "pressure_change",

    "error_x_validation",
    "exception_x_validation",
    "error_x_exception",

    "past_error_x_density",
    "past_exception_x_density",
    "past_validation_x_density",

    "error_started",
    "exception_started",
    "validation_started",

    "clean_to_error",
    "clean_to_exception",
    "validation_to_error",

    "short_gap_error",
    "short_gap_exception",
    "short_gap_validation",

    "high_rate_error",
    "high_rate_exception",

    "past_error_fraction",
    "past_exception_fraction",
    "past_validation_fraction",

    "error_vs_past",
    "exception_vs_past",
    "validation_vs_past",

    "api_change_x_short_gap",
    "handler_change_x_short_gap",

    "api_change_x_error",
    "api_change_x_exception",

    "handler_change_x_error",
]

keep_columns += rich_features

# Remove duplicate columns
keep_columns = list(dict.fromkeys(keep_columns))

df_out = df[keep_columns].copy()

# ============================================================
# CLEAN INF / NAN
# ============================================================

feature_cols = [
    c for c in df_out.columns
    if c not in [
        "run_id",
        "test_type",
        "service",
        "timestamp",
        "label",
    ]
]

df_out[feature_cols] = (
    df_out[feature_cols]
    .replace([np.inf, -np.inf], 0)
    .fillna(0)
)

# ============================================================
# VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("RICH CAUSAL REPRESENTATION SUMMARY")
print("=" * 70)

print(f"\nRows        : {len(df_out):,}")
print(f"Features    : {len(feature_cols)}")
print(f"Total cols  : {len(df_out.columns)}")

print("\nLabels:")
print(
    df_out["label"].value_counts().sort_index()
)

print("\nFeature list:")

for i, col in enumerate(feature_cols):
    print(f"{i:02d}. {col}")

# ============================================================
# SAVE
# ============================================================

df_out.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n" + "=" * 70)
print("SAVED")
print("=" * 70)

print(f"\nOutput: {OUTPUT_FILE}")
print("\nDone.")