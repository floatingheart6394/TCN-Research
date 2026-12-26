import pandas as pd
import numpy as np

# ============================================================
# CONFIG
# ============================================================

INPUT_FILE = r"D:\Reshma\light-oauth2-logs\light-oauth2-logs\lo2_causal_interactions.csv"

OUTPUT_FILE = r"D:\Reshma\light-oauth2-logs\light-oauth2-logs\lo2_causal_final.csv"

WINDOW_SECONDS = 1.0

GROUP_COLS = [
    "run_id",
    "test_type",
    "service"
]

# ============================================================
# LOAD
# ============================================================

print("=" * 70)
print("STRICTLY CAUSAL LO2 FEATURE BUILDER")
print("=" * 70)

print("\nLoading:")
print(INPUT_FILE)

df = pd.read_csv(INPUT_FILE)

print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")

# ============================================================
# REMOVE OLD LOCAL FEATURES
# ============================================================

old_local_features = [
    "local_error_density",
    "local_exception_density",
    "local_validation_density",
    "local_event_count",
    "local_time_span"
]

print("\nRemoving old local-window features:")

for col in old_local_features:
    if col in df.columns:
        print("  REMOVE:", col)

df = df.drop(
    columns=[
        c for c in old_local_features
        if c in df.columns
    ]
)

# ============================================================
# TIMESTAMP
# ============================================================

print("\nParsing timestamps...")

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce"
)

df = df.dropna(
    subset=["timestamp"]
).copy()

# ============================================================
# NUMERIC FEATURES
# ============================================================

numeric_binary = [
    "error_flag",
    "exception_flag",
    "validation_flag",
    "authentication_failure"
]

for col in numeric_binary:

    if col not in df.columns:
        df[col] = 0

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    ).fillna(0)

# ============================================================
# SORT
# ============================================================

print("\nSorting execution groups...")

df = df.sort_values(
    GROUP_COLS + ["timestamp"]
).reset_index(drop=True)

# ============================================================
# BUILD STRICTLY PAST-ONLY FEATURES
# ============================================================

print("\nBuilding strictly backward-looking 1-second features...")

parts = []

group_counter = 0

for group_key, g in df.groupby(
    GROUP_COLS,
    sort=False
):

    group_counter += 1

    g = g.sort_values(
        "timestamp"
    ).copy()

    # --------------------------------------------------------
    # Convert timestamps to seconds
    # --------------------------------------------------------

    t = (
        g["timestamp"]
        .astype("int64")
        .to_numpy()
        / 1e9
    )

    n = len(g)

    error = (
        g["error_flag"]
        .to_numpy()
        .astype(np.float32)
    )

    exception = (
        g["exception_flag"]
        .to_numpy()
        .astype(np.float32)
    )

    validation = (
        g["validation_flag"]
        .to_numpy()
        .astype(np.float32)
    )

    # --------------------------------------------------------
    # Output arrays
    # --------------------------------------------------------

    past_event_count = np.zeros(
        n,
        dtype=np.int32
    )

    past_error_count = np.zeros(
        n,
        dtype=np.int32
    )

    past_exception_count = np.zeros(
        n,
        dtype=np.int32
    )

    past_validation_count = np.zeros(
        n,
        dtype=np.int32
    )

    past_time_span = np.zeros(
        n,
        dtype=np.float32
    )

    # --------------------------------------------------------
    # Prefix sums
    # --------------------------------------------------------

    error_prefix = np.concatenate(
        [[0], np.cumsum(error)]
    )

    exception_prefix = np.concatenate(
        [[0], np.cumsum(exception)]
    )

    validation_prefix = np.concatenate(
        [[0], np.cumsum(validation)]
    )

    # --------------------------------------------------------
    # Two-pointer causal window
    #
    # For event i:
    #
    # [current_time - 1 second, current_time)
    #
    # The CURRENT event is NOT included.
    # Any FUTURE event is NOT included.
    # --------------------------------------------------------

    left = 0

    for i in range(n):

        current_time = t[i]

        while (
            left < i
            and t[left] < current_time - WINDOW_SECONDS
        ):
            left += 1

        # Number of strictly previous events
        past_event_count[i] = i - left

        if i > left:

            past_error_count[i] = int(
                error_prefix[i]
                - error_prefix[left]
            )

            past_exception_count[i] = int(
                exception_prefix[i]
                - exception_prefix[left]
            )

            past_validation_count[i] = int(
                validation_prefix[i]
                - validation_prefix[left]
            )

            past_time_span[i] = (
                current_time - t[left]
            )

    # --------------------------------------------------------
    # Add features
    # --------------------------------------------------------

    g["past_event_count"] = (
        past_event_count
    )

    g["past_error_count"] = (
        past_error_count
    )

    g["past_exception_count"] = (
        past_exception_count
    )

    g["past_validation_count"] = (
        past_validation_count
    )

    g["past_time_span"] = (
        past_time_span
    )

    # --------------------------------------------------------
    # Densities
    # --------------------------------------------------------

    denominator = np.maximum(
        past_event_count,
        1
    )

    g["past_error_density"] = (
        past_error_count / denominator
    )

    g["past_exception_density"] = (
        past_exception_count / denominator
    )

    g["past_validation_density"] = (
        past_validation_count / denominator
    )

    # --------------------------------------------------------
    # Current event relative to past context
    # --------------------------------------------------------

    g["current_error_after_clean"] = (
        (
            g["error_flag"].to_numpy() == 1
        )
        &
        (
            past_error_count == 0
        )
    ).astype(np.int8)

    g["current_exception_after_clean"] = (
        (
            g["exception_flag"].to_numpy() == 1
        )
        &
        (
            past_exception_count == 0
        )
    ).astype(np.int8)

    g["current_validation_after_error"] = (
        (
            g["validation_flag"].to_numpy() == 1
        )
        &
        (
            past_error_count > 0
        )
    ).astype(np.int8)

    parts.append(g)

    if group_counter % 100 == 0:

        print(
            f"Processed groups: "
            f"{group_counter:,}"
        )

# ============================================================
# COMBINE
# ============================================================

print("\nCombining groups...")

result = pd.concat(
    parts,
    ignore_index=True
)

# ============================================================
# FINAL CLEANING
# ============================================================

numeric_cols = result.select_dtypes(
    include=[np.number]
).columns

result[numeric_cols] = (
    result[numeric_cols]
    .replace(
        [np.inf, -np.inf],
        np.nan
    )
    .fillna(0)
)

# ============================================================
# CAUSALITY CHECK
# ============================================================

print("\n" + "=" * 70)
print("CAUSALITY CHECK")
print("=" * 70)

future_cols = []

for col in result.columns:

    name = col.lower()

    if (
        name.startswith("next_")
        or "future" in name
        or name == "delta_next"
        or name == "api_changed_next"
    ):
        future_cols.append(col)

if future_cols:

    print("\nERROR: Future features found:")

    for col in future_cols:
        print(" ", col)

    raise ValueError(
        "Dataset is not causal."
    )

else:

    print(
        "\n✓ No next/future features found."
    )

# ============================================================
# LABEL SUMMARY
# ============================================================

print("\nRows:")
print(f"{len(result):,}")

print("\nColumns:")
print(len(result.columns))

print("\nRuns:")
print(result["run_id"].nunique())

print("\nTests:")
print(result["test_type"].nunique())

print("\nServices:")
print(result["service"].nunique())

print("\nLabels:")

print(
    result["label"]
    .value_counts()
    .sort_index()
)

# ============================================================
# CAUSAL FEATURE SUMMARY
# ============================================================

causal_features = [
    "delta_prev",
    "past_event_count",
    "past_error_count",
    "past_exception_count",
    "past_validation_count",
    "past_error_density",
    "past_exception_density",
    "past_validation_density",
    "past_time_span",
    "api_changed_prev",
    "handler_changed_prev",
    "exception_transition_prev",
    "error_transition_prev",
    "status_error_transition"
]

causal_features = [
    c for c in causal_features
    if c in result.columns
]

print("\nNormal vs anomaly:")

summary = (
    result
    .groupby("label")[causal_features]
    .mean()
    .T
)

summary.columns = [
    "normal" if c == 0 else "anomaly"
    for c in summary.columns
]

print(
    summary.round(6)
)

# ============================================================
# SAVE
# ============================================================

print("\nSaving:")

result.to_csv(
    OUTPUT_FILE,
    index=False
)

print(
    f"\n✓ Saved:\n{OUTPUT_FILE}"
)

print("\n" + "=" * 70)
print("STRICTLY CAUSAL DATASET COMPLETE")
print("=" * 70)