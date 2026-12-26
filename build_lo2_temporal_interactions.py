import os
import numpy as np
import pandas as pd
from collections import Counter

# ============================================================
# CONFIG
# ============================================================

INPUT = "lo2_rich_events_sample.csv"
OUTPUT = "lo2_temporal_interactions.csv"

# Local temporal context
PREV_EVENTS = 10
NEXT_EVENTS = 10

# Only keep events with an API path OR meaningful activity.
# Set False if you want every raw event.
KEEP_RELEVANT_ONLY = True


# ============================================================
# LOAD
# ============================================================

print("=" * 80)
print("LO2 TEMPORAL INTERACTION BUILDER")
print("=" * 80)

print("\nInput:", INPUT)

if not os.path.exists(INPUT):
    raise FileNotFoundError(
        f"Cannot find {INPUT}"
    )

print("\nLoading CSV...")

df = pd.read_csv(
    INPUT,
    low_memory=False
)

print(
    "Loaded:",
    f"{len(df):,}",
    "events"
)


# ============================================================
# BASIC CLEANING
# ============================================================

print("\nCleaning columns...")

string_columns = [
    "run_id",
    "test_type",
    "service",
    "timestamp",
    "api_path",
    "normalized_api_path",
    "http_method",
    "log_level",
    "handler",
    "exception_type",
    "error_code",
    "severity",
    "validation_field",
]

for col in string_columns:

    if col in df.columns:

        df[col] = (
            df[col]
            .fillna("")
            .astype(str)
        )


numeric_columns = [
    "status_code",
    "error_flag",
    "exception_flag",
    "authentication_success",
    "authentication_failure",
    "validation_flag",
    "path_depth",
    "path_has_uuid",
    "path_has_none",
    "path_has_invalid_client",
    "path_has_invalid_service",
    "path_has_AAAAAA",
    "label",
]

for col in numeric_columns:

    if col in df.columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        ).fillna(0)


# ============================================================
# TIMESTAMP
# ============================================================

print("\nConverting timestamps...")

df["time_seconds"] = (
    pd.to_timedelta(
        df["timestamp"],
        errors="coerce"
    )
    .dt.total_seconds()
)

df["time_seconds"] = (
    df["time_seconds"]
    .fillna(0)
)


# ============================================================
# SORT
# ============================================================

print("\nSorting chronologically...")

# IMPORTANT:
# test_type is NOT a model feature.
# It is used only to keep independent test executions apart.
#
# Events from different test executions must never be placed
# into the same temporal neighborhood.

GROUP_COLUMNS = [
    "run_id",
    "test_type",
    "service",
]

df = df.sort_values(
    GROUP_COLUMNS + ["time_seconds"],
    kind="mergesort"
).reset_index(drop=True)


# ============================================================
# OPTIONAL RELEVANT EVENT FILTER
# ============================================================

if KEEP_RELEVANT_ONLY:

    print("\nFiltering relevant events...")

    relevant = (
        (df["api_path"] != "")
        |
        (df["error_flag"] == 1)
        |
        (df["exception_flag"] == 1)
        |
        (df["handler"] != "")
        |
        (df["error_code"] != "")
        |
        (df["validation_flag"] == 1)
    )

    before = len(df)

    df = df.loc[relevant].copy()

    print(
        "Events before:",
        f"{before:,}"
    )

    print(
        "Events after :",
        f"{len(df):,}"
    )


# ============================================================
# TEMPORAL FEATURES
# ============================================================

print("\nBuilding temporal features...")

# We construct one row per event.

# ------------------------------------------------------------
# Basic temporal delta
# ------------------------------------------------------------

df["prev_time"] = (
    df.groupby(GROUP_COLUMNS)["time_seconds"]
    .shift(1)
)

df["next_time"] = (
    df.groupby(GROUP_COLUMNS)["time_seconds"]
    .shift(-1)
)

df["delta_prev"] = (
    df["time_seconds"]
    -
    df["prev_time"]
).fillna(0)

df["delta_next"] = (
    df["next_time"]
    -
    df["time_seconds"]
).fillna(0)


# Prevent pathological values
df["delta_prev"] = (
    df["delta_prev"]
    .clip(lower=0, upper=60)
)

df["delta_next"] = (
    df["delta_next"]
    .clip(lower=0, upper=60)
)


# ============================================================
# PREVIOUS EVENT FEATURES
# ============================================================

prev_columns = [

    "normalized_api_path",
    "service",
    "http_method",
    "status_code",
    "handler",
    "exception_type",
    "error_code",
    "error_flag",
    "exception_flag",
    "validation_flag",
]

for col in prev_columns:

    df[
        "prev_" + col
    ] = (
        df.groupby(GROUP_COLUMNS)[col]
        .shift(1)
    )


# ============================================================
# NEXT EVENT FEATURES
# ============================================================

next_columns = [

    "normalized_api_path",
    "service",
    "http_method",
    "status_code",
    "handler",
    "exception_type",
    "error_code",
    "error_flag",
    "exception_flag",
    "validation_flag",
]

for col in next_columns:

    df[
        "next_" + col
    ] = (
        df.groupby(GROUP_COLUMNS)[col]
        .shift(-1)
    )


# ============================================================
# TRANSITION FEATURES
# ============================================================

df["api_changed_prev"] = (
    df["normalized_api_path"]
    !=
    df["prev_normalized_api_path"]
).astype(int)

df["api_changed_next"] = (
    df["normalized_api_path"]
    !=
    df["next_normalized_api_path"]
).astype(int)


df["handler_changed_prev"] = (
    df["handler"]
    !=
    df["prev_handler"]
).astype(int)


df["exception_transition_prev"] = (
    (
        df["exception_flag"] == 1
    )
    &
    (
        pd.to_numeric(
            df["prev_exception_flag"],
            errors="coerce"
        ).fillna(0) == 0
    )
).astype(int)


df["error_transition_prev"] = (
    (
        df["error_flag"] == 1
    )
    &
    (
        pd.to_numeric(
            df["prev_error_flag"],
            errors="coerce"
        ).fillna(0) == 0
    )
).astype(int)


# ============================================================
# ROLLING TEMPORAL DENSITY
# ============================================================

print("\nCalculating local event densities...")


def rolling_features(group):

    times = group["time_seconds"].to_numpy()

    errors = group["error_flag"].to_numpy()

    exceptions = group["exception_flag"].to_numpy()

    validations = group["validation_flag"].to_numpy()

    n = len(group)

    error_density = np.zeros(n)

    exception_density = np.zeros(n)

    validation_density = np.zeros(n)

    local_count = np.zeros(n)

    local_span = np.zeros(n)

    left = 0
    right = 0

    # 20-event local neighborhood
    window = PREV_EVENTS + NEXT_EVENTS + 1

    for i in range(n):

        start = max(
            0,
            i - PREV_EVENTS
        )

        end = min(
            n,
            i + NEXT_EVENTS + 1
        )

        local_times = times[start:end]

        error_density[i] = (
            errors[start:end].mean()
            if end > start
            else 0
        )

        exception_density[i] = (
            exceptions[start:end].mean()
            if end > start
            else 0
        )

        validation_density[i] = (
            validations[start:end].mean()
            if end > start
            else 0
        )

        local_count[i] = end - start

        if end - start > 1:

            local_span[i] = (
                local_times.max()
                -
                local_times.min()
            )

    result = group.copy()

    result["local_error_density"] = (
        error_density
    )

    result["local_exception_density"] = (
        exception_density
    )

    result["local_validation_density"] = (
        validation_density
    )

    result["local_event_count"] = (
        local_count
    )

    result["local_time_span"] = (
        local_span
    )

    return result


# Applying group-by-group keeps the temporal context
# isolated to each run/test/service.

groups = []

group_count = (
    df.groupby(GROUP_COLUMNS)
    .ngroups
)

print(
    "Temporal groups:",
    group_count
)

processed = 0

for _, group in df.groupby(
    GROUP_COLUMNS,
    sort=False
):

    groups.append(
        rolling_features(group)
    )

    processed += 1

    if processed % 50 == 0:

        print(
            f"  processed {processed}/"
            f"{group_count} groups"
        )


df = pd.concat(
    groups,
    ignore_index=True
)


# ============================================================
# SERVICE / API CATEGORY
# ============================================================

def api_category(path):

    p = str(path).lower()

    if "refresh_token" in p:
        return "REFRESH_TOKEN"

    if "/token" in p:
        return "TOKEN"

    if "/client" in p:
        return "CLIENT"

    if "/user" in p:
        return "USER"

    if "/service" in p:
        return "SERVICE"

    if "/code" in p:
        return "CODE"

    return "OTHER"


df["api_category"] = (
    df["normalized_api_path"]
    .map(api_category)
)


# ============================================================
# LOCAL TRANSITION COUNTS
# ============================================================

print("\nCalculating local transition statistics...")


df["prev_status_error"] = (
    pd.to_numeric(
        df["prev_status_code"],
        errors="coerce"
    )
    .fillna(0)
    .ge(400)
    .astype(int)
)


df["next_status_error"] = (
    pd.to_numeric(
        df["next_status_code"],
        errors="coerce"
    )
    .fillna(0)
    .ge(400)
    .astype(int)
)


df["status_error_transition"] = (
    (
        df["status_code"] >= 400
    )
    &
    (
        df["prev_status_error"] == 0
    )
).astype(int)


# ============================================================
# SELECT OUTPUT COLUMNS
# ============================================================

output_columns = [

    # Metadata
    "run_id",
    "test_type",
    "service",
    "timestamp",

    # Current event
    "normalized_api_path",
    "api_category",
    "http_method",
    "status_code",
    "log_level",
    "handler",
    "exception_type",
    "error_code",

    # Current semantic features
    "error_flag",
    "exception_flag",
    "authentication_success",
    "authentication_failure",
    "validation_flag",

    # Path features
    "path_depth",
    "path_has_uuid",
    "path_has_none",
    "path_has_invalid_client",
    "path_has_invalid_service",
    "path_has_AAAAAA",

    # Temporal
    "delta_prev",
    "delta_next",

    # Previous event
    "prev_normalized_api_path",
    "prev_service",
    "prev_http_method",
    "prev_status_code",
    "prev_handler",
    "prev_exception_type",
    "prev_error_code",
    "prev_error_flag",
    "prev_exception_flag",
    "prev_validation_flag",

    # Next event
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

    # Transitions
    "api_changed_prev",
    "api_changed_next",
    "handler_changed_prev",
    "exception_transition_prev",
    "error_transition_prev",
    "status_error_transition",

    # Local context
    "local_error_density",
    "local_exception_density",
    "local_validation_density",
    "local_event_count",
    "local_time_span",

    # Target
    "label",
]


# Keep only columns that exist
output_columns = [
    c for c in output_columns
    if c in df.columns
]

result = df[output_columns].copy()


# ============================================================
# CLEAN MISSING CATEGORICAL VALUES
# ============================================================

categorical_columns = [

    "normalized_api_path",
    "api_category",
    "http_method",
    "log_level",
    "handler",
    "exception_type",
    "error_code",

    "prev_normalized_api_path",
    "prev_service",
    "prev_http_method",
    "prev_handler",
    "prev_exception_type",
    "prev_error_code",

    "next_normalized_api_path",
    "next_service",
    "next_http_method",
    "next_handler",
    "next_exception_type",
    "next_error_code",
]


for col in categorical_columns:

    if col in result.columns:

        result[col] = (
            result[col]
            .fillna("")
            .astype(str)
        )


# ============================================================
# SAVE
# ============================================================

print("\n" + "=" * 80)
print("SAVING TEMPORAL INTERACTIONS")
print("=" * 80)

result.to_csv(
    OUTPUT,
    index=False
)

print(
    "\nSaved:",
    OUTPUT
)

print(
    "Rows:",
    f"{len(result):,}"
)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("TEMPORAL INTERACTION SUMMARY")
print("=" * 80)


print(
    "\nRows:",
    f"{len(result):,}"
)


print(
    "Columns:",
    len(result.columns)
)


print(
    "\nRuns:",
    result["run_id"].nunique()
)


print(
    "Tests:",
    result["test_type"].nunique()
)


print(
    "Services:",
    result["service"].nunique()
)


print("\nLabels:")

print(
    result["label"]
    .value_counts()
    .sort_index()
)


print("\nTemporal feature statistics:")

temporal_summary = result[
    [
        "delta_prev",
        "delta_next",
        "local_error_density",
        "local_exception_density",
        "local_validation_density",
        "local_event_count",
        "local_time_span",
    ]
].describe()

print(
    temporal_summary
)


# ============================================================
# CHECK FOR DATA LEAKAGE
# ============================================================

print("\n" + "=" * 80)
print("DATA LEAKAGE CHECK")
print("=" * 80)

print(
    "\nThe following columns are metadata and MUST NOT be"
    " model features:"
)

print(
    "  run_id"
)

print(
    "  test_type"
)

print(
    "label"
)


# ============================================================
# DONE
# ============================================================

print("\n" + "=" * 80)
print("TEMPORAL INTERACTION BUILD COMPLETE")
print("=" * 80)