import pandas as pd
import numpy as np

INPUT = "lo2_interactions_sample.csv"

print("=" * 80)
print("LO2 PER-TEST-TYPE ANOMALY DIAGNOSTIC")
print("=" * 80)


# ============================================================
# LOAD
# ============================================================

df = pd.read_csv(INPUT)

print("\nRows:", len(df))
print("Runs:", df["run_id"].nunique())
print("Test types:", df["test_type"].nunique())


# ============================================================
# BASIC CLEANING
# ============================================================

numeric_features = [
    "status_is_error",
    "exception_flag",
    "authentication_success",
    "authentication_failure",
    "validation",
    "error_log",
    "path_anomaly",
    "path_has_uuid",
    "path_depth",
    "status_code",
]

for c in numeric_features:
    df[c] = pd.to_numeric(
        df[c],
        errors="coerce"
    ).fillna(0)


# ============================================================
# TEST-TYPE SUMMARY
# ============================================================

print("\n")
print("=" * 80)
print("TEST-TYPE SUMMARY")
print("=" * 80)


summary = (
    df.groupby(
        "test_type"
    )
    .agg(
        interactions=("label", "size"),
        normal=("label", lambda x: (x == 0).sum()),
        anomaly=("label", lambda x: (x == 1).sum()),

        status_error_rate=(
            "status_is_error",
            "mean"
        ),

        exception_rate=(
            "exception_flag",
            "mean"
        ),

        authentication_failure_rate=(
            "authentication_failure",
            "mean"
        ),

        error_log_rate=(
            "error_log",
            "mean"
        ),

        path_anomaly_rate=(
            "path_anomaly",
            "mean"
        ),

        uuid_rate=(
            "path_has_uuid",
            "mean"
        ),

        validation_rate=(
            "validation",
            "mean"
        ),

        mean_event_density=(
            "event_density",
            "mean"
        ),

        mean_local_event_count=(
            "local_event_count",
            "mean"
        ),
    )
    .reset_index()
)


summary["anomaly_fraction"] = (
    summary["anomaly"]
    / summary["interactions"]
)


print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ============================================================
# NORMAL BASELINE
# ============================================================

normal_df = df[
    df["label"] == 0
].copy()


print("\n")
print("=" * 80)
print("NORMAL BASELINE")
print("=" * 80)


normal_baseline = (
    normal_df[numeric_features]
    .mean()
)


print(
    normal_baseline.to_string(
        float_format=lambda x: f"{x:.6f}"
    )
)


# ============================================================
# ANOMALY TESTS ONLY
# ============================================================

anomaly_df = df[
    df["label"] == 1
].copy()


# ============================================================
# DIFFERENCE FROM NORMAL BASELINE
# ============================================================

test_stats = (
    anomaly_df
    .groupby("test_type")
    [numeric_features]
    .mean()
)


difference = (
    test_stats
    - normal_baseline
)


print("\n")
print("=" * 80)
print("DIFFERENCE FROM NORMAL BASELINE")
print("=" * 80)

print(
    difference.to_string(
        float_format=lambda x: f"{x:.6f}"
    )
)


# ============================================================
# STANDARDIZED DIFFERENCE
# ============================================================

normal_std = (
    normal_df[numeric_features]
    .std()
    .replace(0, np.nan)
)


z_difference = (
    difference
    / normal_std
)


print("\n")
print("=" * 80)
print("STANDARDIZED DIFFERENCE (Z-SCORE)")
print("=" * 80)

print(
    z_difference.to_string(
        float_format=lambda x: f"{x:.3f}"
    )
)


# ============================================================
# MOST DIFFERENT FEATURES PER TEST
# ============================================================

print("\n")
print("=" * 80)
print("MOST DISTINCTIVE FEATURES PER ANOMALY TEST")
print("=" * 80)


for test_type in z_difference.index:

    row = (
        z_difference
        .loc[test_type]
        .abs()
        .sort_values(
            ascending=False
        )
    )

    print("\n" + "-" * 80)
    print(test_type)

    for feature in row.head(5).index:

        raw_diff = difference.loc[
            test_type,
            feature
        ]

        z = z_difference.loc[
            test_type,
            feature
        ]

        print(
            f"  {feature:30s} "
            f"diff={raw_diff:+.6f} "
            f"z={z:+.3f}"
        )


# ============================================================
# ERROR CODE DISTRIBUTION
# ============================================================

print("\n")
print("=" * 80)
print("TOP ERROR CODES BY ANOMALY TEST")
print("=" * 80)


error_counts = (
    anomaly_df[
        anomaly_df["error_code"] != ""
    ]
    .groupby(
        ["test_type", "error_code"]
    )
    .size()
    .reset_index(
        name="count"
    )
)


for test_type in sorted(
    error_counts["test_type"].unique()
):

    temp = error_counts[
        error_counts["test_type"]
        == test_type
    ]

    temp = temp.sort_values(
        "count",
        ascending=False
    ).head(10)

    print("\n" + test_type)

    if len(temp) == 0:
        print("  No error codes")
    else:
        for _, row in temp.iterrows():
            print(
                f"  {row['error_code']:20s}"
                f" {int(row['count'])}"
            )


# ============================================================
# EXCEPTION DISTRIBUTION
# ============================================================

print("\n")
print("=" * 80)
print("TOP EXCEPTIONS BY ANOMALY TEST")
print("=" * 80)


exception_counts = (
    anomaly_df[
        anomaly_df["exception_type"] != ""
    ]
    .groupby(
        [
            "test_type",
            "exception_type"
        ]
    )
    .size()
    .reset_index(
        name="count"
    )
)


for test_type in sorted(
    exception_counts["test_type"].unique()
):

    temp = exception_counts[
        exception_counts["test_type"]
        == test_type
    ]

    temp = temp.sort_values(
        "count",
        ascending=False
    ).head(10)

    print("\n" + test_type)

    if len(temp) == 0:
        print("  No exceptions")
    else:
        for _, row in temp.iterrows():
            print(
                f"  {row['exception_type']:45s}"
                f" {int(row['count'])}"
            )


# ============================================================
# API CATEGORY DISTRIBUTION
# ============================================================

print("\n")
print("=" * 80)
print("API CATEGORY DISTRIBUTION BY TEST")
print("=" * 80)


api_distribution = pd.crosstab(
    df["test_type"],
    df["api_category"],
    normalize="index"
)


print(
    api_distribution.to_string(
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# SAVE SUMMARY
# ============================================================

summary.to_csv(
    "lo2_per_test_summary.csv",
    index=False
)

difference.reset_index().to_csv(
    "lo2_per_test_difference.csv",
    index=False
)

z_difference.reset_index().to_csv(
    "lo2_per_test_zscores.csv",
    index=False
)


print("\n")
print("=" * 80)
print("FILES SAVED")
print("=" * 80)

print(
    "lo2_per_test_summary.csv"
)

print(
    "lo2_per_test_difference.csv"
)

print(
    "lo2_per_test_zscores.csv"
)


print("\n")
print("=" * 80)
print("PER-TEST DIAGNOSTIC COMPLETE")
print("=" * 80)