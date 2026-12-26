import os
import numpy as np
import pandas as pd
from collections import Counter

# ============================================================
# CONFIG
# ============================================================

INPUT_FILE = "lo2_causal_final.csv"
OUTPUT_FILE = "lo2_causal_sequences_overlap.npz"

SEQ_LEN = 32
STRIDE = 8

TRAIN_RUNS = {
    "oauth2_logs_LO2_run_1738747253",
    "oauth2_logs_LO2_run_1739386801",
    "oauth2_logs_LO2_run_1739349884",
}

TEST_RUNS = {
    "oauth2_logs_LO2_run_1738661358",
    "oauth2_logs_LO2_run_1739376001",
}

# Same causal feature set used by the previous TCN
FEATURE_COLUMNS = [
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

GROUP_COLUMNS = [
    "run_id",
    "test_type",
    "service",
]


# ============================================================
# LOAD
# ============================================================

print("=" * 70)
print("BUILDING OVERLAPPING CAUSAL SEQUENCES")
print("=" * 70)

print(f"\nLoading: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE)

print(f"Rows loaded: {len(df):,}")
print(f"Columns: {len(df)}")

# ------------------------------------------------------------
# Make sure timestamp is sorted correctly
# ------------------------------------------------------------

if "timestamp" in df.columns:
    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce"
    )

# Numeric conversion
for col in FEATURE_COLUMNS:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

df["label"] = pd.to_numeric(
    df["label"],
    errors="coerce"
).fillna(0).astype(np.int8)

# Keep only the five pilot runs
df = df[
    df["run_id"].isin(TRAIN_RUNS | TEST_RUNS)
].copy()

print(f"Rows after run filtering: {len(df):,}")

# ============================================================
# BUILD SEQUENCES
# ============================================================

X_train = []
y_train = []

X_test = []
y_test = []

train_group_count = 0
test_group_count = 0

train_sequence_count = 0
test_sequence_count = 0

print("\nBuilding sequences...")
print(f"Sequence length : {SEQ_LEN}")
print(f"Stride          : {STRIDE}")

for group_key, group in df.groupby(
    GROUP_COLUMNS,
    sort=False
):

    run_id, test_type, service = group_key

    # --------------------------------------------------------
    # Sort events chronologically
    # --------------------------------------------------------

    if "timestamp" in group.columns:
        group = group.sort_values(
            "timestamp",
            kind="stable"
        )

    group = group.reset_index(drop=True)

    # --------------------------------------------------------
    # IMPORTANT:
    # Every group corresponds to one run + test + service.
    # Therefore windows cannot cross test executions.
    # --------------------------------------------------------

    features = group[FEATURE_COLUMNS].to_numpy(
        dtype=np.float32
    )

    labels = group["label"].to_numpy(
        dtype=np.int8
    )

    n = len(group)

    if n < SEQ_LEN:
        continue

    # --------------------------------------------------------
    # Determine split
    # --------------------------------------------------------

    if run_id in TRAIN_RUNS:
        destination_X = X_train
        destination_y = y_train
        train_group_count += 1

    elif run_id in TEST_RUNS:
        destination_X = X_test
        destination_y = y_test
        test_group_count += 1

    else:
        continue

    # --------------------------------------------------------
    # OVERLAPPING WINDOWS
    #
    # Example:
    # 0:32
    # 8:40
    # 16:48
    # 24:56
    # ...
    # --------------------------------------------------------

    for start in range(
        0,
        n - SEQ_LEN + 1,
        STRIDE
    ):

        end = start + SEQ_LEN

        seq = features[start:end]

        # ----------------------------------------------------
        # Label semantics:
        #
        # The LO2 label belongs to the test execution.
        # Every sequence entirely inside that execution
        # receives that execution's label.
        #
        # Since the group is run + test + service, no window
        # crosses into another test.
        # ----------------------------------------------------

        seq_label = int(labels[start:end].max())

        destination_X.append(seq)
        destination_y.append(seq_label)

        if run_id in TRAIN_RUNS:
            train_sequence_count += 1
        else:
            test_sequence_count += 1


# ============================================================
# CONVERT TO NUMPY
# ============================================================

print("\nConverting to NumPy arrays...")

X_train = np.asarray(
    X_train,
    dtype=np.float32
)

y_train = np.asarray(
    y_train,
    dtype=np.int8
)

X_test = np.asarray(
    X_test,
    dtype=np.float32
)

y_test = np.asarray(
    y_test,
    dtype=np.int8
)


# ============================================================
# VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("SEQUENCE DATASET SUMMARY")
print("=" * 70)

print(f"\nX_train shape: {X_train.shape}")
print(f"y_train shape: {y_train.shape}")

print(f"X_test shape : {X_test.shape}")
print(f"y_test shape : {y_test.shape}")

print("\nTraining labels:")
print(
    Counter(y_train.tolist())
)

print("\nTest labels:")
print(
    Counter(y_test.tolist())
)

normal_train = np.sum(y_train == 0)
anomaly_train = np.sum(y_train == 1)

normal_test = np.sum(y_test == 0)
anomaly_test = np.sum(y_test == 1)

print("\nTraining:")
print(f"  Normal  : {normal_train:,}")
print(f"  Anomaly : {anomaly_train:,}")

print("\nTest:")
print(f"  Normal  : {normal_test:,}")
print(f"  Anomaly : {anomaly_test:,}")


# ============================================================
# SAVE
# ============================================================

np.savez_compressed(
    OUTPUT_FILE,
    X_train=X_train,
    y_train=y_train,
    X_test=X_test,
    y_test=y_test,
    feature_names=np.asarray(FEATURE_COLUMNS),
)

print("\n" + "=" * 70)
print("SAVED")
print("=" * 70)

print(f"\nOutput: {OUTPUT_FILE}")

print("\nDone.")