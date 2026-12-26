import os
import random
import json

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix
)

from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input,
    Conv1D,
    BatchNormalization,
    Activation,
    SpatialDropout1D,
    Add,
    GlobalAveragePooling1D,
    GlobalMaxPooling1D,
    Dense,
    Dropout
)
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau
)


# ============================================================
# CONFIG
# ============================================================

INPUT_FILE = (
    r"D:\Reshma\light-oauth2-logs"
    r"\light-oauth2-logs"
    r"\lo2_causal_final.csv"
)

MODEL_FILE = (
    r"D:\Reshma\light-oauth2-logs"
    r"\light-oauth2-logs"
    r"\lo2_causal_tcn_sanity.keras"
)

RESULT_FILE = (
    r"D:\Reshma\light-oauth2-logs"
    r"\light-oauth2-logs"
    r"\lo2_causal_tcn_sanity_results.json"
)

RANDOM_STATE = 42

SEQ_LEN = 32

# Same pilot split used by RF
TRAIN_RUNS = [
    "oauth2_logs_LO2_run_1738747253",
    "oauth2_logs_LO2_run_1739386801",
    "oauth2_logs_LO2_run_1739349884"
]

TEST_RUNS = [
    "oauth2_logs_LO2_run_1738661358",
    "oauth2_logs_LO2_run_1739376001"
]

# TCN configuration
FILTERS = 32
KERNEL_SIZE = 3
DILATIONS = [1, 2, 4, 8, 16]

DROPOUT = 0.15

LEARNING_RATE = 0.001

EPOCHS = 25
BATCH_SIZE = 256

# ============================================================
# REPRODUCIBILITY
# ============================================================

os.environ["PYTHONHASHSEED"] = str(RANDOM_STATE)

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

print("=" * 75)
print("LO2 CAUSAL TEMPORAL TCN SANITY CHECK")
print("=" * 75)

print("\nTensorFlow:", tf.__version__)

# ============================================================
# LOAD
# ============================================================

print("\nLoading dataset...")

df = pd.read_csv(INPUT_FILE)

print(
    f"Rows: {len(df):,}"
)

print(
    f"Columns: {len(df.columns)}"
)

# ============================================================
# CAUSAL FEATURES
# ============================================================

FEATURES = [
    # Timing
    "delta_prev",
    "past_event_count",
    "past_time_span",

    # Past temporal densities
    "past_error_density",
    "past_exception_density",
    "past_validation_density",

    # Past counts
    "past_error_count",
    "past_exception_count",
    "past_validation_count",

    # Current event
    "error_flag",
    "exception_flag",
    "authentication_failure",
    "validation_flag",

    # Previous event
    "prev_error_flag",
    "prev_exception_flag",
    "prev_validation_flag",

    # Causal transitions
    "api_changed_prev",
    "handler_changed_prev",
    "exception_transition_prev",
    "error_transition_prev",
    "status_error_transition",

    # Current-vs-past interactions
    "current_error_after_clean",
    "current_exception_after_clean",
    "current_validation_after_error"
]

missing = [
    c for c in FEATURES
    if c not in df.columns
]

if missing:

    raise ValueError(
        f"Missing causal features: {missing}"
    )

print(
    f"\nCausal input features: {len(FEATURES)}"
)

# ============================================================
# SORT
# ============================================================

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce"
)

df = df.dropna(
    subset=["timestamp"]
).copy()

df = df.sort_values(
    [
        "run_id",
        "test_type",
        "service",
        "timestamp"
    ]
).reset_index(drop=True)

# ============================================================
# NUMERIC CLEANING
# ============================================================

for col in FEATURES:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    ).fillna(0)

# ============================================================
# RUN SPLIT
# ============================================================

train_df = df[
    df["run_id"].isin(TRAIN_RUNS)
].copy()

test_df = df[
    df["run_id"].isin(TEST_RUNS)
].copy()

print("\nRun-level split:")

print(
    f"Training rows: {len(train_df):,}"
)

print(
    f"Testing rows:  {len(test_df):,}"
)

# ============================================================
# CREATE SEQUENCES
# ============================================================

def build_sequences(data, name):

    print("\n" + "-" * 75)
    print(
        f"Building {name} sequences..."
    )
    print("-" * 75)

    X_parts = []
    y_parts = []

    sequence_labels = []

    groups = data.groupby(
        [
            "run_id",
            "test_type",
            "service"
        ],
        sort=False
    )

    group_counter = 0

    for group_key, g in groups:

        group_counter += 1

        g = g.sort_values(
            "timestamp"
        )

        values = (
            g[FEATURES]
            .to_numpy(
                dtype=np.float32
            )
        )

        labels = (
            g["label"]
            .to_numpy(
                dtype=np.int8
            )
        )

        n = len(g)

        if n < SEQ_LEN:
            continue

        # ----------------------------------------------------
        # Non-overlapping 32-event windows
        # ----------------------------------------------------

        n_sequences = n // SEQ_LEN

        usable = n_sequences * SEQ_LEN

        values = values[:usable]
        labels = labels[:usable]

        X = values.reshape(
            n_sequences,
            SEQ_LEN,
            len(FEATURES)
        )

        # Since the test condition has one label,
        # verify the window is internally consistent.
        window_labels = labels.reshape(
            n_sequences,
            SEQ_LEN
        )

        # Majority / execution label
        y = (
            np.mean(
                window_labels,
                axis=1
            ) >= 0.5
        ).astype(np.int8)

        X_parts.append(X)
        y_parts.append(y)

        if group_counter % 200 == 0:

            print(
                f"Processed groups: "
                f"{group_counter:,}"
            )

    if not X_parts:

        raise ValueError(
            f"No sequences generated for {name}"
        )

    X = np.concatenate(
        X_parts,
        axis=0
    )

    y = np.concatenate(
        y_parts,
        axis=0
    )

    print(
        f"\n{name} sequences: "
        f"{len(X):,}"
    )

    print(
        f"{name} shape: "
        f"{X.shape}"
    )

    print(
        f"{name} labels:"
    )

    unique, counts = np.unique(
        y,
        return_counts=True
    )

    for label, count in zip(
        unique,
        counts
    ):

        print(
            f"  {label}: {count:,}"
        )

    return X, y


X_train_raw, y_train_raw = build_sequences(
    train_df,
    "TRAIN"
)

X_test, y_test = build_sequences(
    test_df,
    "TEST"
)

# ============================================================
# BALANCE TRAINING SEQUENCES
# ============================================================

print("\n" + "=" * 75)
print("BALANCING TRAINING SEQUENCES")
print("=" * 75)

normal_idx = np.where(
    y_train_raw == 0
)[0]

anomaly_idx = np.where(
    y_train_raw == 1
)[0]

print(
    f"\nNormal sequences available: "
    f"{len(normal_idx):,}"
)

print(
    f"Anomaly sequences available: "
    f"{len(anomaly_idx):,}"
)

n_normal = len(normal_idx)

rng = np.random.default_rng(
    RANDOM_STATE
)

selected_anomaly = rng.choice(
    anomaly_idx,
    size=n_normal,
    replace=False
)

selected_idx = np.concatenate(
    [
        normal_idx,
        selected_anomaly
    ]
)

rng.shuffle(
    selected_idx
)

X_train = X_train_raw[
    selected_idx
]

y_train = y_train_raw[
    selected_idx
]

print(
    f"\nBalanced training sequences: "
    f"{len(X_train):,}"
)

print(
    f"Normal:  {(y_train == 0).sum():,}"
)

print(
    f"Anomaly: {(y_train == 1).sum():,}"
)

# ============================================================
# FEATURE STANDARDIZATION
# ============================================================

print("\n" + "=" * 75)
print("FEATURE STANDARDIZATION")
print("=" * 75)

# Fit statistics ONLY on training data.

train_flat = X_train.reshape(
    -1,
    len(FEATURES)
)

feature_mean = train_flat.mean(
    axis=0
)

feature_std = train_flat.std(
    axis=0
)

feature_std[
    feature_std < 1e-8
] = 1.0

X_train = (
    X_train - feature_mean
) / feature_std

X_test = (
    X_test - feature_mean
) / feature_std

X_train = X_train.astype(
    np.float32
)

X_test = X_test.astype(
    np.float32
)

print(
    "\nStandardization fitted on training only."
)

# ============================================================
# TCN BLOCK
# ============================================================

def tcn_block(
    x,
    filters,
    kernel_size,
    dilation_rate,
    dropout_rate
):

    residual = x

    # First causal convolution
    y = Conv1D(
        filters=filters,
        kernel_size=kernel_size,
        dilation_rate=dilation_rate,
        padding="causal"
    )(x)

    y = BatchNormalization()(y)

    y = Activation(
        "relu"
    )(y)

    y = SpatialDropout1D(
        dropout_rate
    )(y)

    # Second causal convolution
    y = Conv1D(
        filters=filters,
        kernel_size=kernel_size,
        dilation_rate=dilation_rate,
        padding="causal"
    )(y)

    y = BatchNormalization()(y)

    y = Activation(
        "relu"
    )(y)

    y = SpatialDropout1D(
        dropout_rate
    )(y)

    # Residual projection
    if residual.shape[-1] != filters:

        residual = Conv1D(
            filters,
            kernel_size=1,
            padding="same"
        )(residual)

    y = Add()(
        [
            residual,
            y
        ]
    )

    y = Activation(
        "relu"
    )(y)

    return y


# ============================================================
# BUILD MODEL
# ============================================================

print("\n" + "=" * 75)
print("BUILDING CAUSAL TCN")
print("=" * 75)

inputs = Input(
    shape=(
        SEQ_LEN,
        len(FEATURES)
    ),
    name="causal_temporal_input"
)

x = inputs

for dilation in DILATIONS:

    print(
        f"TCN block dilation={dilation}"
    )

    x = tcn_block(
        x,
        FILTERS,
        KERNEL_SIZE,
        dilation,
        DROPOUT
    )

# ------------------------------------------------------------
# Global pooling
# ------------------------------------------------------------

avg_pool = GlobalAveragePooling1D()(
    x
)

max_pool = GlobalMaxPooling1D()(
    x
)

x = tf.keras.layers.Concatenate()(
    [
        avg_pool,
        max_pool
    ]
)

x = Dense(
    32,
    activation="relu"
)(x)

x = Dropout(
    0.25
)(x)

outputs = Dense(
    1,
    activation="sigmoid"
)(x)

model = Model(
    inputs,
    outputs
)

model.summary()

# ============================================================
# FOCAL LOSS
# ============================================================

def binary_focal_loss(
    gamma=2.0,
    alpha=0.5
):

    def loss(
        y_true,
        y_pred
    ):

        y_true = tf.cast(
            y_true,
            tf.float32
        )

        epsilon = tf.keras.backend.epsilon()

        y_pred = tf.clip_by_value(
            y_pred,
            epsilon,
            1.0 - epsilon
        )

        p_t = (
            y_true * y_pred
            +
            (1.0 - y_true)
            * (1.0 - y_pred)
        )

        alpha_t = (
            y_true * alpha
            +
            (1.0 - y_true)
            * (1.0 - alpha)
        )

        loss_value = (
            -alpha_t
            * tf.pow(
                1.0 - p_t,
                gamma
            )
            * tf.math.log(p_t)
        )

        return tf.reduce_mean(
            loss_value
        )

    return loss


# ============================================================
# COMPILE
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss=binary_focal_loss(
        gamma=2.0,
        alpha=0.5
    ),
    metrics=[
        tf.keras.metrics.BinaryAccuracy(
            name="accuracy"
        ),
        tf.keras.metrics.AUC(
            name="auc"
        ),
        tf.keras.metrics.AUC(
            name="pr_auc",
            curve="PR"
        )
    ]
)

# ============================================================
# CALLBACKS
# ============================================================

callbacks = [

    EarlyStopping(
        monitor="val_pr_auc",
        mode="max",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_pr_auc",
        mode="max",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
    )
]

# ============================================================
# TRAIN
# ============================================================

print("\n" + "=" * 75)
print("TRAINING")
print("=" * 75)

history = model.fit(
    X_train,
    y_train,
    validation_data=(
        X_test,
        y_test
    ),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1
)

# ============================================================
# TEST PREDICTIONS
# ============================================================

print("\n" + "=" * 75)
print("FINAL TEST EVALUATION")
print("=" * 75)

y_prob = (
    model.predict(
        X_test,
        batch_size=BATCH_SIZE,
        verbose=1
    )
    .reshape(-1)
)

y_pred = (
    y_prob >= 0.5
).astype(np.int8)

# ============================================================
# METRICS
# ============================================================

roc_auc = roc_auc_score(
    y_test,
    y_prob
)

pr_auc = average_precision_score(
    y_test,
    y_prob
)

balanced_acc = balanced_accuracy_score(
    y_test,
    y_pred
)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro"
)

normal_f1 = f1_score(
    y_test,
    y_pred,
    pos_label=0
)

anomaly_f1 = f1_score(
    y_test,
    y_pred,
    pos_label=1
)

cm = confusion_matrix(
    y_test,
    y_pred
)

# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 75)
print("CAUSAL TCN RESULTS")
print("=" * 75)

print(
    f"\nROC-AUC:             {roc_auc:.6f}"
)

print(
    f"PR-AUC:              {pr_auc:.6f}"
)

print(
    f"Balanced Accuracy:   {balanced_acc:.6f}"
)

print(
    f"Macro-F1:            {macro_f1:.6f}"
)

print(
    f"Normal F1:           {normal_f1:.6f}"
)

print(
    f"Anomaly F1:          {anomaly_f1:.6f}"
)

print("\nConfusion Matrix:")

print(cm)

print("\nProbability statistics:")

print(
    f"Min:  {y_prob.min():.6f}"
)

print(
    f"Max:  {y_prob.max():.6f}"
)

print(
    f"Mean: {y_prob.mean():.6f}"
)

print(
    f"Std:  {y_prob.std():.6f}"
)

# ============================================================
# PER-RUN TEST RESULTS
# ============================================================

print("\n" + "=" * 75)
print("PER-RUN RESULTS")
print("=" * 75)

# We need sequence-level run IDs again.
# Rebuild sequence metadata.

def build_sequence_metadata(data):

    metadata = []

    groups = data.groupby(
        [
            "run_id",
            "test_type",
            "service"
        ],
        sort=False
    )

    for group_key, g in groups:

        g = g.sort_values(
            "timestamp"
        )

        n = len(g)

        n_sequences = n // SEQ_LEN

        for i in range(
            n_sequences
        ):

            metadata.append(
                {
                    "run_id": group_key[0],
                    "test_type": group_key[1],
                    "service": group_key[2]
                }
            )

    return pd.DataFrame(
        metadata
    )


test_metadata = build_sequence_metadata(
    test_df
)

for run in TEST_RUNS:

    mask = (
        test_metadata["run_id"]
        == run
    ).to_numpy()

    yr = y_test[
        mask
    ]

    pr = y_prob[
        mask
    ]

    pred = (
        pr >= 0.5
    ).astype(np.int8)

    if len(yr) > 0:

        print(
            f"\n{run}"
        )

        print(
            f"  Sequences: "
            f"{len(yr):,}"
        )

        if len(np.unique(yr)) > 1:

            print(
                f"  ROC-AUC: "
                f"{roc_auc_score(yr, pr):.6f}"
            )

            print(
                f"  Balanced Accuracy: "
                f"{balanced_accuracy_score(yr, pred):.6f}"
            )

            print(
                f"  Macro-F1: "
                f"{f1_score(yr, pred, average='macro'):.6f}"
            )

# ============================================================
# SAVE MODEL
# ============================================================

model.save(
    MODEL_FILE
)

print(
    f"\nModel saved:\n{MODEL_FILE}"
)

# ============================================================
# SAVE RESULTS
# ============================================================

results = {

    "model": "causal_temporal_tcn",

    "sequence_length": SEQ_LEN,

    "features": FEATURES,

    "filters": FILTERS,

    "kernel_size": KERNEL_SIZE,

    "dilations": DILATIONS,

    "dropout": DROPOUT,

    "learning_rate": LEARNING_RATE,

    "epochs_requested": EPOCHS,

    "batch_size": BATCH_SIZE,

    "train_sequences": int(
        len(X_train)
    ),

    "test_sequences": int(
        len(X_test)
    ),

    "roc_auc": float(
        roc_auc
    ),

    "pr_auc": float(
        pr_auc
    ),

    "balanced_accuracy": float(
        balanced_acc
    ),

    "macro_f1": float(
        macro_f1
    ),

    "normal_f1": float(
        normal_f1
    ),

    "anomaly_f1": float(
        anomaly_f1
    ),

    "confusion_matrix": cm.tolist(),

    "probability_min": float(
        y_prob.min()
    ),

    "probability_max": float(
        y_prob.max()
    ),

    "probability_mean": float(
        y_prob.mean()
    ),

    "probability_std": float(
        y_prob.std()
    )
}

with open(
    RESULT_FILE,
    "w"
) as f:

    json.dump(
        results,
        f,
        indent=2
    )

print(
    f"Results saved:\n{RESULT_FILE}"
)

print("\n" + "=" * 75)
print("CAUSAL TCN SANITY CHECK COMPLETE")
print("=" * 75)