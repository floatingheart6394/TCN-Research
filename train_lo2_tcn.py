import os
import json
import gc
import random

# ============================================================
# CONFIGURATION
# ============================================================

DATASET = "lo2_sequences_L32_spark"
CV_SPLIT = "lo2_cv_split"

SEQUENCE_LENGTH = 32
VOCAB_SIZE = 23
EMBED_DIM = 32

BATCH_SIZE = 256
EPOCHS = 15
LEARNING_RATE = 1e-3

SEED = 42

# ------------------------------------------------------------
# FIRST EXPERIMENT
#
# bce = ordinary binary cross entropy
# csl = controlled cost-sensitive learning
# ------------------------------------------------------------

LOSS_TYPE = "csl"

# ------------------------------------------------------------
# RUN FOLD 1 ONLY FIRST
# ------------------------------------------------------------

TEST_FOLD = 1

# ------------------------------------------------------------
# CSL STRENGTH
#
# 0.0 = ordinary BCE
# 1.0 = full inverse-frequency weighting
#
# We DO NOT want full inverse-frequency weighting initially.
# ------------------------------------------------------------

CSL_STRENGTH = 0.25


# ============================================================
# REPRODUCIBILITY
# ============================================================

os.environ["PYTHONHASHSEED"] = str(SEED)

random.seed(SEED)

import numpy as np

np.random.seed(SEED)


# ============================================================
# TENSORFLOW
# ============================================================

import tensorflow as tf

tf.random.set_seed(SEED)

print("=" * 70)
print("LO2 TCN - CONTROLLED IMBALANCE TRAINING")
print("=" * 70)

print("\nTensorFlow:", tf.__version__)

print(
    "GPU devices:",
    tf.config.list_physical_devices("GPU")
)


# ============================================================
# PYARROW
# ============================================================

import pyarrow as pa
import pyarrow.parquet as pq


# ============================================================
# SKLEARN
# ============================================================

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix
)


# ============================================================
# 1. FIND PARQUET FILES
# ============================================================

def get_parquet_files(directory):

    files = []

    for root, dirs, filenames in os.walk(directory):

        for filename in filenames:

            if filename.lower().endswith(".parquet"):

                files.append(
                    os.path.join(
                        root,
                        filename
                    )
                )

    return sorted(files)


PARQUET_FILES = get_parquet_files(DATASET)

if not PARQUET_FILES:

    raise RuntimeError(
        f"No parquet files found in {DATASET}"
    )

print(
    "\nParquet files:",
    len(PARQUET_FILES)
)


# ============================================================
# 2. API VOCABULARY
# ============================================================

API_TO_ID = {

    "/oauth2/client": 0,
    "/oauth2/client/none": 1,
    "/oauth2/client/not_a_client_id": 2,
    "/oauth2/client/{clientId}": 3,
    "/oauth2/client/{id}": 4,

    "/oauth2/code": 5,

    "/oauth2/password/none": 6,
    "/oauth2/password/{id}": 7,
    "/oauth2/password/{userId}": 8,

    "/oauth2/refresh_token": 9,
    "/oauth2/refresh_token/AAAAAA": 10,
    "/oauth2/refresh_token/{id}": 11,
    "/oauth2/refresh_token/{refreshToken}": 12,

    "/oauth2/service": 13,
    "/oauth2/service/none": 14,
    "/oauth2/service/not_service_id": 15,
    "/oauth2/service/{id}": 16,
    "/oauth2/service/{serviceId}": 17,

    "/oauth2/token": 18,

    "/oauth2/user": 19,
    "/oauth2/user/none": 20,
    "/oauth2/user/{id}": 21,
    "/oauth2/user/{userId}": 22
}


if len(API_TO_ID) != VOCAB_SIZE:

    raise RuntimeError(
        "API vocabulary size mismatch."
    )


# ============================================================
# 3. READ CV ASSIGNMENTS
# ============================================================

print("\nReading run-level CV split...")

cv_files = get_parquet_files(CV_SPLIT)

if not cv_files:

    raise RuntimeError(
        f"No parquet files found in {CV_SPLIT}"
    )


cv_tables = []

for path in cv_files:

    table = pq.read_table(
        path,
        columns=[
            "run_id",
            "split",
            "fold"
        ]
    )

    cv_tables.append(table)


cv_table = pa.concat_tables(
    cv_tables
)

cv_rows = cv_table.to_pylist()

RUN_ASSIGNMENTS = {}

for row in cv_rows:

    RUN_ASSIGNMENTS[
        row["run_id"]
    ] = (
        row["split"],
        int(row["fold"])
    )


print(
    "Run assignments:",
    len(RUN_ASSIGNMENTS)
)


# ============================================================
# 4. STREAM SEQUENCES
# ============================================================

def stream_sequences():

    columns = [
        "run_id",
        "sequence_paths",
        "sequence_label"
    ]

    for parquet_path in PARQUET_FILES:

        parquet_file = pq.ParquetFile(
            parquet_path
        )

        for batch in parquet_file.iter_batches(
            batch_size=4096,
            columns=columns
        ):

            table = pa.Table.from_batches(
                [batch]
            )

            rows = table.to_pylist()

            for row in rows:

                run_id = row["run_id"]

                if run_id is None:
                    continue

                if run_id not in RUN_ASSIGNMENTS:
                    continue

                yield row


# ============================================================
# 5. SELECT ROW FOR FOLD
# ============================================================

def belongs_to_fold(
    run_id,
    fold,
    mode
):

    split, assigned_fold = (
        RUN_ASSIGNMENTS[run_id]
    )

    if mode == "train":

        return (
            split == "development"
            and
            assigned_fold != fold
        )

    if mode == "validation":

        return (
            split == "development"
            and
            assigned_fold == fold
        )

    return False


# ============================================================
# 6. COUNT DATA
# ============================================================

def count_samples(
    fold,
    mode
):

    total = 0
    normal = 0
    anomaly = 0

    for row in stream_sequences():

        run_id = row["run_id"]

        if not belongs_to_fold(
            run_id,
            fold,
            mode
        ):
            continue

        label = int(
            row["sequence_label"]
        )

        total += 1

        if label == 0:

            normal += 1

        else:

            anomaly += 1

    return (
        total,
        normal,
        anomaly
    )


# ============================================================
# 7. BATCH GENERATOR
# ============================================================

def batch_generator(
    fold,
    mode
):

    X = []
    y = []

    for row in stream_sequences():

        run_id = row["run_id"]

        if not belongs_to_fold(
            run_id,
            fold,
            mode
        ):
            continue

        paths = row["sequence_paths"]

        label = int(
            row["sequence_label"]
        )

        sequence = []

        for path in paths:

            if path not in API_TO_ID:

                raise RuntimeError(
                    f"Unknown API path: {path}"
                )

            sequence.append(
                API_TO_ID[path]
            )

        if len(sequence) != SEQUENCE_LENGTH:

            raise RuntimeError(
                f"Invalid sequence length: "
                f"{len(sequence)}"
            )

        X.append(sequence)

        y.append(label)

        if len(X) >= BATCH_SIZE:

            yield (
                np.asarray(
                    X,
                    dtype=np.int32
                ),
                np.asarray(
                    y,
                    dtype=np.float32
                )
            )

            X = []
            y = []

    if X:

        yield (
            np.asarray(
                X,
                dtype=np.int32
            ),
            np.asarray(
                y,
                dtype=np.float32
            )
        )


# ============================================================
# 8. TF.DATA
# ============================================================

def create_dataset(
    fold,
    mode
):

    signature = (

        tf.TensorSpec(
            shape=(
                None,
                SEQUENCE_LENGTH
            ),
            dtype=tf.int32
        ),

        tf.TensorSpec(
            shape=(None,),
            dtype=tf.float32
        )
    )

    dataset = tf.data.Dataset.from_generator(

        lambda: batch_generator(
            fold,
            mode
        ),

        output_signature=signature
    )

    return dataset.prefetch(1)


# ============================================================
# 9. TCN RESIDUAL BLOCK
# ============================================================

from tensorflow.keras import layers


class ResidualTCNBlock(
    layers.Layer
):

    def __init__(
        self,
        filters,
        kernel_size,
        dilation_rate,
        dropout_rate=0.2
    ):

        super().__init__()

        self.filters = filters

        self.conv1 = layers.Conv1D(
            filters=filters,
            kernel_size=kernel_size,
            padding="causal",
            dilation_rate=dilation_rate
        )

        self.norm1 = layers.LayerNormalization()

        self.dropout1 = layers.Dropout(
            dropout_rate
        )

        self.conv2 = layers.Conv1D(
            filters=filters,
            kernel_size=kernel_size,
            padding="causal",
            dilation_rate=dilation_rate
        )

        self.norm2 = layers.LayerNormalization()

        self.dropout2 = layers.Dropout(
            dropout_rate
        )

        self.activation = layers.ReLU()

        self.projection = None


    def build(
        self,
        input_shape
    ):

        if input_shape[-1] != self.filters:

            self.projection = layers.Conv1D(
                filters=self.filters,
                kernel_size=1,
                padding="same"
            )

        super().build(
            input_shape
        )


    def call(
        self,
        inputs,
        training=False
    ):

        residual = inputs

        x = self.conv1(inputs)

        x = self.norm1(x)

        x = self.activation(x)

        x = self.dropout1(
            x,
            training=training
        )

        x = self.conv2(x)

        x = self.norm2(x)

        x = self.activation(x)

        x = self.dropout2(
            x,
            training=training
        )

        if self.projection is not None:

            residual = self.projection(
                residual
            )

        return self.activation(
            x + residual
        )


# ============================================================
# 10. BUILD TCN
# ============================================================

def build_tcn():

    inputs = layers.Input(
        shape=(SEQUENCE_LENGTH,),
        dtype=tf.int32,
        name="api_sequence"
    )

    x = layers.Embedding(
        input_dim=VOCAB_SIZE,
        output_dim=EMBED_DIM,
        name="api_embedding"
    )(inputs)

    for dilation in [1, 2, 4, 8]:

        x = ResidualTCNBlock(
            filters=64,
            kernel_size=3,
            dilation_rate=dilation,
            dropout_rate=0.2
        )(x)

    x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dense(
        64,
        activation="relu"
    )(x)

    x = layers.Dropout(
        0.3
    )(x)

    outputs = layers.Dense(
        1,
        activation="sigmoid",
        name="anomaly_probability"
    )(x)

    return tf.keras.Model(
        inputs,
        outputs,
        name="LO2_TCN"
    )


# ============================================================
# 11. CONTROLLED CSL LOSS
# ============================================================

def make_csl_loss(
    train_normal,
    train_anomaly
):

    total = (
        train_normal +
        train_anomaly
    )

    # Standard balanced inverse-frequency weights.

    full_normal_weight = (
        total /
        (2.0 * train_normal)
    )

    full_anomaly_weight = (
        total /
        (2.0 * train_anomaly)
    )

    # --------------------------------------------------------
    # Interpolate between no weighting and full weighting.
    #
    # CSL_STRENGTH = 0
    #     both weights = 1
    #
    # CSL_STRENGTH = 1
    #     full inverse-frequency weighting
    # --------------------------------------------------------

    normal_weight = (
        1.0
        +
        CSL_STRENGTH *
        (full_normal_weight - 1.0)
    )

    anomaly_weight = (
        1.0
        +
        CSL_STRENGTH *
        (full_anomaly_weight - 1.0)
    )

    print(
        "\nFull inverse-frequency normal weight:",
        f"{full_normal_weight:.6f}"
    )

    print(
        "Full inverse-frequency anomaly weight:",
        f"{full_anomaly_weight:.6f}"
    )

    print(
        "Controlled CSL normal weight:",
        f"{normal_weight:.6f}"
    )

    print(
        "Controlled CSL anomaly weight:",
        f"{anomaly_weight:.6f}"
    )

    def loss_function(
        y_true,
        y_pred
    ):

        y_true = tf.cast(
            y_true,
            tf.float32
        )

        y_pred = tf.clip_by_value(
            y_pred,
            1e-7,
            1.0 - 1e-7
        )

        weighted_loss = -(

            normal_weight
            *
            (1.0 - y_true)
            *
            tf.math.log(
                1.0 - y_pred
            )

            +

            anomaly_weight
            *
            y_true
            *
            tf.math.log(
                y_pred
            )
        )

        return tf.reduce_mean(
            weighted_loss
        )

    return (
        loss_function,
        normal_weight,
        anomaly_weight
    )


# ============================================================
# 12. THRESHOLD SEARCH
# ============================================================

def find_best_threshold(
    y_true,
    y_prob
):

    thresholds = np.arange(
        0.05,
        0.96,
        0.05
    )

    best_threshold = 0.5
    best_macro_f1 = -1.0

    print(
        "\nThreshold search:"
    )

    for threshold in thresholds:

        y_pred = (
            y_prob >= threshold
        ).astype(np.int32)

        macro_f1 = f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )

        print(
            f"Threshold {threshold:.2f}"
            f" -> Macro-F1 {macro_f1:.6f}"
        )

        if macro_f1 > best_macro_f1:

            best_macro_f1 = macro_f1

            best_threshold = threshold

    return (
        best_threshold,
        best_macro_f1
    )


# ============================================================
# 13. EVALUATE
# ============================================================

def evaluate_model(
    model,
    dataset
):

    y_true = []
    y_prob = []

    for X_batch, y_batch in dataset:

        probabilities = (
            model.predict(
                X_batch,
                verbose=0
            )
            .reshape(-1)
        )

        y_true.extend(
            y_batch.numpy().tolist()
        )

        y_prob.extend(
            probabilities.tolist()
        )

    y_true = np.asarray(
        y_true,
        dtype=np.int32
    )

    y_prob = np.asarray(
        y_prob,
        dtype=np.float32
    )

    # --------------------------------------------------------
    # Probability diagnostics
    # --------------------------------------------------------

    print(
        "\nProbability statistics:"
    )

    print(
        "Minimum :",
        f"{np.min(y_prob):.6f}"
    )

    print(
        "Maximum :",
        f"{np.max(y_prob):.6f}"
    )

    print(
        "Mean    :",
        f"{np.mean(y_prob):.6f}"
    )

    print(
        "Median  :",
        f"{np.median(y_prob):.6f}"
    )

    # --------------------------------------------------------
    # Default threshold
    # --------------------------------------------------------

    y_pred_05 = (
        y_prob >= 0.5
    ).astype(np.int32)

    # --------------------------------------------------------
    # Find development validation threshold
    # --------------------------------------------------------

    (
        best_threshold,
        best_macro_f1
    ) = find_best_threshold(
        y_true,
        y_prob
    )

    y_pred = (
        y_prob >= best_threshold
    ).astype(np.int32)

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    normal_precision = precision_score(
        y_true,
        y_pred,
        pos_label=0,
        zero_division=0
    )

    normal_recall = recall_score(
        y_true,
        y_pred,
        pos_label=0,
        zero_division=0
    )

    normal_f1 = f1_score(
        y_true,
        y_pred,
        pos_label=0,
        zero_division=0
    )

    anomaly_precision = precision_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    anomaly_recall = recall_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    anomaly_f1 = f1_score(
        y_true,
        y_pred,
        pos_label=1,
        zero_division=0
    )

    balanced_accuracy = balanced_accuracy_score(
        y_true,
        y_pred
    )

    roc_auc = roc_auc_score(
        y_true,
        y_prob
    )

    pr_auc = average_precision_score(
        y_true,
        y_prob
    )

    cm = confusion_matrix(
        y_true,
        y_pred
    )

    # --------------------------------------------------------
    # Print
    # --------------------------------------------------------

    print("\n")
    print("-" * 70)
    print("VALIDATION RESULTS")
    print("-" * 70)

    print(
        f"Selected threshold : {best_threshold:.2f}"
    )

    print(
        f"Accuracy            : {accuracy:.6f}"
    )

    print(
        f"Precision           : {precision:.6f}"
    )

    print(
        f"Recall              : {recall:.6f}"
    )

    print(
        f"F1                  : {f1:.6f}"
    )

    print(
        f"Macro-F1            : {macro_f1:.6f}"
    )

    print(
        f"Balanced Accuracy   : {balanced_accuracy:.6f}"
    )

    print(
        f"ROC-AUC             : {roc_auc:.6f}"
    )

    print(
        f"PR-AUC              : {pr_auc:.6f}"
    )

    print("\nNormal class:")

    print(
        f"  Precision : {normal_precision:.6f}"
    )

    print(
        f"  Recall    : {normal_recall:.6f}"
    )

    print(
        f"  F1        : {normal_f1:.6f}"
    )

    print("\nAnomaly class:")

    print(
        f"  Precision : {anomaly_precision:.6f}"
    )

    print(
        f"  Recall    : {anomaly_recall:.6f}"
    )

    print(
        f"  F1        : {anomaly_f1:.6f}"
    )

    print("\nConfusion matrix:")

    print(cm)

    print(
        "\nPerformance at default threshold 0.50:"
    )

    print(
        "Accuracy:",
        f"{accuracy_score(y_true, y_pred_05):.6f}"
    )

    print(
        "F1:",
        f"{f1_score(y_true, y_pred_05, zero_division=0):.6f}"
    )

    return {

        "threshold": float(
            best_threshold
        ),

        "accuracy": float(
            accuracy
        ),

        "precision": float(
            precision
        ),

        "recall": float(
            recall
        ),

        "f1": float(
            f1
        ),

        "macro_f1": float(
            macro_f1
        ),

        "balanced_accuracy": float(
            balanced_accuracy
        ),

        "roc_auc": float(
            roc_auc
        ),

        "pr_auc": float(
            pr_auc
        ),

        "normal_precision": float(
            normal_precision
        ),

        "normal_recall": float(
            normal_recall
        ),

        "normal_f1": float(
            normal_f1
        ),

        "anomaly_precision": float(
            anomaly_precision
        ),

        "anomaly_recall": float(
            anomaly_recall
        ),

        "anomaly_f1": float(
            anomaly_f1
        ),

        "confusion_matrix": cm.tolist()
    }


# ============================================================
# 14. RUN FOLD
# ============================================================

def run_fold(fold):

    print("\n")
    print("=" * 70)
    print(
        f"FOLD {fold} / 5"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Count training data
    # --------------------------------------------------------

    print(
        "\nCounting training data..."
    )

    (
        train_count,
        train_normal,
        train_anomaly
    ) = count_samples(
        fold,
        "train"
    )

    print(
        f"Training sequences : {train_count:,}"
    )

    print(
        f"Training normal    : {train_normal:,}"
    )

    print(
        f"Training anomalous : {train_anomaly:,}"
    )

    # --------------------------------------------------------
    # Count validation data
    # --------------------------------------------------------

    print(
        "\nCounting validation data..."
    )

    (
        val_count,
        val_normal,
        val_anomaly
    ) = count_samples(
        fold,
        "validation"
    )

    print(
        f"Validation sequences : {val_count:,}"
    )

    print(
        f"Validation normal    : {val_normal:,}"
    )

    print(
        f"Validation anomalous : {val_anomaly:,}"
    )

    # --------------------------------------------------------
    # Datasets
    # --------------------------------------------------------

    train_ds = create_dataset(
        fold,
        "train"
    )

    val_ds = create_dataset(
        fold,
        "validation"
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = build_tcn()

    if LOSS_TYPE == "csl":

        (
            loss,
            normal_weight,
            anomaly_weight
        ) = make_csl_loss(
            train_normal,
            train_anomaly
        )

    else:

        loss = tf.keras.losses.BinaryCrossentropy()

        normal_weight = 1.0
        anomaly_weight = 1.0

    model.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),

        loss=loss,

        metrics=[

            tf.keras.metrics.BinaryAccuracy(
                name="accuracy"
            ),

            tf.keras.metrics.Precision(
                name="precision"
            ),

            tf.keras.metrics.Recall(
                name="recall"
            ),

            tf.keras.metrics.AUC(
                name="roc_auc"
            ),

            tf.keras.metrics.AUC(
                name="pr_auc",
                curve="PR"
            )
        ]
    )

    print("\nModel:")

    model.summary()

    # --------------------------------------------------------
    # Training steps
    # --------------------------------------------------------

    train_steps = int(
        np.ceil(
            train_count /
            BATCH_SIZE
        )
    )

    val_steps = int(
        np.ceil(
            val_count /
            BATCH_SIZE
        )
    )

    print(
        "\nTraining steps per epoch:",
        train_steps
    )

    print(
        "Validation steps:",
        val_steps
    )

    # --------------------------------------------------------
    # Callbacks
    # --------------------------------------------------------

    callbacks = [

        tf.keras.callbacks.EarlyStopping(

            monitor="val_pr_auc",

            mode="max",

            patience=3,

            restore_best_weights=True
        ),

        tf.keras.callbacks.ReduceLROnPlateau(

            monitor="val_pr_auc",

            mode="max",

            factor=0.5,

            patience=2,

            min_lr=1e-6
        )
    ]

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    print("\nStarting training...")

    model.fit(

        train_ds,

        validation_data=val_ds,

        steps_per_epoch=train_steps,

        validation_steps=val_steps,

        epochs=EPOCHS,

        callbacks=callbacks,

        verbose=1
    )

    # --------------------------------------------------------
    # EVALUATE
    # --------------------------------------------------------

    results = evaluate_model(
        model,
        val_ds
    )

    results.update({

        "fold": fold,

        "loss_type": LOSS_TYPE,

        "csl_strength": CSL_STRENGTH,

        "train_sequences": train_count,

        "validation_sequences": val_count,

        "train_normal": train_normal,

        "train_anomalous": train_anomaly,

        "val_normal": val_normal,

        "val_anomalous": val_anomaly,

        "normal_weight": float(
            normal_weight
        ),

        "anomaly_weight": float(
            anomaly_weight
        )
    })

    # --------------------------------------------------------
    # Cleanup
    # --------------------------------------------------------

    del train_ds
    del val_ds
    del model

    tf.keras.backend.clear_session()

    gc.collect()

    return results


# ============================================================
# 15. MAIN
# ============================================================

if TEST_FOLD is None:

    folds = [1, 2, 3, 4, 5]

else:

    folds = [TEST_FOLD]


all_results = []

for fold in folds:

    result = run_fold(
        fold
    )

    all_results.append(
        result
    )


# ============================================================
# 16. SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("RESULT SUMMARY")
print("=" * 70)

for result in all_results:

    print(
        f"\nFold {result['fold']}"
    )

    print(
        f"Threshold          : "
        f"{result['threshold']:.2f}"
    )

    print(
        f"Accuracy           : "
        f"{result['accuracy']:.6f}"
    )

    print(
        f"Macro-F1           : "
        f"{result['macro_f1']:.6f}"
    )

    print(
        f"Balanced Accuracy  : "
        f"{result['balanced_accuracy']:.6f}"
    )

    print(
        f"ROC-AUC            : "
        f"{result['roc_auc']:.6f}"
    )

    print(
        f"PR-AUC              : "
        f"{result['pr_auc']:.6f}"
    )

    print(
        f"Normal F1          : "
        f"{result['normal_f1']:.6f}"
    )

    print(
        f"Anomaly F1         : "
        f"{result['anomaly_f1']:.6f}"
    )


# ============================================================
# 17. SAVE
# ============================================================

output_file = (
    "lo2_tcn_"
    + LOSS_TYPE
    + "_controlled_cv_results.json"
)

with open(
    output_file,
    "w"
) as f:

    json.dump(
        all_results,
        f,
        indent=2
    )


print(
    "\nResults saved:",
    output_file
)

print("\n" + "=" * 70)
print("EXPERIMENT COMPLETE")
print("=" * 70)