"""
LO2 STRUCTURED TCN V2
======================

Purpose:
    Sanity-check a stronger temporal TCN representation before changing
    the underlying dataset.

Input:
    lo2_tcn_structured

Expected columns:
    run_id
    test_type
    service
    sequence_id
    sequence_label
    features

Each sequence:
    32 timesteps
    9 event-level features

Feature layout:
    0 -> api_id
    1 -> service_id
    2 -> path_depth
    3 -> component_count
    4 -> has_uuid
    5 -> has_none
    6 -> has_invalid_client_id
    7 -> has_invalid_service_id
    8 -> has_AAAAAA

IMPORTANT:
    This script deliberately runs FOLD 1 ONLY.
    Do not run all 5 folds until Fold 1 demonstrates actual discrimination.
"""

import os
import json
import random
import warnings

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
    f1_score,
    balanced_accuracy_score,
    accuracy_score,
)

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = "lo2_tcn_structured"
CV_SPLIT_PATH = "lo2_cv_split"
SEQUENCE_LENGTH = 32

BATCH_SIZE = 256
EPOCHS = 15

LEARNING_RATE = 3e-4

SEED = 42

# Controlled undersampling ratio.
# Keep 1:1 for this diagnostic experiment.
NORMAL_ANOMALY_RATIO = 1.0

MODEL_OUTPUT = "lo2_structured_tcn_v2_fold1.keras"
RESULT_OUTPUT = "lo2_structured_tcn_v2_fold1_results.json"


# ============================================================
# REPRODUCIBILITY
# ============================================================

os.environ["PYTHONHASHSEED"] = str(SEED)

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


# ============================================================
# GPU / CPU
# ============================================================

print("=" * 70)
print("LO2 STRUCTURED TCN V2")
print("TEMPORAL CATEGORICAL + STRUCTURAL REPRESENTATION")
print("FOLD 1 SANITY CHECK")
print("=" * 70)

print()
print("TensorFlow:", tf.__version__)

gpus = tf.config.list_physical_devices("GPU")

if gpus:
    print("GPU:", gpus)
else:
    print("GPU: []")
    print("Running on CPU.")


# ============================================================
# SPARK
# ============================================================

from pyspark.sql import SparkSession


spark = (
    SparkSession.builder
    .appName("LO2_TCN_V2")
    .config("spark.sql.shuffle.partitions", "8")
    .config("spark.driver.memory", "8g")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# ============================================================
# LOAD DATASET
# ============================================================

print()
print("Reading structured TCN dataset...")

df = spark.read.parquet(DATASET_PATH)

print("Total sequences:", df.count())

print()
print("Schema:")
df.printSchema()


# ============================================================
# LOAD CV SPLIT
# ============================================================

print()
print("Reading run-level CV split...")

cv = spark.read.parquet(CV_SPLIT_PATH)

print("CV rows:", cv.count())

print()
print("CV schema:")
cv.printSchema()


# ============================================================
# DETERMINE CV COLUMN
# ============================================================

cv_columns = cv.columns

print()
print("CV columns:", cv_columns)

fold_column = None

for candidate in [
    "fold",
    "cv_fold",
    "fold_id",
    "split",
]:
    if candidate in cv_columns:
        fold_column = candidate
        break

if fold_column is None:
    raise RuntimeError(
        "Could not find fold column in CV split. "
        "Expected one of: fold, cv_fold, fold_id, split"
    )

print("Using fold column:", fold_column)


# ============================================================
# JOIN CV ASSIGNMENT
# ============================================================

# Prefer run_id for the run-level split.
if "run_id" not in cv.columns:
    raise RuntimeError(
        "CV split does not contain run_id. "
        "Run-level validation requires run_id."
    )

df = df.join(
    cv.select("run_id", fold_column),
    on="run_id",
    how="inner",
)

print()
print("Assigned sequences:", df.count())


# ============================================================
# FOLD 1
# ============================================================

print()
print("=" * 70)
print("FOLD 1")
print("=" * 70)

# Fold convention:
#   fold 1 -> validation
#   all other folds -> training

train_df = df.filter(df[fold_column] != 1)
val_df = df.filter(df[fold_column] == 1)

print()
print("Training sequences:", train_df.count())
print("Validation sequences:", val_df.count())


# ============================================================
# CONVERT TO NUMPY
# ============================================================

def spark_to_numpy(sdf, name):
    """
    Convert the Spark feature arrays to NumPy.

    Returns:
        X : float32 [N, 32, 9]
        y : int32   [N]
    """

    print()
    print("Converting", name, "data to NumPy...")

    rows = (
        sdf
        .select("features", "sequence_label")
        .collect()
    )

    n = len(rows)

    print(name, "sequences:", n)

    X = np.empty(
        (n, SEQUENCE_LENGTH, 9),
        dtype=np.float32,
    )

    y = np.empty(
        (n,),
        dtype=np.int32,
    )

    for i, row in enumerate(rows):

        features = row["features"]

        if len(features) != SEQUENCE_LENGTH:
            raise ValueError(
                f"Sequence {i} has {len(features)} timesteps"
            )

        arr = np.asarray(features, dtype=np.float32)

        if arr.shape != (SEQUENCE_LENGTH, 9):
            raise ValueError(
                f"Unexpected feature shape: {arr.shape}"
            )

        X[i] = arr
        y[i] = int(row["sequence_label"])

    return X, y


X_train, y_train = spark_to_numpy(
    train_df,
    "training",
)

X_val, y_val = spark_to_numpy(
    val_df,
    "validation",
)


# ============================================================
# BASIC VALIDATION
# ============================================================

print()
print("=" * 70)
print("RAW DISTRIBUTIONS")
print("=" * 70)

print()
print("Training:")
print("Normal :", int((y_train == 0).sum()))
print("Anomaly:", int((y_train == 1).sum()))

print()
print("Validation:")
print("Normal :", int((y_val == 0).sum()))
print("Anomaly:", int((y_val == 1).sum()))


# ============================================================
# CONTROLLED UNDERSAMPLING
# ============================================================

normal_idx = np.where(y_train == 0)[0]
anomaly_idx = np.where(y_train == 1)[0]

rng = np.random.default_rng(SEED)

target_anomaly_count = min(
    len(anomaly_idx),
    int(len(normal_idx) * NORMAL_ANOMALY_RATIO)
)

selected_anomaly_idx = rng.choice(
    anomaly_idx,
    size=target_anomaly_count,
    replace=False,
)

selected_idx = np.concatenate(
    [
        normal_idx,
        selected_anomaly_idx,
    ]
)

rng.shuffle(selected_idx)

X_train = X_train[selected_idx]
y_train = y_train[selected_idx]

print()
print("=" * 70)
print("AFTER CONTROLLED UNDERSAMPLING")
print("=" * 70)

print("Normal :", int((y_train == 0).sum()))
print("Anomaly:", int((y_train == 1).sum()))


# ============================================================
# SPLIT FEATURE TYPES
# ============================================================

# Feature 0 = API ID
api_train = X_train[:, :, 0].astype(np.int32)
api_val = X_val[:, :, 0].astype(np.int32)

# Feature 1 = service ID
service_train = X_train[:, :, 1].astype(np.int32)
service_val = X_val[:, :, 1].astype(np.int32)

# Features 2-8 = structural
struct_train = X_train[:, :, 2:].astype(np.float32)
struct_val = X_val[:, :, 2:].astype(np.float32)


# ============================================================
# NORMALIZE STRUCTURAL FEATURES
# ============================================================

# Path depth and component count are small integer values.
# Binary indicators remain 0/1.

struct_mean = struct_train.mean(axis=(0, 1), keepdims=True)
struct_std = struct_train.std(axis=(0, 1), keepdims=True)

struct_std = np.maximum(struct_std, 1e-6)

struct_train = (
    (struct_train - struct_mean)
    / struct_std
).astype(np.float32)

struct_val = (
    (struct_val - struct_mean)
    / struct_std
).astype(np.float32)


# ============================================================
# VOCABULARY SIZES
# ============================================================

API_VOCAB_SIZE = int(
    max(
        api_train.max(),
        api_val.max(),
    )
) + 1

SERVICE_VOCAB_SIZE = int(
    max(
        service_train.max(),
        service_val.max(),
    )
) + 1

print()
print("=" * 70)
print("INPUT REPRESENTATION")
print("=" * 70)

print("API vocabulary   :", API_VOCAB_SIZE)
print("Service vocabulary:", SERVICE_VOCAB_SIZE)

print("API input shape  :", api_train.shape)
print("Service shape    :", service_train.shape)
print("Structural shape :", struct_train.shape)
print("Labels shape     :", y_train.shape)


# ============================================================
# DATASET
# ============================================================

train_inputs = {
    "api": api_train,
    "service": service_train,
    "structural": struct_train,
}

val_inputs = {
    "api": api_val,
    "service": service_val,
    "structural": struct_val,
}


train_ds = (
    tf.data.Dataset
    .from_tensor_slices(
        (train_inputs, y_train)
    )
    .shuffle(
        min(len(y_train), 100000),
        seed=SEED,
        reshuffle_each_iteration=True,
    )
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

val_ds = (
    tf.data.Dataset
    .from_tensor_slices(
        (val_inputs, y_val)
    )
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)


# ============================================================
# MODEL
# ============================================================

from tensorflow.keras import Model
from tensorflow.keras import layers


def residual_tcn_block(
    x,
    filters,
    dilation,
    dropout_rate=0.15,
):
    """
    Residual TCN block.

    Two causal dilated convolutions followed by residual connection.
    """

    shortcut = x

    if x.shape[-1] != filters:
        shortcut = layers.Conv1D(
            filters,
            kernel_size=1,
            padding="same",
        )(shortcut)

    y = layers.Conv1D(
        filters,
        kernel_size=3,
        padding="causal",
        dilation_rate=dilation,
    )(x)

    y = layers.LayerNormalization()(y)
    y = layers.Activation("relu")(y)
    y = layers.Dropout(dropout_rate)(y)

    y = layers.Conv1D(
        filters,
        kernel_size=3,
        padding="causal",
        dilation_rate=dilation,
    )(y)

    y = layers.LayerNormalization()(y)

    y = layers.Add()([
        shortcut,
        y,
    ])

    y = layers.Activation("relu")(y)

    return y


# ------------------------------------------------------------
# Inputs
# ------------------------------------------------------------

api_input = layers.Input(
    shape=(SEQUENCE_LENGTH,),
    dtype=tf.int32,
    name="api",
)

service_input = layers.Input(
    shape=(SEQUENCE_LENGTH,),
    dtype=tf.int32,
    name="service",
)

structural_input = layers.Input(
    shape=(SEQUENCE_LENGTH, 7),
    dtype=tf.float32,
    name="structural",
)


# ------------------------------------------------------------
# API embedding
# ------------------------------------------------------------

api_embedding_dim = 16

api_embedding = layers.Embedding(
    input_dim=API_VOCAB_SIZE,
    output_dim=api_embedding_dim,
    name="api_embedding",
)(api_input)


# ------------------------------------------------------------
# Service embedding
# ------------------------------------------------------------

service_embedding_dim = 8

service_embedding = layers.Embedding(
    input_dim=SERVICE_VOCAB_SIZE,
    output_dim=service_embedding_dim,
    name="service_embedding",
)(service_input)


# ------------------------------------------------------------
# Structural projection
# ------------------------------------------------------------

structural_projection = layers.Dense(
    16,
    activation="relu",
    name="structural_projection",
)(structural_input)


# ------------------------------------------------------------
# Combine event representation
# ------------------------------------------------------------

x = layers.Concatenate(
    name="event_representation"
)([
    api_embedding,
    service_embedding,
    structural_projection,
])


x = layers.LayerNormalization()(x)


# ============================================================
# TCN
# ============================================================

x = layers.Conv1D(
    64,
    kernel_size=1,
    padding="same",
)(x)

x = layers.Activation("relu")(x)

for dilation in [1, 2, 4, 8, 16]:

    x = residual_tcn_block(
        x,
        filters=64,
        dilation=dilation,
        dropout_rate=0.10,
    )


# ============================================================
# TEMPORAL AGGREGATION
# ============================================================

# Attention-style temporal weighting.
attention_scores = layers.Dense(
    1,
    activation="tanh",
    name="temporal_attention_scores",
)(x)

attention_weights = layers.Softmax(
    axis=1,
    name="temporal_attention_weights",
)(attention_scores)

weighted_x = layers.Multiply()([
    x,
    attention_weights,
])

temporal_representation = layers.GlobalAveragePooling1D()(
    weighted_x
)


# Also retain max temporal activation.
temporal_max = layers.GlobalMaxPooling1D()(x)

x = layers.Concatenate()([
    temporal_representation,
    temporal_max,
])


# ============================================================
# CLASSIFICATION HEAD
# ============================================================

x = layers.Dense(
    64,
    activation="relu",
)(x)

x = layers.Dropout(0.25)(x)

x = layers.Dense(
    32,
    activation="relu",
)(x)

x = layers.Dropout(0.15)(x)

output = layers.Dense(
    1,
    activation="sigmoid",
    name="anomaly_probability",
)(x)


model = Model(
    inputs=[
        api_input,
        service_input,
        structural_input,
    ],
    outputs=output,
)


# ============================================================
# FOCAL LOSS
# ============================================================

def binary_focal_loss(
    gamma=2.0,
    alpha=0.5,
):
    def loss(y_true, y_pred):

        y_true = tf.cast(
            y_true,
            tf.float32,
        )

        y_pred = tf.clip_by_value(
            y_pred,
            1e-7,
            1.0 - 1e-7,
        )

        positive_loss = (
            -alpha
            * tf.pow(1.0 - y_pred, gamma)
            * y_true
            * tf.math.log(y_pred)
        )

        negative_loss = (
            -(1.0 - alpha)
            * tf.pow(y_pred, gamma)
            * (1.0 - y_true)
            * tf.math.log(1.0 - y_pred)
        )

        return tf.reduce_mean(
            positive_loss + negative_loss
        )

    return loss


# ============================================================
# METRICS
# ============================================================

metrics = [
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
        name="roc_auc",
        curve="ROC",
    ),

    tf.keras.metrics.AUC(
        name="pr_auc",
        curve="PR",
    ),
]


# ============================================================
# COMPILE
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss=binary_focal_loss(
        gamma=2.0,
        alpha=0.5,
    ),
    metrics=metrics,
)


print()
print("=" * 70)
print("MODEL")
print("=" * 70)

model.summary()

print()
print(
    "Parameter count:",
    model.count_params()
)


# ============================================================
# CALLBACKS
# ============================================================

callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_roc_auc",
        mode="max",
        patience=4,
        restore_best_weights=True,
        verbose=1,
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_roc_auc",
        mode="max",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1,
    ),

    tf.keras.callbacks.ModelCheckpoint(
        MODEL_OUTPUT,
        monitor="val_roc_auc",
        mode="max",
        save_best_only=True,
        verbose=1,
    ),
]


# ============================================================
# TRAIN
# ============================================================

print()
print("=" * 70)
print("TRAINING")
print("=" * 70)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1,
)


# ============================================================
# PREDICTIONS
# ============================================================

print()
print("=" * 70)
print("VALIDATION PREDICTIONS")
print("=" * 70)

probabilities = model.predict(
    val_ds,
    verbose=1,
).reshape(-1)


print()
print("Probability statistics:")

print(
    "Minimum :",
    float(probabilities.min()),
)

print(
    "Maximum :",
    float(probabilities.max()),
)

print(
    "Mean    :",
    float(probabilities.mean()),
)

print(
    "Median  :",
    float(np.median(probabilities)),
)

print(
    "Std     :",
    float(probabilities.std()),
)


# ============================================================
# ROC / PR AUC
# ============================================================

roc_auc = roc_auc_score(
    y_val,
    probabilities,
)

pr_auc = average_precision_score(
    y_val,
    probabilities,
)


# ============================================================
# THRESHOLD SEARCH
# ============================================================

precision, recall, thresholds = precision_recall_curve(
    y_val,
    probabilities,
)

f1_values = (
    2.0 * precision * recall
    / np.maximum(
        precision + recall,
        1e-8,
    )
)

best_index = int(
    np.nanargmax(f1_values)
)

if best_index >= len(thresholds):
    best_threshold = 0.5
else:
    best_threshold = float(
        thresholds[best_index]
    )


# ============================================================
# THRESHOLD EVALUATION
# ============================================================

predictions = (
    probabilities >= best_threshold
).astype(np.int32)


accuracy = accuracy_score(
    y_val,
    predictions,
)

macro_f1 = f1_score(
    y_val,
    predictions,
    average="macro",
)

balanced_accuracy = balanced_accuracy_score(
    y_val,
    predictions,
)

normal_f1 = f1_score(
    y_val,
    predictions,
    pos_label=0,
)

anomaly_f1 = f1_score(
    y_val,
    predictions,
    pos_label=1,
)

cm = confusion_matrix(
    y_val,
    predictions,
)


# ============================================================
# RESULTS
# ============================================================

print()
print("=" * 70)
print("FOLD 1 RESULTS")
print("=" * 70)

print(
    f"Selected threshold : {best_threshold:.6f}"
)

print(
    f"Accuracy            : {accuracy:.6f}"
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

print(
    f"Normal F1           : {normal_f1:.6f}"
)

print(
    f"Anomaly F1          : {anomaly_f1:.6f}"
)

print()
print("Confusion matrix:")
print(cm)


# ============================================================
# SANITY DECISION
# ============================================================

print()
print("=" * 70)
print("SANITY CHECK")
print("=" * 70)

if roc_auc < 0.55:
    print()
    print("WARNING:")
    print("ROC-AUC is still approximately random.")
    print()
    print("DO NOT run the complete 5-fold experiment.")
    print("The feature representation needs another revision.")

elif balanced_accuracy < 0.60:
    print()
    print("WARNING:")
    print("The model has weak class separation.")
    print()
    print("Do NOT run the complete 5-fold experiment yet.")

else:
    print()
    print("PROMISING:")
    print("The model demonstrates useful class separation.")
    print()
    print("You can proceed to the full 5-fold experiment.")


# ============================================================
# SAVE RESULTS
# ============================================================

results = {
    "experiment": "LO2_STRUCTURED_TCN_V2",
    "fold": 1,

    "sequence_length": SEQUENCE_LENGTH,

    "api_vocab_size": API_VOCAB_SIZE,
    "service_vocab_size": SERVICE_VOCAB_SIZE,

    "train_sequences": int(len(y_train)),
    "validation_sequences": int(len(y_val)),

    "train_normal": int((y_train == 0).sum()),
    "train_anomaly": int((y_train == 1).sum()),

    "validation_normal": int((y_val == 0).sum()),
    "validation_anomaly": int((y_val == 1).sum()),

    "parameter_count": int(model.count_params()),

    "threshold": float(best_threshold),

    "accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "balanced_accuracy": float(balanced_accuracy),

    "roc_auc": float(roc_auc),
    "pr_auc": float(pr_auc),

    "normal_f1": float(normal_f1),
    "anomaly_f1": float(anomaly_f1),

    "confusion_matrix": cm.tolist(),

    "probability_min": float(probabilities.min()),
    "probability_max": float(probabilities.max()),
    "probability_mean": float(probabilities.mean()),
    "probability_median": float(np.median(probabilities)),
    "probability_std": float(probabilities.std()),
}


with open(
    RESULT_OUTPUT,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        results,
        f,
        indent=2,
    )


print()
print("Results saved:", RESULT_OUTPUT)
print("Model saved  :", MODEL_OUTPUT)

print()
print("=" * 70)
print("FOLD 1 SANITY EXPERIMENT COMPLETE")
print("=" * 70)


spark.stop()