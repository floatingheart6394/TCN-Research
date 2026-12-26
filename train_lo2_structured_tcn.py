import os
import gc
import json
import random
import shutil

import numpy as np
import tensorflow as tf

from pyspark.sql import SparkSession, functions as F


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

DATASET = "lo2_tcn_structured"
CV_SPLIT = "lo2_cv_split"

RESULT_FILE = "lo2_structured_tcn_focal_cv_results.json"

CACHE_DIR = "lo2_tcn_fold_cache"

SEQ_LEN = 32
STRUCT_FEATURES = 7

API_VOCAB_SIZE = 23
SERVICE_VOCAB_SIZE = 6

API_EMBED_DIM = 8
SERVICE_EMBED_DIM = 4

BATCH_SIZE = 256
EPOCHS = 12

LEARNING_RATE = 5e-4

# ------------------------------------------------------------
# Training imbalance control
# ------------------------------------------------------------
#
# Keep ALL normal sequences.
# Randomly select the same number of anomalous sequences.
#
# This creates a 1:1 training distribution.
#
# Validation remains completely untouched.
# ------------------------------------------------------------

BALANCE_TRAINING = True


# ============================================================
# REPRODUCIBILITY
# ============================================================

os.environ["PYTHONHASHSEED"] = str(SEED)

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(2)


print("=" * 70)
print("LO2 STRUCTURED TCN")
print("CONTROLLED UNDERSAMPLING + FOCAL LOSS")
print("RUN-LEVEL 5-FOLD CROSS-VALIDATION")
print("=" * 70)

print("\nTensorFlow:", tf.__version__)
print("GPU:", tf.config.list_physical_devices("GPU"))


# ============================================================
# SPARK
# ============================================================

spark = (
    SparkSession.builder
    .master("local[4]")
    .appName("LO2StructuredTCNFocal")
    .config("spark.sql.shuffle.partitions", "32")
    .config("spark.default.parallelism", "32")
    .config("spark.sql.adaptive.enabled", "true")
    .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
    .config("spark.driver.memory", "4g")
    .config("spark.executor.memory", "4g")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# ============================================================
# READ DATA
# ============================================================

print("\nReading structured TCN dataset...")

data = (
    spark.read
    .parquet(DATASET)
    .select(
        "run_id",
        "test_type",
        "service",
        "sequence_id",
        "sequence_label",
        "features"
    )
)

total_sequences = data.count()

print("Total sequences:", total_sequences)


# ============================================================
# READ CV SPLIT
# ============================================================

print("\nReading run-level CV split...")

cv = (
    spark.read
    .parquet(CV_SPLIT)
    .select(
        "run_id",
        "split",
        "fold"
    )
)

data = data.join(
    cv,
    on="run_id",
    how="inner"
)

assigned = data.count()

print("Assigned sequences:", assigned)

if assigned != total_sequences:
    raise RuntimeError(
        "Some sequences do not have a CV assignment."
    )


# ============================================================
# CREATE CACHE DIRECTORY
# ============================================================

if os.path.exists(CACHE_DIR):
    shutil.rmtree(CACHE_DIR)

os.makedirs(CACHE_DIR)


# ============================================================
# MODEL
# ============================================================

def tcn_block(
    x,
    filters,
    kernel_size,
    dilation_rate,
    dropout_rate=0.15
):

    residual = x

    x = tf.keras.layers.Conv1D(
        filters=filters,
        kernel_size=kernel_size,
        padding="causal",
        dilation_rate=dilation_rate
    )(x)

    x = tf.keras.layers.BatchNormalization()(x)

    x = tf.keras.layers.Activation(
        "relu"
    )(x)

    x = tf.keras.layers.SpatialDropout1D(
        dropout_rate
    )(x)

    x = tf.keras.layers.Conv1D(
        filters=filters,
        kernel_size=kernel_size,
        padding="causal",
        dilation_rate=dilation_rate
    )(x)

    x = tf.keras.layers.BatchNormalization()(x)

    if residual.shape[-1] != filters:

        residual = tf.keras.layers.Conv1D(
            filters=filters,
            kernel_size=1,
            padding="same"
        )(residual)

    x = tf.keras.layers.Add()(
        [x, residual]
    )

    x = tf.keras.layers.Activation(
        "relu"
    )(x)

    return x


# ============================================================
# FOCAL LOSS
# ============================================================

def binary_focal_loss(
    alpha=0.5,
    gamma=2.0
):

    def loss(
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

        # Probability assigned to the true class.
        pt = (
            y_true * y_pred
            +
            (1.0 - y_true) *
            (1.0 - y_pred)
        )

        # Alpha balancing.
        alpha_t = (
            y_true * alpha
            +
            (1.0 - y_true) *
            (1.0 - alpha)
        )

        focal_weight = tf.pow(
            1.0 - pt,
            gamma
        )

        focal_loss = -(
            alpha_t
            *
            focal_weight
            *
            tf.math.log(pt)
        )

        return tf.reduce_mean(
            focal_loss
        )

    return loss


# ============================================================
# BUILD MODEL
# ============================================================

def build_model():

    api_input = tf.keras.Input(
        shape=(SEQ_LEN,),
        dtype=tf.int32,
        name="api_ids"
    )

    service_input = tf.keras.Input(
        shape=(SEQ_LEN,),
        dtype=tf.int32,
        name="service_ids"
    )

    structural_input = tf.keras.Input(
        shape=(
            SEQ_LEN,
            STRUCT_FEATURES
        ),
        dtype=tf.float32,
        name="structural_features"
    )

    api_embedding = tf.keras.layers.Embedding(
        input_dim=API_VOCAB_SIZE,
        output_dim=API_EMBED_DIM,
        name="api_embedding"
    )(api_input)

    service_embedding = tf.keras.layers.Embedding(
        input_dim=SERVICE_VOCAB_SIZE,
        output_dim=SERVICE_EMBED_DIM,
        name="service_embedding"
    )(service_input)

    x = tf.keras.layers.Concatenate(
        axis=-1
    )(
        [
            api_embedding,
            service_embedding,
            structural_input
        ]
    )

    x = tf.keras.layers.LayerNormalization()(
        x
    )

    # --------------------------------------------------------
    # TCN receptive field
    #
    # dilations:
    # 1, 2, 4, 8
    #
    # kernel size = 3
    #
    # receptive field:
    # 1 + 2*(1+2+4+8) = 31 events
    #
    # Sequence length = 32
    #
    # Therefore the TCN can capture almost the entire
    # 32-event temporal context.
    # --------------------------------------------------------

    x = tcn_block(
        x,
        filters=64,
        kernel_size=3,
        dilation_rate=1
    )

    x = tcn_block(
        x,
        filters=64,
        kernel_size=3,
        dilation_rate=2
    )

    x = tcn_block(
        x,
        filters=64,
        kernel_size=3,
        dilation_rate=4
    )

    x = tcn_block(
        x,
        filters=64,
        kernel_size=3,
        dilation_rate=8
    )

    avg_pool = (
        tf.keras.layers.GlobalAveragePooling1D()
        (x)
    )

    max_pool = (
        tf.keras.layers.GlobalMaxPooling1D()
        (x)
    )

    x = tf.keras.layers.Concatenate()(
        [
            avg_pool,
            max_pool
        ]
    )

    x = tf.keras.layers.Dense(
        64,
        activation="relu"
    )(x)

    x = tf.keras.layers.Dropout(
        0.25
    )(x)

    output = tf.keras.layers.Dense(
        1,
        activation="sigmoid",
        name="anomaly_probability"
    )(x)

    model = tf.keras.Model(
        inputs=[
            api_input,
            service_input,
            structural_input
        ],
        outputs=output
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),

        loss=binary_focal_loss(
            alpha=0.5,
            gamma=2.0
        ),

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

    return model


# ============================================================
# CONVERT SPARK ROWS TO NUMPY
# ============================================================

def spark_to_numpy(
    spark_df,
    name
):

    print(
        f"\nConverting {name} data to NumPy..."
    )

    rows = (
        spark_df
        .select(
            "features",
            "sequence_label"
        )
        .collect()
    )

    n = len(rows)

    print(
        f"{name} sequences:",
        n
    )

    X_api = np.empty(
        (n, SEQ_LEN),
        dtype=np.int32
    )

    X_service = np.empty(
        (n, SEQ_LEN),
        dtype=np.int32
    )

    X_struct = np.empty(
        (
            n,
            SEQ_LEN,
            STRUCT_FEATURES
        ),
        dtype=np.float32
    )

    y = np.empty(
        n,
        dtype=np.float32
    )

    for i, row in enumerate(rows):

        features = np.asarray(
            row["features"],
            dtype=np.float32
        )

        X_api[i] = (
            features[:, 0]
            .astype(np.int32)
        )

        X_service[i] = (
            features[:, 1]
            .astype(np.int32)
        )

        X_struct[i] = (
            features[:, 2:]
            .astype(np.float32)
        )

        y[i] = float(
            row["sequence_label"]
        )

    del rows
    gc.collect()

    return (
        X_api,
        X_service,
        X_struct,
        y
    )


# ============================================================
# BALANCE TRAINING DATA
# ============================================================

def balance_training_data(
    X_api,
    X_service,
    X_struct,
    y,
    seed
):

    rng = np.random.default_rng(seed)

    normal_idx = np.where(
        y == 0
    )[0]

    anomaly_idx = np.where(
        y == 1
    )[0]

    print("\nBefore balancing:")
    print("Normal  :", len(normal_idx))
    print("Anomaly :", len(anomaly_idx))

    if len(normal_idx) == 0:
        raise RuntimeError(
            "No normal training sequences."
        )

    if len(anomaly_idx) == 0:
        raise RuntimeError(
            "No anomalous training sequences."
        )

    # --------------------------------------------------------
    # Keep every normal example.
    # Randomly select equal number of anomalies.
    # --------------------------------------------------------

    target_anomalies = min(
        len(normal_idx),
        len(anomaly_idx)
    )

    selected_anomaly_idx = rng.choice(
        anomaly_idx,
        size=target_anomalies,
        replace=False
    )

    selected_idx = np.concatenate(
        [
            normal_idx,
            selected_anomaly_idx
        ]
    )

    rng.shuffle(
        selected_idx
    )

    X_api = X_api[selected_idx]
    X_service = X_service[selected_idx]
    X_struct = X_struct[selected_idx]
    y = y[selected_idx]

    print("\nAfter balancing:")
    print(
        "Normal  :",
        int(np.sum(y == 0))
    )

    print(
        "Anomaly :",
        int(np.sum(y == 1))
    )

    return (
        X_api,
        X_service,
        X_struct,
        y
    )


# ============================================================
# CREATE TF DATASET
# ============================================================

def make_dataset(
    X_api,
    X_service,
    X_struct,
    y,
    shuffle
):

    ds = tf.data.Dataset.from_tensor_slices(
        (
            {
                "api_ids": X_api,
                "service_ids": X_service,
                "structural_features": X_struct
            },
            y
        )
    )

    if shuffle:

        ds = ds.shuffle(
            buffer_size=min(
                len(y),
                20000
            ),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    ds = ds.batch(
        BATCH_SIZE
    )

    ds = ds.prefetch(
        1
    )

    return ds


# ============================================================
# METRICS
# ============================================================

def binary_metrics(
    y_true,
    probabilities,
    threshold
):

    y_true = np.asarray(
        y_true,
        dtype=np.int32
    )

    probabilities = np.asarray(
        probabilities,
        dtype=np.float32
    )

    predictions = (
        probabilities >= threshold
    ).astype(np.int32)

    tp = int(
        np.sum(
            (y_true == 1)
            &
            (predictions == 1)
        )
    )

    tn = int(
        np.sum(
            (y_true == 0)
            &
            (predictions == 0)
        )
    )

    fp = int(
        np.sum(
            (y_true == 0)
            &
            (predictions == 1)
        )
    )

    fn = int(
        np.sum(
            (y_true == 1)
            &
            (predictions == 0)
        )
    )

    accuracy = (
        (tp + tn)
        /
        max(
            tp + tn + fp + fn,
            1
        )
    )

    precision = (
        tp
        /
        max(
            tp + fp,
            1
        )
    )

    recall = (
        tp
        /
        max(
            tp + fn,
            1
        )
    )

    f1 = (
        2 * precision * recall
        /
        max(
            precision + recall,
            1e-12
        )
    )

    normal_precision = (
        tn
        /
        max(
            tn + fn,
            1
        )
    )

    normal_recall = (
        tn
        /
        max(
            tn + fp,
            1
        )
    )

    normal_f1 = (
        2
        * normal_precision
        * normal_recall
        /
        max(
            normal_precision
            + normal_recall,
            1e-12
        )
    )

    macro_f1 = (
        normal_f1 + f1
    ) / 2.0

    balanced_accuracy = (
        normal_recall + recall
    ) / 2.0

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "macro_f1": float(macro_f1),
        "balanced_accuracy":
            float(balanced_accuracy),

        "normal_precision":
            float(normal_precision),

        "normal_recall":
            float(normal_recall),

        "normal_f1":
            float(normal_f1),

        "anomaly_precision":
            float(precision),

        "anomaly_recall":
            float(recall),

        "anomaly_f1":
            float(f1),

        "confusion_matrix": [
            [tn, fp],
            [fn, tp]
        ]
    }


# ============================================================
# THRESHOLD SEARCH
# ============================================================

def find_best_threshold(
    y_true,
    probabilities
):

    best = None

    for threshold in np.arange(
        0.05,
        0.96,
        0.05
    ):

        result = binary_metrics(
            y_true,
            probabilities,
            float(threshold)
        )

        if (
            best is None
            or
            result["macro_f1"]
            >
            best["macro_f1"]
        ):

            best = result

    return best


# ============================================================
# MAIN CV LOOP
# ============================================================

results = []


for fold in range(1, 6):

    print("\n")
    print("=" * 70)
    print(f"FOLD {fold}")
    print("=" * 70)

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    train_df = data.filter(
        (
            (F.col("split") == "development")
            &
            (F.col("fold") != fold)
        )
    )

    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    val_df = data.filter(
        (
            (F.col("split") == "development")
            &
            (F.col("fold") == fold)
        )
    )

    train_count = train_df.count()
    val_count = val_df.count()

    print(
        "\nOriginal training sequences:",
        train_count
    )

    print(
        "Validation sequences:",
        val_count
    )

    # --------------------------------------------------------
    # Convert training data
    # --------------------------------------------------------

    (
        X_train_api,
        X_train_service,
        X_train_struct,
        y_train
    ) = spark_to_numpy(
        train_df,
        "training"
    )

    # --------------------------------------------------------
    # Convert validation data
    #
    # IMPORTANT:
    # No balancing here.
    # --------------------------------------------------------

    (
        X_val_api,
        X_val_service,
        X_val_struct,
        y_val
    ) = spark_to_numpy(
        val_df,
        "validation"
    )

    # Spark dataframes no longer needed for this fold.
    del train_df
    del val_df

    gc.collect()

    # --------------------------------------------------------
    # Balance training data
    # --------------------------------------------------------

    if BALANCE_TRAINING:

        (
            X_train_api,
            X_train_service,
            X_train_struct,
            y_train
        ) = balance_training_data(
            X_train_api,
            X_train_service,
            X_train_struct,
            y_train,
            SEED + fold
        )

    # --------------------------------------------------------
    # Print final training shape
    # --------------------------------------------------------

    print("\nTraining tensors:")

    print(
        "API      :",
        X_train_api.shape
    )

    print(
        "Service  :",
        X_train_service.shape
    )

    print(
        "Structural:",
        X_train_struct.shape
    )

    print(
        "Labels   :",
        y_train.shape
    )

    # --------------------------------------------------------
    # Validation distribution
    # --------------------------------------------------------

    print("\nValidation distribution:")

    print(
        "Normal  :",
        int(np.sum(y_val == 0))
    )

    print(
        "Anomaly :",
        int(np.sum(y_val == 1))
    )

    # --------------------------------------------------------
    # Build datasets
    # --------------------------------------------------------

    train_ds = make_dataset(
        X_train_api,
        X_train_service,
        X_train_struct,
        y_train,
        shuffle=True
    )

    val_ds = make_dataset(
        X_val_api,
        X_val_service,
        X_val_struct,
        y_val,
        shuffle=False
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    print("\nBuilding model...")

    model = build_model()

    print(
        "\nParameter count:",
        model.count_params()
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
            patience=1,
            min_lr=1e-6
        )
    ]

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    print("\nTraining...")

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    # --------------------------------------------------------
    # Validation predictions
    # --------------------------------------------------------

    print(
        "\nGenerating validation probabilities..."
    )

    probabilities = model.predict(
        val_ds,
        verbose=1
    ).reshape(-1)

    # --------------------------------------------------------
    # Probability diagnostics
    # --------------------------------------------------------

    print("\nProbability statistics:")

    print(
        "Minimum :",
        float(probabilities.min())
    )

    print(
        "Maximum :",
        float(probabilities.max())
    )

    print(
        "Mean    :",
        float(probabilities.mean())
    )

    print(
        "Median  :",
        float(np.median(probabilities))
    )

    # --------------------------------------------------------
    # Best threshold
    # --------------------------------------------------------

    best = find_best_threshold(
        y_val,
        probabilities
    )

    default = binary_metrics(
        y_val,
        probabilities,
        0.50
    )

    # --------------------------------------------------------
    # ROC-AUC and PR-AUC
    # --------------------------------------------------------

    roc_metric = tf.keras.metrics.AUC(
        curve="ROC"
    )

    pr_metric = tf.keras.metrics.AUC(
        curve="PR"
    )

    roc_metric.update_state(
        y_val,
        probabilities
    )

    pr_metric.update_state(
        y_val,
        probabilities
    )

    roc_auc = float(
        roc_metric.result().numpy()
    )

    pr_auc = float(
        pr_metric.result().numpy()
    )

    best["roc_auc"] = roc_auc
    best["pr_auc"] = pr_auc

    default["roc_auc"] = roc_auc
    default["pr_auc"] = pr_auc

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print("\n")
    print("-" * 70)
    print(f"FOLD {fold} VALIDATION RESULTS")
    print("-" * 70)

    print(
        "Selected threshold :",
        best["threshold"]
    )

    print(
        "Accuracy            :",
        best["accuracy"]
    )

    print(
        "Macro-F1            :",
        best["macro_f1"]
    )

    print(
        "Balanced Accuracy   :",
        best["balanced_accuracy"]
    )

    print(
        "ROC-AUC             :",
        best["roc_auc"]
    )

    print(
        "PR-AUC              :",
        best["pr_auc"]
    )

    print(
        "Normal F1           :",
        best["normal_f1"]
    )

    print(
        "Anomaly F1          :",
        best["anomaly_f1"]
    )

    print(
        "\nConfusion matrix:"
    )

    print(
        np.array(
            best["confusion_matrix"]
        )
    )

    # --------------------------------------------------------
    # Store fold result
    # --------------------------------------------------------

    fold_result = {

        "fold": fold,

        "method":
            "controlled_undersampling_focal_loss",

        "focal_alpha": 0.5,

        "focal_gamma": 2.0,

        "sequence_length":
            SEQ_LEN,

        "features_per_event":
            9,

        "training_sequences_original":
            int(train_count),

        "training_sequences_used":
            int(len(y_train)),

        "training_normal":
            int(np.sum(y_train == 0)),

        "training_anomaly":
            int(np.sum(y_train == 1)),

        "validation_sequences":
            int(val_count),

        "validation_normal":
            int(np.sum(y_val == 0)),

        "validation_anomaly":
            int(np.sum(y_val == 1)),

        "best_threshold":
            best,

        "default_threshold":
            default
    }

    results.append(
        fold_result
    )

    # --------------------------------------------------------
    # Save after every fold
    # --------------------------------------------------------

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
        "\nResults saved:",
        RESULT_FILE
    )

    # --------------------------------------------------------
    # Free TensorFlow / NumPy memory
    # --------------------------------------------------------

    del model
    del train_ds
    del val_ds

    del X_train_api
    del X_train_service
    del X_train_struct
    del y_train

    del X_val_api
    del X_val_service
    del X_val_struct
    del y_val

    del probabilities

    gc.collect()

    tf.keras.backend.clear_session()


# ============================================================
# CV SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("5-FOLD CROSS-VALIDATION SUMMARY")
print("=" * 70)

macro_f1_values = []
balanced_values = []
normal_f1_values = []
anomaly_f1_values = []
roc_values = []
pr_values = []

for result in results:

    best = result["best_threshold"]

    macro_f1_values.append(
        best["macro_f1"]
    )

    balanced_values.append(
        best["balanced_accuracy"]
    )

    normal_f1_values.append(
        best["normal_f1"]
    )

    anomaly_f1_values.append(
        best["anomaly_f1"]
    )

    roc_values.append(
        best["roc_auc"]
    )

    pr_values.append(
        best["pr_auc"]
    )

    print(
        f"\nFold {result['fold']}"
    )

    print(
        "Macro-F1:",
        round(
            best["macro_f1"],
            6
        )
    )

    print(
        "Balanced Accuracy:",
        round(
            best["balanced_accuracy"],
            6
        )
    )

    print(
        "Normal F1:",
        round(
            best["normal_f1"],
            6
        )
    )

    print(
        "Anomaly F1:",
        round(
            best["anomaly_f1"],
            6
        )
    )

    print(
        "ROC-AUC:",
        round(
            best["roc_auc"],
            6
        )
    )

    print(
        "PR-AUC:",
        round(
            best["pr_auc"],
            6
        )
    )


# ============================================================
# MEAN ± STD
# ============================================================

print("\n")
print("=" * 70)
print("MEAN ± STD")
print("=" * 70)

def print_mean_std(
    name,
    values
):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    print(
        f"{name:22s}: "
        f"{values.mean():.6f} ± "
        f"{values.std():.6f}"
    )


print_mean_std(
    "Macro-F1",
    macro_f1_values
)

print_mean_std(
    "Balanced Accuracy",
    balanced_values
)

print_mean_std(
    "Normal F1",
    normal_f1_values
)

print_mean_std(
    "Anomaly F1",
    anomaly_f1_values
)

print_mean_std(
    "ROC-AUC",
    roc_values
)

print_mean_std(
    "PR-AUC",
    pr_values
)


# ============================================================
# FINAL TEST REMAINS UNTOUCHED
# ============================================================

print("\n")
print("=" * 70)
print("FINAL TEST SET")
print("=" * 70)

final_test = data.filter(
    F.col("split") == "final_test"
)

final_count = final_test.count()

print(
    "Final-test sequences:",
    final_count
)

print(
    "\nIMPORTANT:"
)

print(
    "The final test set was NOT used "
    "during training, threshold selection, "
    "or cross-validation model selection."
)


# ============================================================
# FINAL
# ============================================================

with open(
    RESULT_FILE,
    "w"
) as f:

    json.dump(
        results,
        f,
        indent=2
    )

print("\n")
print("=" * 70)
print("EXPERIMENT COMPLETE")
print("=" * 70)

print(
    "Results:",
    RESULT_FILE
)

spark.stop()