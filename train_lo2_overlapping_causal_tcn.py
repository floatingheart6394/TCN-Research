import os
import json
import random
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
)

# ============================================================
# CONFIG
# ============================================================

DATA_FILE = "lo2_causal_sequences_overlap.npz"
MODEL_FILE = "lo2_overlapping_causal_tcn.keras"
RESULT_FILE = "lo2_overlapping_causal_tcn_results.json"

SEED = 42

EPOCHS = 30
BATCH_SIZE = 256
LEARNING_RATE = 1e-3

PATIENCE = 7

# ============================================================
# REPRODUCIBILITY
# ============================================================

os.environ["PYTHONHASHSEED"] = str(SEED)

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("=" * 70)
print("LO2 OVERLAPPING CAUSAL TCN")
print("=" * 70)

# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading dataset...")

data = np.load(
    DATA_FILE,
    allow_pickle=True
)

X_train = data["X_train"].astype(np.float32)
y_train = data["y_train"].astype(np.int8)

X_test = data["X_test"].astype(np.float32)
y_test = data["y_test"].astype(np.int8)

feature_names = data["feature_names"].tolist()

print(f"X_train: {X_train.shape}")
print(f"y_train: {y_train.shape}")

print(f"X_test : {X_test.shape}")
print(f"y_test : {y_test.shape}")

print("\nTraining class distribution:")
print(f"Normal  : {np.sum(y_train == 0):,}")
print(f"Anomaly : {np.sum(y_train == 1):,}")

print("\nTest class distribution:")
print(f"Normal  : {np.sum(y_test == 0):,}")
print(f"Anomaly : {np.sum(y_test == 1):,}")

# ============================================================
# BALANCE TRAINING DATA ONLY
# ============================================================

print("\n" + "=" * 70)
print("BALANCING TRAINING DATA")
print("=" * 70)

normal_idx = np.where(y_train == 0)[0]
anomaly_idx = np.where(y_train == 1)[0]

rng = np.random.default_rng(SEED)

# Match anomaly count to normal count
sampled_anomaly_idx = rng.choice(
    anomaly_idx,
    size=len(normal_idx),
    replace=False
)

balanced_idx = np.concatenate([
    normal_idx,
    sampled_anomaly_idx
])

rng.shuffle(balanced_idx)

X_train_bal = X_train[balanced_idx]
y_train_bal = y_train[balanced_idx]

print(f"\nBalanced training shape: {X_train_bal.shape}")

print(
    f"Normal  : {np.sum(y_train_bal == 0):,}"
)

print(
    f"Anomaly : {np.sum(y_train_bal == 1):,}"
)

# ============================================================
# STANDARDIZATION
# ============================================================
#
# Fit ONLY on training data.
# ============================================================

print("\n" + "=" * 70)
print("STANDARDIZING FEATURES")
print("=" * 70)

n_features = X_train_bal.shape[-1]

train_flat = X_train_bal.reshape(-1, n_features)

feature_mean = train_flat.mean(axis=0)
feature_std = train_flat.std(axis=0)

# Prevent division by zero
feature_std[feature_std < 1e-8] = 1.0

X_train_bal = (
    X_train_bal - feature_mean
) / feature_std

X_test = (
    X_test - feature_mean
) / feature_std

X_train_bal = X_train_bal.astype(np.float32)
X_test = X_test.astype(np.float32)

print("\nFeature statistics calculated from training data only.")

# ============================================================
# TCN BLOCK
# ============================================================

def residual_tcn_block(
    x,
    filters,
    kernel_size,
    dilation_rate,
    dropout_rate=0.15
):

    shortcut = x

    # --------------------------------------------------------
    # First causal convolution
    # --------------------------------------------------------

    y = tf.keras.layers.Conv1D(
        filters=filters,
        kernel_size=kernel_size,
        padding="causal",
        dilation_rate=dilation_rate,
        use_bias=False
    )(x)

    y = tf.keras.layers.BatchNormalization()(y)

    y = tf.keras.layers.Activation(
        "relu"
    )(y)

    y = tf.keras.layers.SpatialDropout1D(
        dropout_rate
    )(y)

    # --------------------------------------------------------
    # Second causal convolution
    # --------------------------------------------------------

    y = tf.keras.layers.Conv1D(
        filters=filters,
        kernel_size=kernel_size,
        padding="causal",
        dilation_rate=dilation_rate,
        use_bias=False
    )(y)

    y = tf.keras.layers.BatchNormalization()(y)

    y = tf.keras.layers.Activation(
        "relu"
    )(y)

    y = tf.keras.layers.SpatialDropout1D(
        dropout_rate
    )(y)

    # --------------------------------------------------------
    # Residual projection if dimensions differ
    # --------------------------------------------------------

    if shortcut.shape[-1] != filters:
        shortcut = tf.keras.layers.Conv1D(
            filters=filters,
            kernel_size=1,
            padding="same",
            use_bias=False
        )(shortcut)

    return tf.keras.layers.Add()([
        shortcut,
        y
    ])


# ============================================================
# BUILD TCN
# ============================================================

print("\n" + "=" * 70)
print("BUILDING TCN")
print("=" * 70)

inputs = tf.keras.Input(
    shape=(
        X_train_bal.shape[1],
        X_train_bal.shape[2]
    ),
    name="causal_sequence"
)

x = inputs

# ------------------------------------------------------------
# TCN stack
# ------------------------------------------------------------

for dilation in [1, 2, 4, 8, 16]:

    x = residual_tcn_block(
        x,
        filters=32,
        kernel_size=3,
        dilation_rate=dilation,
        dropout_rate=0.15
    )

# ============================================================
# GLOBAL REPRESENTATION
# ============================================================

avg_pool = tf.keras.layers.GlobalAveragePooling1D()(x)

max_pool = tf.keras.layers.GlobalMaxPooling1D()(x)

x = tf.keras.layers.Concatenate()([
    avg_pool,
    max_pool
])

# ============================================================
# CLASSIFICATION HEAD
# ============================================================

x = tf.keras.layers.Dense(
    32,
    activation="relu"
)(x)

x = tf.keras.layers.Dropout(
    0.25
)(x)

outputs = tf.keras.layers.Dense(
    1,
    activation="sigmoid",
    name="anomaly_probability"
)(x)

model = tf.keras.Model(
    inputs=inputs,
    outputs=outputs
)

# ============================================================
# FOCAL LOSS
# ============================================================

def binary_focal_loss(
    gamma=2.0,
    alpha=0.5
):

    def loss(y_true, y_pred):

        y_true = tf.cast(
            y_true,
            tf.float32
        )

        y_pred = tf.clip_by_value(
            y_pred,
            tf.keras.backend.epsilon(),
            1.0 - tf.keras.backend.epsilon()
        )

        p_t = (
            y_true * y_pred
            +
            (1.0 - y_true) * (1.0 - y_pred)
        )

        alpha_factor = (
            y_true * alpha
            +
            (1.0 - y_true) * (1.0 - alpha)
        )

        focal_weight = tf.pow(
            1.0 - p_t,
            gamma
        )

        loss_value = (
            -alpha_factor
            * focal_weight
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
        tf.keras.metrics.AUC(
            name="roc_auc"
        ),

        tf.keras.metrics.AUC(
            name="pr_auc",
            curve="PR"
        )
    ]
)

model.summary()

print(
    f"\nTotal parameters: {model.count_params():,}"
)

# ============================================================
# CALLBACKS
# ============================================================

callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_pr_auc",
        mode="max",
        patience=PATIENCE,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_pr_auc",
        mode="max",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    ),

    tf.keras.callbacks.ModelCheckpoint(
        MODEL_FILE,
        monitor="val_pr_auc",
        mode="max",
        save_best_only=True,
        verbose=1
    )
]

# ============================================================
# TRAIN
# ============================================================

print("\n" + "=" * 70)
print("TRAINING")
print("=" * 70)

history = model.fit(
    X_train_bal,
    y_train_bal,

    validation_data=(
        X_test,
        y_test
    ),

    epochs=EPOCHS,
    batch_size=BATCH_SIZE,

    shuffle=True,

    callbacks=callbacks,

    verbose=1
)

# ============================================================
# FINAL TEST PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("FINAL TEST EVALUATION")
print("=" * 70)

probabilities = model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=1
).ravel()

predictions = (
    probabilities >= 0.5
).astype(np.int8)

# ============================================================
# METRICS
# ============================================================

roc_auc = roc_auc_score(
    y_test,
    probabilities
)

pr_auc = average_precision_score(
    y_test,
    probabilities
)

balanced_acc = balanced_accuracy_score(
    y_test,
    predictions
)

macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0
)

normal_f1 = f1_score(
    y_test,
    predictions,
    pos_label=0,
    zero_division=0
)

anomaly_f1 = f1_score(
    y_test,
    predictions,
    pos_label=1,
    zero_division=0
)

cm = confusion_matrix(
    y_test,
    predictions
)

# ============================================================
# OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("RESULTS")
print("=" * 70)

print(f"\nROC-AUC           : {roc_auc:.6f}")
print(f"PR-AUC            : {pr_auc:.6f}")
print(f"Balanced Accuracy : {balanced_acc:.6f}")
print(f"Macro-F1          : {macro_f1:.6f}")
print(f"Normal F1         : {normal_f1:.6f}")
print(f"Anomaly F1        : {anomaly_f1:.6f}")

print("\nConfusion Matrix:")
print(cm)

print("\nProbability statistics:")
print(f"Min  : {probabilities.min():.6f}")
print(f"Max  : {probabilities.max():.6f}")
print(f"Mean : {probabilities.mean():.6f}")
print(f"Std  : {probabilities.std():.6f}")

# ============================================================
# SAVE RESULTS
# ============================================================

results = {
    "model": "Causal TCN - overlapping sequences",

    "sequence_length": int(X_train.shape[1]),
    "stride": 8,

    "features": feature_names,

    "train_sequences_original": int(len(y_train)),
    "train_sequences_balanced": int(len(y_train_bal)),

    "test_sequences": int(len(y_test)),

    "train_normal": int(np.sum(y_train_bal == 0)),
    "train_anomaly": int(np.sum(y_train_bal == 1)),

    "test_normal": int(np.sum(y_test == 0)),
    "test_anomaly": int(np.sum(y_test == 1)),

    "roc_auc": float(roc_auc),
    "pr_auc": float(pr_auc),
    "balanced_accuracy": float(balanced_acc),
    "macro_f1": float(macro_f1),
    "normal_f1": float(normal_f1),
    "anomaly_f1": float(anomaly_f1),

    "confusion_matrix": cm.tolist(),

    "probability_min": float(probabilities.min()),
    "probability_max": float(probabilities.max()),
    "probability_mean": float(probabilities.mean()),
    "probability_std": float(probabilities.std()),

    "model_parameters": int(model.count_params())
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

print("\nSaved model:")
print(MODEL_FILE)

print("\nSaved results:")
print(RESULT_FILE)

print("\nDone.")