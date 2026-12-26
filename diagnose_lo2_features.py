import os
import sys
import json
import random
import numpy as np

# ============================================================
# WINDOWS / PYSPARK
# ============================================================

os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["HADOOP_HOME_DIR"] = r"C:\hadoop"
os.environ["hadoop_home_dir"] = r"C:\hadoop"
os.environ["PATH"] = r"C:\hadoop\bin;" + os.environ["PATH"]

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession
from pyspark.sql.functions import col

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)

# ============================================================
# CONFIG
# ============================================================

DATASET_PATH = "lo2_tcn_structured"
CV_SPLIT_PATH = "lo2_cv_split"

RANDOM_SEED = 42

# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

print("=" * 70)
print("LO2 FEATURE DIAGNOSTIC")
print("RANDOM FOREST — FOLD 1")
print("=" * 70)

# ============================================================
# SPARK
# ============================================================

spark = (
    SparkSession.builder
    .appName("LO2FeatureDiagnostic")
    .master("local[2]")
    .config("spark.driver.memory", "4g")
    .config("spark.sql.shuffle.partitions", "8")
    .config("spark.driver.maxResultSize", "2g")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

# ============================================================
# LOAD DATA
# ============================================================

print("\nReading structured dataset...")

df = spark.read.parquet(DATASET_PATH)

print("Total sequences:", df.count())

print("\nReading CV split...")

cv = spark.read.parquet(CV_SPLIT_PATH)

print("CV rows:", cv.count())

print("\nCV schema:")
cv.printSchema()

print("\nCV sample:")
cv.show(15, truncate=False)

# ============================================================
# DETERMINE FOLD-1 RUNS
# ============================================================

print("\nSearching for Fold 1...")

# We already know the CV has a fold column.
# Find rows where fold == 1.
fold1 = cv.filter(col("fold") == 1)

fold1_count = fold1.count()

print("Fold-1 rows:", fold1_count)

if fold1_count == 0:
    raise RuntimeError(
        "Could not find Fold 1 in lo2_cv_split. "
        "Check the CV schema/output above."
    )

# Collect ONLY the 18 run IDs.
val_runs = [
    r["run_id"]
    for r in fold1.select("run_id").collect()
]

print("Validation runs:", len(val_runs))
print("Validation run IDs:", val_runs)

if len(val_runs) == 0:
    raise RuntimeError("Fold 1 contains no run IDs.")

# ============================================================
# RUN-LEVEL TRAIN / VALIDATION SPLIT
# ============================================================

train_df = df.filter(
    ~col("run_id").isin(val_runs)
)

val_df = df.filter(
    col("run_id").isin(val_runs)
)

print("\n" + "=" * 70)
print("FOLD 1 DISTRIBUTION")
print("=" * 70)

train_normal = train_df.filter(
    col("sequence_label") == 0
).count()

train_anomaly = train_df.filter(
    col("sequence_label") == 1
).count()

val_normal = val_df.filter(
    col("sequence_label") == 0
).count()

val_anomaly = val_df.filter(
    col("sequence_label") == 1
).count()

print("Training normal   :", train_normal)
print("Training anomaly  :", train_anomaly)
print("Validation normal :", val_normal)
print("Validation anomaly:", val_anomaly)

if val_normal == 0 or val_anomaly == 0:
    raise RuntimeError(
        "Validation split is invalid. "
        "Both normal and anomaly sequences must be present."
    )

# ============================================================
# IMPORTANT:
# SAMPLE BEFORE COLLECTING
# ============================================================

print("\n" + "=" * 70)
print("SAMPLING DATA")
print("=" * 70)

# We do NOT need all 1.08M training sequences.
#
# Use every normal sequence (~18.8k)
# and the same number of anomaly sequences.
#
# This gives ~37.6k training sequences.
#
# Validation remains completely untouched.

normal_train_df = train_df.filter(
    col("sequence_label") == 0
)

anomaly_train_df = train_df.filter(
    col("sequence_label") == 1
)

# Randomly sample anomaly sequences at the normal/anomaly ratio.
fraction = train_normal / train_anomaly

print("Anomaly sampling fraction:", fraction)

anomaly_sample_df = anomaly_train_df.sample(
    withReplacement=False,
    fraction=fraction,
    seed=RANDOM_SEED
)

balanced_train_df = normal_train_df.unionByName(
    anomaly_sample_df
)

print("\nBalanced training count:",
      balanced_train_df.count())

print("\nBalanced class distribution:")
balanced_train_df.groupBy(
    "sequence_label"
).count().show()

# ============================================================
# COLLECT ONLY MANAGEABLE DATA
# ============================================================

def convert_to_numpy(sdf):

    rows = sdf.select(
        "sequence_label",
        "features"
    ).collect()

    X = np.asarray(
        [r["features"] for r in rows],
        dtype=np.float32
    )

    y = np.asarray(
        [r["sequence_label"] for r in rows],
        dtype=np.int32
    )

    return X, y


print("\nCollecting balanced training data...")

X_train_seq, y_train = convert_to_numpy(
    balanced_train_df
)

print("Training tensor:", X_train_seq.shape)

# ============================================================
# VALIDATION
# ============================================================

print("\nCollecting validation data...")

X_val_seq, y_val = convert_to_numpy(
    val_df
)

print("Validation tensor:", X_val_seq.shape)

# ============================================================
# FLATTEN
# ============================================================

# 32 events × 9 features = 288 features

X_train = X_train_seq.reshape(
    X_train_seq.shape[0],
    -1
)

X_val = X_val_seq.reshape(
    X_val_seq.shape[0],
    -1
)

print("\nFlattened representation:")
print("X_train:", X_train.shape)
print("X_val  :", X_val.shape)

# ============================================================
# RANDOM FOREST
# ============================================================

print("\n" + "=" * 70)
print("TRAINING RANDOM FOREST")
print("=" * 70)

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_leaf=2,
    random_state=RANDOM_SEED,
    n_jobs=-1,
)

model.fit(
    X_train,
    y_train
)

print("Training complete.")

# ============================================================
# VALIDATION PREDICTIONS
# ============================================================

print("\nGenerating validation predictions...")

val_prob = model.predict_proba(X_val)[:, 1]

val_pred = (
    val_prob >= 0.5
).astype(np.int32)

# ============================================================
# METRICS
# ============================================================

roc_auc = roc_auc_score(
    y_val,
    val_prob
)

pr_auc = average_precision_score(
    y_val,
    val_prob
)

accuracy = accuracy_score(
    y_val,
    val_pred
)

balanced_acc = balanced_accuracy_score(
    y_val,
    val_pred
)

precision = precision_score(
    y_val,
    val_pred,
    zero_division=0
)

recall = recall_score(
    y_val,
    val_pred,
    zero_division=0
)

f1 = f1_score(
    y_val,
    val_pred,
    zero_division=0
)

normal_f1 = f1_score(
    y_val,
    val_pred,
    pos_label=0,
    zero_division=0
)

anomaly_f1 = f1_score(
    y_val,
    val_pred,
    pos_label=1,
    zero_division=0
)

cm = confusion_matrix(
    y_val,
    val_pred
)

# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 70)
print("FOLD 1 DIAGNOSTIC RESULTS")
print("=" * 70)

print(f"\nAccuracy          : {accuracy:.6f}")
print(f"Balanced Accuracy : {balanced_acc:.6f}")
print(f"Precision         : {precision:.6f}")
print(f"Recall            : {recall:.6f}")
print(f"F1                : {f1:.6f}")
print(f"Normal F1         : {normal_f1:.6f}")
print(f"Anomaly F1        : {anomaly_f1:.6f}")
print(f"ROC-AUC           : {roc_auc:.6f}")
print(f"PR-AUC            : {pr_auc:.6f}")

print("\nConfusion Matrix:")
print(cm)

# ============================================================
# PROBABILITY SEPARATION
# ============================================================

normal_probs = val_prob[y_val == 0]
anomaly_probs = val_prob[y_val == 1]

print("\n" + "=" * 70)
print("PROBABILITY SEPARATION")
print("=" * 70)

print("\nNormal probability:")
print("Mean  :", float(np.mean(normal_probs)))
print("Median:", float(np.median(normal_probs)))
print("Std   :", float(np.std(normal_probs)))

print("\nAnomaly probability:")
print("Mean  :", float(np.mean(anomaly_probs)))
print("Median:", float(np.median(anomaly_probs)))
print("Std   :", float(np.std(anomaly_probs)))

# ============================================================
# FEATURE IMPORTANCE
# ============================================================

importance = model.feature_importances_

importance_2d = importance.reshape(
    32,
    9
)

feature_names = [
    "api_id",
    "service_id",
    "path_depth",
    "component_count",
    "has_uuid",
    "has_none",
    "has_invalid_client_id",
    "has_invalid_service_id",
    "has_AAAAAA",
]

global_importance = np.mean(
    importance_2d,
    axis=0
)

print("\n" + "=" * 70)
print("FEATURE IMPORTANCE")
print("=" * 70)

for name, value in sorted(
    zip(feature_names, global_importance),
    key=lambda x: x[1],
    reverse=True
):
    print(
        f"{name:30s}: {value:.8f}"
    )

# ============================================================
# SAVE RESULTS
# ============================================================

results = {
    "fold": 1,
    "model": "RandomForest",
    "train_normal": int(np.sum(y_train == 0)),
    "train_anomaly": int(np.sum(y_train == 1)),
    "validation_normal": int(np.sum(y_val == 0)),
    "validation_anomaly": int(np.sum(y_val == 1)),
    "accuracy": float(accuracy),
    "balanced_accuracy": float(balanced_acc),
    "precision": float(precision),
    "recall": float(recall),
    "f1": float(f1),
    "normal_f1": float(normal_f1),
    "anomaly_f1": float(anomaly_f1),
    "roc_auc": float(roc_auc),
    "pr_auc": float(pr_auc),
    "confusion_matrix": cm.tolist(),
    "feature_importance": {
        name: float(value)
        for name, value in zip(
            feature_names,
            global_importance
        )
    }
}

with open(
    "lo2_feature_diagnostic_fold1.json",
    "w"
) as f:
    json.dump(
        results,
        f,
        indent=2
    )

print("\nResults saved to:")
print("lo2_feature_diagnostic_fold1.json")

spark.stop()

print("\n" + "=" * 70)
print("DIAGNOSTIC COMPLETE")
print("=" * 70)