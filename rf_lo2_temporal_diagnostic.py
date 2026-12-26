import os
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


# ============================================================
# CONFIG
# ============================================================

INPUT = "lo2_temporal_interactions.csv"

RANDOM_STATE = 42

# With only 5 runs available in this diagnostic:
# 3 runs -> training
# 2 runs -> completely unseen test
TRAIN_RUN_COUNT = 3

# Maximum number of normal/anomaly training samples.
# We balance the TRAINING SET ONLY.
MAX_TRAIN_PER_CLASS = 60000

# RF configuration
N_ESTIMATORS = 250
MAX_DEPTH = 18
MIN_SAMPLES_LEAF = 5
N_JOBS = -1


# ============================================================
# LOAD
# ============================================================

print("=" * 80)
print("LO2 TEMPORAL RANDOM FOREST DIAGNOSTIC")
print("=" * 80)

print("\nInput:", INPUT)

if not os.path.exists(INPUT):
    raise FileNotFoundError(
        f"Cannot find {INPUT}"
    )

print("\nLoading...")

df = pd.read_csv(
    INPUT,
    low_memory=False
)

print(
    f"Loaded {len(df):,} rows"
)


# ============================================================
# BASIC CHECKS
# ============================================================

required_columns = [
    "run_id",
    "test_type",
    "label",
    "service",
]

missing = [
    c
    for c in required_columns
    if c not in df.columns
]

if missing:

    raise RuntimeError(
        "Missing required columns: "
        + ", ".join(missing)
    )


print("\nRuns:")

run_counts = (
    df.groupby("run_id")
    .size()
    .sort_index()
)

for run_id, count in run_counts.items():

    print(
        f"  {run_id}: {count:,}"
    )


print("\nLabels:")

print(
    df["label"]
    .value_counts()
    .sort_index()
)


# ============================================================
# RUN-LEVEL SPLIT
# ============================================================

runs = sorted(
    df["run_id"]
    .unique()
)

if len(runs) < 5:

    raise RuntimeError(
        "Need at least 5 complete runs "
        "for this diagnostic."
    )


rng = np.random.RandomState(
    RANDOM_STATE
)

shuffled_runs = runs.copy()

rng.shuffle(
    shuffled_runs
)

train_runs = shuffled_runs[
    :TRAIN_RUN_COUNT
]

test_runs = shuffled_runs[
    TRAIN_RUN_COUNT:
]


print("\n" + "=" * 80)
print("RUN-LEVEL SPLIT")
print("=" * 80)

print("\nTraining runs:")

for r in train_runs:
    print(" ", r)

print("\nUnseen test runs:")

for r in test_runs:
    print(" ", r)


# ============================================================
# SPLIT DATA
# ============================================================

train_df = df[
    df["run_id"].isin(train_runs)
].copy()

test_df = df[
    df["run_id"].isin(test_runs)
].copy()


print("\nTraining rows:")
print(
    f"{len(train_df):,}"
)

print("Test rows:")
print(
    f"{len(test_df):,}"
)


# ============================================================
# VERIFY BOTH CLASSES
# ============================================================

print("\nTraining labels:")

print(
    train_df["label"]
    .value_counts()
    .sort_index()
)

print("\nTest labels:")

print(
    test_df["label"]
    .value_counts()
    .sort_index()
)


for name, part in [
    ("training", train_df),
    ("test", test_df)
]:

    if part["label"].nunique() < 2:

        raise RuntimeError(
            f"{name} split does not contain "
            "both classes."
        )


# ============================================================
# BALANCE TRAINING ONLY
# ============================================================

print("\n" + "=" * 80)
print("BALANCING TRAINING DATA")
print("=" * 80)


normal_train = train_df[
    train_df["label"] == 0
]

anomaly_train = train_df[
    train_df["label"] == 1
]


normal_n = min(
    len(normal_train),
    MAX_TRAIN_PER_CLASS
)

anomaly_n = min(
    len(anomaly_train),
    MAX_TRAIN_PER_CLASS
)

# To guarantee 1:1
sample_n = min(
    normal_n,
    anomaly_n
)


normal_sample = normal_train.sample(
    n=sample_n,
    random_state=RANDOM_STATE
)

anomaly_sample = anomaly_train.sample(
    n=sample_n,
    random_state=RANDOM_STATE
)


train_balanced = pd.concat(
    [
        normal_sample,
        anomaly_sample
    ],
    ignore_index=True
)


train_balanced = train_balanced.sample(
    frac=1.0,
    random_state=RANDOM_STATE
).reset_index(drop=True)


print(
    "\nBalanced training rows:",
    f"{len(train_balanced):,}"
)

print(
    train_balanced["label"]
    .value_counts()
    .sort_index()
)


# ============================================================
# FEATURE SELECTION
# ============================================================

# IMPORTANT:
#
# run_id     -> NEVER a feature
# test_type  -> NEVER a feature
# label      -> target
#
# raw api_path is intentionally excluded because it has
# extremely high cardinality and previously produced millions
# of unique values.
#
# error_message is also excluded because it can be extremely
# high-cardinality and may encode the anomaly test directly.

categorical_features = [

    "service",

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


numeric_features = [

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

    "delta_prev",

    "delta_next",

    "prev_status_code",

    "prev_error_flag",

    "prev_exception_flag",

    "prev_validation_flag",

    "next_status_code",

    "next_error_flag",

    "next_exception_flag",

    "next_validation_flag",

    "api_changed_prev",

    "api_changed_next",

    "handler_changed_prev",

    "exception_transition_prev",

    "error_transition_prev",

    "status_error_transition",

    "local_error_density",

    "local_exception_density",

    "local_validation_density",

    "local_event_count",

    "local_time_span",
]


# Keep only features actually present
categorical_features = [
    c for c in categorical_features
    if c in train_balanced.columns
]

numeric_features = [
    c for c in numeric_features
    if c in train_balanced.columns
]


feature_columns = (
    categorical_features
    +
    numeric_features
)


print("\nCategorical features:")
for c in categorical_features:
    print(" ", c)


print("\nNumeric features:")
for c in numeric_features:
    print(" ", c)


print(
    "\nTotal model features before encoding:",
    len(feature_columns)
)


# ============================================================
# X / y
# ============================================================

X_train = train_balanced[
    feature_columns
].copy()

y_train = train_balanced[
    "label"
].astype(int)


X_test = test_df[
    feature_columns
].copy()

y_test = test_df[
    "label"
].astype(int)


# ============================================================
# CLEAN CATEGORICAL FEATURES
# ============================================================

for col in categorical_features:

    X_train[col] = (
        X_train[col]
        .fillna("")
        .astype(str)
    )

    X_test[col] = (
        X_test[col]
        .fillna("")
        .astype(str)
    )


# ============================================================
# CLEAN NUMERIC FEATURES
# ============================================================

for col in numeric_features:

    X_train[col] = pd.to_numeric(
        X_train[col],
        errors="coerce"
    )

    X_test[col] = pd.to_numeric(
        X_test[col],
        errors="coerce"
    )


# ============================================================
# PREPROCESSOR
# ============================================================

print("\nBuilding preprocessing pipeline...")


categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),

        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=5,
                sparse_output=True
            )
        )
    ]
)


numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        )
    ]
)


preprocessor = ColumnTransformer(
    transformers=[

        (
            "categorical",
            categorical_pipeline,
            categorical_features
        ),

        (
            "numeric",
            numeric_pipeline,
            numeric_features
        ),
    ],

    remainder="drop"
)


# ============================================================
# TRANSFORM
# ============================================================

print("\nFitting encoder on training data...")

X_train_encoded = preprocessor.fit_transform(
    X_train
)

print(
    "Encoded training shape:",
    X_train_encoded.shape
)


print("\nTransforming unseen test data...")

X_test_encoded = preprocessor.transform(
    X_test
)

print(
    "Encoded test shape:",
    X_test_encoded.shape
)


# ============================================================
# RANDOM FOREST
# ============================================================

print("\n" + "=" * 80)
print("TRAINING RANDOM FOREST")
print("=" * 80)


model = RandomForestClassifier(

    n_estimators=N_ESTIMATORS,

    max_depth=MAX_DEPTH,

    min_samples_leaf=MIN_SAMPLES_LEAF,

    class_weight=None,

    random_state=RANDOM_STATE,

    n_jobs=N_JOBS,

    max_features="sqrt",
)


print("\nConfiguration:")

print(
    "  Trees:",
    N_ESTIMATORS
)

print(
    "  Max depth:",
    MAX_DEPTH
)

print(
    "  Min samples leaf:",
    MIN_SAMPLES_LEAF
)


model.fit(
    X_train_encoded,
    y_train
)


print("\nTraining complete.")


# ============================================================
# PREDICTION
# ============================================================

print("\nGenerating predictions...")

y_probability = model.predict_proba(
    X_test_encoded
)[:, 1]


y_pred = (
    y_probability >= 0.5
).astype(int)


# ============================================================
# METRICS
# ============================================================

print("\n" + "=" * 80)
print("RESULTS ON COMPLETELY UNSEEN RUNS")
print("=" * 80)


roc_auc = roc_auc_score(
    y_test,
    y_probability
)


pr_auc = average_precision_score(
    y_test,
    y_probability
)


balanced_acc = balanced_accuracy_score(
    y_test,
    y_pred
)


macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)


normal_f1 = f1_score(
    y_test,
    y_pred,
    pos_label=0,
    zero_division=0
)


anomaly_f1 = f1_score(
    y_test,
    y_pred,
    pos_label=1,
    zero_division=0
)


print(
    f"\nROC-AUC           : {roc_auc:.6f}"
)

print(
    f"PR-AUC            : {pr_auc:.6f}"
)

print(
    f"Balanced Accuracy : {balanced_acc:.6f}"
)

print(
    f"Macro-F1          : {macro_f1:.6f}"
)

print(
    f"Normal F1         : {normal_f1:.6f}"
)

print(
    f"Anomaly F1        : {anomaly_f1:.6f}"
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred
)


print("\nConfusion Matrix:")

print(cm)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "Normal",
            "Anomaly"
        ],
        digits=6,
        zero_division=0
    )
)


# ============================================================
# PROBABILITY DISTRIBUTION
# ============================================================

print("\nProbability statistics:")

print(
    pd.Series(
        y_probability
    ).describe()
)


# ============================================================
# TEST PERFORMANCE BY RUN
# ============================================================

print("\n" + "=" * 80)
print("PER-RUN PERFORMANCE")
print("=" * 80)


for run in test_runs:

    mask = (
        test_df["run_id"]
        == run
    )

    run_y = y_test[
        mask.to_numpy()
    ]

    run_prob = y_probability[
        mask.to_numpy()
    ]

    run_pred = y_pred[
        mask.to_numpy()
    ]


    if len(
        np.unique(run_y)
    ) < 2:

        print(
            f"\n{run}: "
            "only one class"
        )

        continue


    run_auc = roc_auc_score(
        run_y,
        run_prob
    )

    run_balanced = (
        balanced_accuracy_score(
            run_y,
            run_pred
        )
    )

    run_f1 = f1_score(
        run_y,
        run_pred,
        average="macro",
        zero_division=0
    )


    print(
        f"\n{run}"
    )

    print(
        f"  Rows              : {len(run_y):,}"
    )

    print(
        f"  ROC-AUC           : {run_auc:.6f}"
    )

    print(
        f"  Balanced Accuracy : {run_balanced:.6f}"
    )

    print(
        f"  Macro-F1          : {run_f1:.6f}"
    )


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 80)
print("TOP FEATURE IMPORTANCES")
print("=" * 80)


try:

    feature_names = (
        preprocessor
        .get_feature_names_out()
    )


    importances = (
        model.feature_importances_
    )


    importance_df = pd.DataFrame({

        "feature": feature_names,

        "importance": importances

    }).sort_values(
        "importance",
        ascending=False
    )


    print(
        importance_df.head(30)
        .to_string(index=False)
    )


    importance_df.to_csv(
        "lo2_rf_feature_importance.csv",
        index=False
    )


    print(
        "\nSaved: "
        "lo2_rf_feature_importance.csv"
    )


except Exception as e:

    print(
        "\nCould not extract "
        "feature importance:",
        repr(e)
    )


# ============================================================
# SAVE PREDICTIONS
# ============================================================

predictions = test_df[
    [
        "run_id",
        "test_type",
        "service",
        "label",
    ]
].copy()


predictions["probability"] = (
    y_probability
)

predictions["prediction"] = (
    y_pred
)


predictions.to_csv(
    "lo2_rf_temporal_predictions.csv",
    index=False
)


print(
    "\nSaved: "
    "lo2_rf_temporal_predictions.csv"
)


# ============================================================
# FINAL INTERPRETATION
# ============================================================

print("\n" + "=" * 80)
print("DIAGNOSTIC INTERPRETATION")
print("=" * 80)


if roc_auc < 0.55:

    print(
        "\nROC-AUC is close to random."
    )

    print(
        "The current temporal representation "
        "does not provide strong evidence of "
        "generalizable anomaly discrimination."
    )

elif roc_auc < 0.70:

    print(
        "\nROC-AUC shows weak-to-moderate signal."
    )

    print(
        "The temporal representation may contain "
        "useful information, but further feature "
        "engineering is required before TCN training."
    )

else:

    print(
        "\nROC-AUC shows meaningful signal."
    )

    print(
        "Proceed to TCN sequence construction "
        "using this representation."
    )


print("\n" + "=" * 80)
print("RF DIAGNOSTIC COMPLETE")
print("=" * 80)