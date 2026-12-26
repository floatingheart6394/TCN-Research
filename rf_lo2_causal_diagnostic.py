import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ============================================================
# CONFIG
# ============================================================

INPUT_FILE = r"D:\Reshma\light-oauth2-logs\light-oauth2-logs\lo2_causal_final.csv"

TRAIN_RUNS = [
    "oauth2_logs_LO2_run_1738747253",
    "oauth2_logs_LO2_run_1739386801",
    "oauth2_logs_LO2_run_1739349884"
]

TEST_RUNS = [
    "oauth2_logs_LO2_run_1738661358",
    "oauth2_logs_LO2_run_1739376001"
]

RANDOM_STATE = 42

# ============================================================
# LOAD
# ============================================================

print("=" * 70)
print("LO2 CAUSAL RANDOM FOREST DIAGNOSTIC")
print("=" * 70)

print("\nLoading dataset...")

df = pd.read_csv(INPUT_FILE)

print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")

# ============================================================
# RUN SPLIT
# ============================================================

train_df = df[
    df["run_id"].isin(TRAIN_RUNS)
].copy()

test_df = df[
    df["run_id"].isin(TEST_RUNS)
].copy()

print("\nRun-level split")

print(
    f"Training rows: {len(train_df):,}"
)

print(
    f"Testing rows:  {len(test_df):,}"
)

print("\nTraining runs:")
for r in TRAIN_RUNS:
    print(" ", r)

print("\nTesting runs:")
for r in TEST_RUNS:
    print(" ", r)

# ============================================================
# LABEL DISTRIBUTION
# ============================================================

print("\nTraining labels:")
print(
    train_df["label"]
    .value_counts()
    .sort_index()
)

print("\nTesting labels:")
print(
    test_df["label"]
    .value_counts()
    .sort_index()
)

# ============================================================
# BALANCE TRAINING ONLY
# ============================================================

normal_train = train_df[
    train_df["label"] == 0
]

anomaly_train = train_df[
    train_df["label"] == 1
]

n_normal = len(normal_train)

print("\nBalancing training data:")
print(
    f"Normal available: {n_normal:,}"
)

balanced_anomaly = anomaly_train.sample(
    n=n_normal,
    random_state=RANDOM_STATE
)

balanced_train = pd.concat(
    [
        normal_train,
        balanced_anomaly
    ],
    ignore_index=True
)

balanced_train = balanced_train.sample(
    frac=1.0,
    random_state=RANDOM_STATE
).reset_index(drop=True)

print(
    f"Balanced normal:  "
    f"{(balanced_train['label'] == 0).sum():,}"
)

print(
    f"Balanced anomaly: "
    f"{(balanced_train['label'] == 1).sum():,}"
)

# ============================================================
# DROP NON-MODEL COLUMNS
# ============================================================

DROP_COLUMNS = [
    "run_id",
    "test_type",
    "label",
    "timestamp",

    # Raw/high-cardinality textual fields
    "normalized_api_path",
    "api_category",

    # Raw messages are not used
    "exception_type",
    "error_code",

    # Previous high-cardinality textual values
    "prev_normalized_api_path",
    "prev_handler",
    "prev_exception_type",
    "prev_error_code"
]

DROP_COLUMNS = [
    c for c in DROP_COLUMNS
    if c in balanced_train.columns
]

X_train = balanced_train.drop(
    columns=DROP_COLUMNS
)

y_train = balanced_train["label"]

X_test = test_df.drop(
    columns=DROP_COLUMNS
)

y_test = test_df["label"]

# ============================================================
# HANDLE CATEGORICAL FEATURES
# ============================================================

categorical_features = X_train.select_dtypes(
    include=["object"]
).columns.tolist()

numeric_features = [
    c for c in X_train.columns
    if c not in categorical_features
]

print("\nModel features:")
print(
    f"Categorical: {len(categorical_features)}"
)

print(
    f"Numeric:     {len(numeric_features)}"
)

print(
    f"Total raw features: {len(X_train.columns)}"
)

print("\nCategorical features:")
for c in categorical_features:
    print(" ", c)

# ============================================================
# PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore"
            ),
            categorical_features
        ),
        (
            "num",
            "passthrough",
            numeric_features
        )
    ]
)

print("\nFitting encoder...")

X_train_encoded = preprocessor.fit_transform(
    X_train
)

print(
    f"Encoded training shape: "
    f"{X_train_encoded.shape}"
)

print("\nTransforming test data...")

X_test_encoded = preprocessor.transform(
    X_test
)

print(
    f"Encoded testing shape: "
    f"{X_test_encoded.shape}"
)

# ============================================================
# RANDOM FOREST
# ============================================================

print("\nTraining Random Forest...")

rf = RandomForestClassifier(
    n_estimators=250,
    max_depth=18,
    min_samples_leaf=5,
    class_weight=None,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

rf.fit(
    X_train_encoded,
    y_train
)

print("Training complete.")

# ============================================================
# PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

y_prob = rf.predict_proba(
    X_test_encoded
)[:, 1]

y_pred = (
    y_prob >= 0.5
).astype(int)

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
# RESULTS
# ============================================================

print("\n" + "=" * 70)
print("CAUSAL RF RESULTS")
print("=" * 70)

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

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "Normal",
            "Anomaly"
        ],
        digits=6
    )
)

# ============================================================
# PROBABILITY DISTRIBUTION
# ============================================================

print("\nProbability statistics:")

print(
    f"Min:    {y_prob.min():.6f}"
)

print(
    f"Max:    {y_prob.max():.6f}"
)

print(
    f"Mean:   {y_prob.mean():.6f}"
)

print(
    f"Std:    {y_prob.std():.6f}"
)

# ============================================================
# FEATURE IMPORTANCE
# ============================================================

print("\nCalculating feature importance...")

feature_names = (
    preprocessor
    .get_feature_names_out()
)

importances = rf.feature_importances_

importance_df = pd.DataFrame(
    {
        "feature": feature_names,
        "importance": importances
    }
)

importance_df = importance_df.sort_values(
    "importance",
    ascending=False
)

print("\nTop 25 features:")

print(
    importance_df.head(25).to_string(
        index=False
    )
)

# ============================================================
# SAVE FEATURE IMPORTANCE
# ============================================================

importance_file = (
    r"D:\Reshma\light-oauth2-logs"
    r"\light-oauth2-logs"
    r"\lo2_rf_causal_feature_importance.csv"
)

importance_df.to_csv(
    importance_file,
    index=False
)

print(
    f"\nFeature importance saved:\n"
    f"{importance_file}"
)

# ============================================================
# PER-RUN RESULTS
# ============================================================

print("\n" + "=" * 70)
print("PER-RUN RESULTS")
print("=" * 70)

for run in TEST_RUNS:

    mask = (
        test_df["run_id"] == run
    )

    y_run = y_test[mask]
    p_run = y_prob[mask]

    pred_run = (
        p_run >= 0.5
    ).astype(int)

    if y_run.nunique() > 1:

        run_auc = roc_auc_score(
            y_run,
            p_run
        )

        run_balanced = balanced_accuracy_score(
            y_run,
            pred_run
        )

        run_f1 = f1_score(
            y_run,
            pred_run,
            average="macro"
        )

        print(
            f"\n{run}"
        )

        print(
            f"  Rows:              {mask.sum():,}"
        )

        print(
            f"  ROC-AUC:           {run_auc:.6f}"
        )

        print(
            f"  Balanced Accuracy: {run_balanced:.6f}"
        )

        print(
            f"  Macro-F1:          {run_f1:.6f}"
        )

# ============================================================
# SAVE PREDICTIONS
# ============================================================

prediction_file = (
    r"D:\Reshma\light-oauth2-logs"
    r"\light-oauth2-logs"
    r"\lo2_rf_causal_predictions.csv"
)

prediction_output = test_df[
    [
        "run_id",
        "test_type",
        "service",
        "label"
    ]
].copy()

prediction_output["probability"] = y_prob

prediction_output["prediction"] = y_pred

prediction_output.to_csv(
    prediction_file,
    index=False
)

print(
    f"\nPredictions saved:\n"
    f"{prediction_file}"
)

# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 70)
print("CAUSAL RF DIAGNOSTIC COMPLETE")
print("=" * 70)