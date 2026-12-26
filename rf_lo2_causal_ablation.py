# rf_lo2_causal_ablation.py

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
    confusion_matrix
)

# ============================================================
# CONFIG
# ============================================================

INPUT_FILE = (
    r"D:\Reshma\light-oauth2-logs"
    r"\light-oauth2-logs"
    r"\lo2_causal_final.csv"
)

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
# FEATURE GROUPS
# ============================================================

API_FEATURES = [
    "service",
    "http_method",
    "log_level",
    "handler",

    "path_depth",
    "path_has_uuid",
    "path_has_none",
    "path_has_invalid_client",
    "path_has_invalid_service",
    "path_has_AAAAAA",

    "prev_service",
    "prev_http_method",

    "api_changed_prev",
    "handler_changed_prev"
]

TEMPORAL_FEATURES = [
    "delta_prev",

    "past_event_count",
    "past_time_span",

    "past_error_density",
    "past_exception_density",
    "past_validation_density",

    "past_error_count",
    "past_exception_count",
    "past_validation_count"
]

ERROR_FEATURES = [
    "status_code",

    "error_flag",
    "exception_flag",

    "authentication_success",
    "authentication_failure",
    "validation_flag",

    "prev_status_code",

    "prev_error_flag",
    "prev_exception_flag",
    "prev_validation_flag",

    "exception_transition_prev",
    "error_transition_prev",
    "status_error_transition",

    "current_error_after_clean",
    "current_exception_after_clean",
    "current_validation_after_error"
]

ALL_FEATURES = sorted(
    set(
        API_FEATURES
        + TEMPORAL_FEATURES
        + ERROR_FEATURES
    )
)

FEATURE_GROUPS = {
    "API_SEQUENCE": API_FEATURES,
    "TEMPORAL": TEMPORAL_FEATURES,
    "ERROR_VALIDATION": ERROR_FEATURES,
    "ALL_CAUSAL": ALL_FEATURES
}

# ============================================================
# LOAD DATA
# ============================================================

print("=" * 75)
print("LO2 CAUSAL FEATURE ABLATION")
print("=" * 75)

print("\nLoading dataset...")

df = pd.read_csv(INPUT_FILE)

print(
    f"Rows: {len(df):,}"
)

print(
    f"Columns: {len(df.columns)}"
)

# ============================================================
# RUN-LEVEL SPLIT
# ============================================================

train_df = df[
    df["run_id"].isin(TRAIN_RUNS)
].copy()

test_df = df[
    df["run_id"].isin(TEST_RUNS)
].copy()

print("\n" + "=" * 75)
print("RUN-LEVEL SPLIT")
print("=" * 75)

print(
    f"\nTraining rows: {len(train_df):,}"
)

print(
    f"Testing rows:  {len(test_df):,}"
)

print("\nTraining runs:")

for run in TRAIN_RUNS:
    print(" ", run)

print("\nTesting runs:")

for run in TEST_RUNS:
    print(" ", run)

# ============================================================
# BALANCE TRAINING ONLY
# ============================================================

normal_train = train_df[
    train_df["label"] == 0
].copy()

anomaly_train = train_df[
    train_df["label"] == 1
].copy()

n_normal = len(normal_train)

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

print("\n" + "=" * 75)
print("TRAINING BALANCE")
print("=" * 75)

print(
    f"\nNormal:  "
    f"{(balanced_train['label'] == 0).sum():,}"
)

print(
    f"Anomaly: "
    f"{(balanced_train['label'] == 1).sum():,}"
)

print("\nTest distribution remains untouched:")

print(
    test_df["label"]
    .value_counts()
    .sort_index()
)

# ============================================================
# FUNCTION
# ============================================================

def run_experiment(
    experiment_name,
    feature_list
):

    print("\n")
    print("=" * 75)
    print(
        f"EXPERIMENT: {experiment_name}"
    )
    print("=" * 75)

    # --------------------------------------------------------
    # Check features
    # --------------------------------------------------------

    available = [
        c for c in feature_list
        if c in balanced_train.columns
    ]

    missing = [
        c for c in feature_list
        if c not in balanced_train.columns
    ]

    print(
        f"\nRequested features: {len(feature_list)}"
    )

    print(
        f"Available features: {len(available)}"
    )

    if missing:

        print("\nMissing features:")

        for c in missing:
            print(" ", c)

    if len(available) == 0:

        raise ValueError(
            f"No usable features for {experiment_name}"
        )

    # --------------------------------------------------------
    # X / y
    # --------------------------------------------------------

    X_train = balanced_train[
        available
    ].copy()

    y_train = balanced_train[
        "label"
    ].copy()

    X_test = test_df[
        available
    ].copy()

    y_test = test_df[
        "label"
    ].copy()

    # --------------------------------------------------------
    # Fill categorical values
    # --------------------------------------------------------

    categorical = X_train.select_dtypes(
        include=["object"]
    ).columns.tolist()

    numeric = [
        c for c in X_train.columns
        if c not in categorical
    ]

    for col in categorical:

        X_train[col] = (
            X_train[col]
            .fillna("NONE")
            .astype(str)
        )

        X_test[col] = (
            X_test[col]
            .fillna("NONE")
            .astype(str)
        )

    # --------------------------------------------------------
    # Numeric cleaning
    # --------------------------------------------------------

    for col in numeric:

        X_train[col] = pd.to_numeric(
            X_train[col],
            errors="coerce"
        ).fillna(0)

        X_test[col] = pd.to_numeric(
            X_test[col],
            errors="coerce"
        ).fillna(0)

    print(
        f"\nCategorical features: {len(categorical)}"
    )

    print(
        f"Numeric features:     {len(numeric)}"
    )

    # --------------------------------------------------------
    # Encoder
    # --------------------------------------------------------

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                categorical
            ),
            (
                "num",
                "passthrough",
                numeric
            )
        ]
    )

    print("\nEncoding...")

    X_train_encoded = (
        preprocessor.fit_transform(
            X_train
        )
    )

    X_test_encoded = (
        preprocessor.transform(
            X_test
        )
    )

    print(
        f"Encoded train: {X_train_encoded.shape}"
    )

    print(
        f"Encoded test:  {X_test_encoded.shape}"
    )

    # --------------------------------------------------------
    # Random Forest
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    y_prob = rf.predict_proba(
        X_test_encoded
    )[:, 1]

    y_pred = (
        y_prob >= 0.5
    ).astype(int)

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    roc_auc = roc_auc_score(
        y_test,
        y_prob
    )

    pr_auc = average_precision_score(
        y_test,
        y_prob
    )

    balanced_acc = (
        balanced_accuracy_score(
            y_test,
            y_pred
        )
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

    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    print("\nRESULTS")

    print(
        f"ROC-AUC:             {roc_auc:.6f}"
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

    # --------------------------------------------------------
    # Per-run evaluation
    # --------------------------------------------------------

    print("\nPer-run ROC-AUC:")

    per_run = {}

    for run in TEST_RUNS:

        mask = (
            test_df["run_id"] == run
        )

        yr = y_test.loc[
            mask
        ]

        pr = y_prob[
            mask.to_numpy()
        ]

        if yr.nunique() > 1:

            score = roc_auc_score(
                yr,
                pr
            )

            per_run[run] = score

            print(
                f"  {run}: "
                f"{score:.6f}"
            )

    # --------------------------------------------------------
    # Feature importance
    # --------------------------------------------------------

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
    ).sort_values(
        "importance",
        ascending=False
    )

    print("\nTop 10 features:")

    print(
        importance_df
        .head(10)
        .to_string(index=False)
    )

    return {
        "experiment": experiment_name,
        "raw_features": len(available),
        "encoded_features": X_train_encoded.shape[1],
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "balanced_accuracy": balanced_acc,
        "macro_f1": macro_f1,
        "normal_f1": normal_f1,
        "anomaly_f1": anomaly_f1,
        "confusion_matrix": str(cm),
        "run_1_auc": per_run.get(
            TEST_RUNS[0],
            np.nan
        ),
        "run_2_auc": per_run.get(
            TEST_RUNS[1],
            np.nan
        )
    }


# ============================================================
# RUN ALL EXPERIMENTS
# ============================================================

results = []

for name, features in FEATURE_GROUPS.items():

    result = run_experiment(
        name,
        features
    )

    results.append(result)

# ============================================================
# RESULTS TABLE
# ============================================================

results_df = pd.DataFrame(
    results
)

print("\n")
print("=" * 75)
print("FINAL ABLATION RESULTS")
print("=" * 75)

display_columns = [
    "experiment",
    "raw_features",
    "encoded_features",
    "roc_auc",
    "pr_auc",
    "balanced_accuracy",
    "macro_f1",
    "normal_f1",
    "anomaly_f1",
    "run_1_auc",
    "run_2_auc"
]

print(
    results_df[
        display_columns
    ].round(6).to_string(
        index=False
    )
)

# ============================================================
# SAVE
# ============================================================

OUTPUT_FILE = (
    r"D:\Reshma\light-oauth2-logs"
    r"\light-oauth2-logs"
    r"\lo2_causal_ablation_results.csv"
)

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print(
    f"\nResults saved to:\n{OUTPUT_FILE}"
)

print("\n" + "=" * 75)
print("CAUSAL ABLATION COMPLETE")
print("=" * 75)