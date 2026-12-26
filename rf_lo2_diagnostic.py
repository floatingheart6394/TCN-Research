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
)
from sklearn.pipeline import Pipeline


INPUT = "lo2_interactions_sample.csv"

print("=" * 80)
print("LO2 RANDOM FOREST ABLATION STUDY")
print("=" * 80)


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(INPUT)

print("\nRows:", len(df))


# ============================================================
# BASE FEATURES
# ============================================================

all_numeric = [
    "path_depth",
    "path_has_uuid",
    "path_anomaly",
    "status_code",
    "status_class",
    "status_is_error",
    "exception_flag",
    "authentication_success",
    "authentication_failure",
    "validation",
    "error_log",
    "event_density",
    "local_event_count",
]

categorical_features = [
    "service",
    "api_category",
    "handler",
    "exception_type",
    "error_code",
]


# ============================================================
# CLEAN DATA
# ============================================================

X = df[
    all_numeric + categorical_features
].copy()

y = df["label"].astype(int)

for c in all_numeric:
    X[c] = pd.to_numeric(
        X[c],
        errors="coerce"
    ).fillna(0)

for c in categorical_features:
    X[c] = (
        X[c]
        .fillna("")
        .astype(str)
    )


# ============================================================
# RUN-LEVEL SPLIT
# ============================================================

runs = sorted(
    df["run_id"].unique()
)

print("\nRuns available:")

for r in runs:
    print("  ", r)

if len(runs) < 3:
    raise RuntimeError(
        "Need at least 3 runs."
    )


rng = np.random.RandomState(42)

shuffled_runs = list(runs)

rng.shuffle(
    shuffled_runs
)

n_train_runs = max(
    1,
    int(len(shuffled_runs) * 0.6)
)

train_runs = shuffled_runs[
    :n_train_runs
]

test_runs = shuffled_runs[
    n_train_runs:
]


print("\nTraining runs:")

for r in train_runs:
    print("  ", r)

print("\nTest runs:")

for r in test_runs:
    print("  ", r)


train_mask = df[
    "run_id"
].isin(train_runs)

test_mask = df[
    "run_id"
].isin(test_runs)


X_train = X.loc[
    train_mask
].copy()

y_train = y.loc[
    train_mask
].copy()

X_test = X.loc[
    test_mask
].copy()

y_test = y.loc[
    test_mask
].copy()


print("\nTraining rows:", len(X_train))
print(
    "Training normal:",
    (y_train == 0).sum()
)
print(
    "Training anomaly:",
    (y_train == 1).sum()
)

print("\nTest rows:", len(X_test))
print(
    "Test normal:",
    (y_test == 0).sum()
)
print(
    "Test anomaly:",
    (y_test == 1).sum()
)


# ============================================================
# BALANCE TRAINING ONLY
# ============================================================

train_df = X_train.copy()

train_df["label"] = y_train.values


normal = train_df[
    train_df["label"] == 0
]

anomaly = train_df[
    train_df["label"] == 1
]


n = min(
    len(normal),
    len(anomaly)
)


print(
    "\nOriginal training:",
    len(normal),
    "normal /",
    len(anomaly),
    "anomaly"
)


normal = normal.sample(
    n=n,
    random_state=42
)

anomaly = anomaly.sample(
    n=n,
    random_state=42
)


balanced = pd.concat(
    [
        normal,
        anomaly
    ],
    axis=0
).sample(
    frac=1,
    random_state=42
)


y_train_balanced = (
    balanced["label"]
    .astype(int)
)

X_train_balanced = (
    balanced
    .drop(columns=["label"])
)


print(
    "Balanced training:",
    len(X_train_balanced)
)

print(
    "Balanced normal:",
    (y_train_balanced == 0).sum()
)

print(
    "Balanced anomaly:",
    (y_train_balanced == 1).sum()
)


# ============================================================
# EXPERIMENT DEFINITIONS
# ============================================================

experiments = {

    "A_Baseline": [
        "path_depth",
        "path_has_uuid",
        "path_anomaly",
        "status_code",
        "status_class",
        "status_is_error",
        "exception_flag",
        "authentication_success",
        "authentication_failure",
        "validation",
        "error_log",
        "event_density",
        "local_event_count",
    ],

    "B_Without_Density": [
        "path_depth",
        "path_has_uuid",
        "path_anomaly",
        "status_code",
        "status_class",
        "status_is_error",
        "exception_flag",
        "authentication_success",
        "authentication_failure",
        "validation",
        "error_log",
        "local_event_count",
    ],

    "C_Without_Temporal": [
        "path_depth",
        "path_has_uuid",
        "path_anomaly",
        "status_code",
        "status_class",
        "status_is_error",
        "exception_flag",
        "authentication_success",
        "authentication_failure",
        "validation",
        "error_log",
    ],
}


# ============================================================
# RESULTS
# ============================================================

results = []


# ============================================================
# RUN EXPERIMENTS
# ============================================================

for experiment_name, numeric_features in experiments.items():

    print("\n")
    print("=" * 80)
    print(experiment_name)
    print("=" * 80)

    print("\nNumeric features:")

    for f in numeric_features:
        print("  ", f)

    print(
        "\nCategorical features:"
    )

    for f in categorical_features:
        print("  ", f)


    # --------------------------------------------------------
    # Select features
    # --------------------------------------------------------

    selected_features = (
        numeric_features +
        categorical_features
    )

    Xtr = X_train_balanced[
        selected_features
    ].copy()

    Xte = X_test[
        selected_features
    ].copy()


    # --------------------------------------------------------
    # Preprocessor
    # --------------------------------------------------------

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=2
                ),
                categorical_features
            ),
            (
                "numeric",
                "passthrough",
                numeric_features
            ),
        ]
    )


    # --------------------------------------------------------
    # Random Forest
    # --------------------------------------------------------

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )


    model = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "classifier",
                rf
            ),
        ]
    )


    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    print("\nTraining...")

    model.fit(
        Xtr,
        y_train_balanced
    )

    print("Training complete.")


    # --------------------------------------------------------
    # Test
    # --------------------------------------------------------

    print(
        "Evaluating on untouched test runs..."
    )

    y_pred = model.predict(
        Xte
    )

    y_prob = model.predict_proba(
        Xte
    )[:, 1]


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

    balanced_acc = balanced_accuracy_score(
        y_test,
        y_pred
    )

    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro"
    )


    print("\nRESULTS")

    print(
        f"ROC-AUC:           {roc_auc:.6f}"
    )

    print(
        f"PR-AUC:            {pr_auc:.6f}"
    )

    print(
        f"Balanced Accuracy: {balanced_acc:.6f}"
    )

    print(
        f"Macro-F1:          {macro_f1:.6f}"
    )


    results.append({
        "Experiment": experiment_name,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc,
        "Balanced Accuracy": balanced_acc,
        "Macro-F1": macro_f1,
    })


# ============================================================
# FINAL COMPARISON
# ============================================================

results_df = pd.DataFrame(
    results
)


print("\n")
print("=" * 80)
print("ABLATION COMPARISON")
print("=" * 80)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


# ============================================================
# DELTAS FROM BASELINE
# ============================================================

baseline = results_df.iloc[0]


comparison = results_df.copy()

comparison["Δ ROC-AUC"] = (
    comparison["ROC-AUC"]
    - baseline["ROC-AUC"]
)

comparison["Δ Balanced Accuracy"] = (
    comparison["Balanced Accuracy"]
    - baseline["Balanced Accuracy"]
)

comparison["Δ Macro-F1"] = (
    comparison["Macro-F1"]
    - baseline["Macro-F1"]
)


print("\n")
print("=" * 80)
print("CHANGE FROM BASELINE")
print("=" * 80)

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)


print("\n")
print("=" * 80)
print("ABLATION STUDY COMPLETE")
print("=" * 80)