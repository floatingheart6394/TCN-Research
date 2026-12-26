import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
)
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# ============================================================
# CONFIG
# ============================================================

INPUT_FILE = "lo2_rich_causal.csv"

TRAIN_RUNS = {
    "oauth2_logs_LO2_run_1738747253",
    "oauth2_logs_LO2_run_1739386801",
    "oauth2_logs_LO2_run_1739349884",
}

TEST_RUNS = {
    "oauth2_logs_LO2_run_1738661358",
    "oauth2_logs_LO2_run_1739376001",
}

SEED = 42


# ============================================================
# LOAD
# ============================================================

print("=" * 70)
print("LO2 RICH CAUSAL RANDOM FOREST DIAGNOSTIC")
print("=" * 70)

print("\nLoading dataset...")

df = pd.read_csv(INPUT_FILE)

print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")


# ============================================================
# FILTER RUNS
# ============================================================

df = df[
    df["run_id"].isin(
        TRAIN_RUNS | TEST_RUNS
    )
].copy()

print(
    f"Rows after run filtering: {len(df):,}"
)


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

train_df = df[
    df["run_id"].isin(TRAIN_RUNS)
].copy()

test_df = df[
    df["run_id"].isin(TEST_RUNS)
].copy()

print("\n" + "=" * 70)
print("RUN-LEVEL SPLIT")
print("=" * 70)

print("\nTraining runs:")

for r in sorted(TRAIN_RUNS):
    print(f"  {r}")

print("\nTest runs:")

for r in sorted(TEST_RUNS):
    print(f"  {r}")

print("\nTraining rows:")
print(f"  {len(train_df):,}")

print("\nTest rows:")
print(f"  {len(test_df):,}")


# ============================================================
# LABEL DISTRIBUTION
# ============================================================

print("\nTraining labels:")
print(
    train_df["label"].value_counts().sort_index()
)

print("\nTest labels:")
print(
    test_df["label"].value_counts().sort_index()
)


# ============================================================
# FEATURE COLUMNS
# ============================================================

DROP_COLUMNS = [
    "run_id",
    "test_type",
    "label",
    "timestamp",
]

feature_columns = [
    c
    for c in train_df.columns
    if c not in DROP_COLUMNS
]

print("\n" + "=" * 70)
print("FEATURES")
print("=" * 70)

print(
    f"\nNumber of features: {len(feature_columns)}"
)

# Identify categorical features
categorical_features = []

for col in feature_columns:

    if (
        train_df[col].dtype == "object"
        or str(train_df[col].dtype).startswith("category")
    ):
        categorical_features.append(col)

numeric_features = [
    c
    for c in feature_columns
    if c not in categorical_features
]

print(
    f"Categorical: {len(categorical_features)}"
)

print(
    f"Numeric    : {len(numeric_features)}"
)

if categorical_features:
    print("\nCategorical features:")

    for c in categorical_features:
        print(f"  {c}")


# ============================================================
# PREPARE X / y
# ============================================================

X_train = train_df[feature_columns]
y_train = train_df["label"].astype(int)

X_test = test_df[feature_columns]
y_test = test_df["label"].astype(int)


# ============================================================
# BALANCE TRAINING ONLY
# ============================================================

print("\n" + "=" * 70)
print("BALANCING TRAINING DATA")
print("=" * 70)

normal_idx = np.where(
    y_train.to_numpy() == 0
)[0]

anomaly_idx = np.where(
    y_train.to_numpy() == 1
)[0]

rng = np.random.default_rng(SEED)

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

X_train_bal = X_train.iloc[
    balanced_idx
].copy()

y_train_bal = y_train.iloc[
    balanced_idx
].copy()

print(
    f"\nOriginal training rows: {len(y_train):,}"
)

print(
    f"Balanced training rows: {len(y_train_bal):,}"
)

print(
    f"Normal  : {np.sum(y_train_bal == 0):,}"
)

print(
    f"Anomaly : {np.sum(y_train_bal == 1):,}"
)


# ============================================================
# PREPROCESSING
# ============================================================

print("\n" + "=" * 70)
print("PREPROCESSING")
print("=" * 70)

transformers = []

if numeric_features:
    transformers.append(
        (
            "numeric",
            "passthrough",
            numeric_features
        )
    )

if categorical_features:
    transformers.append(
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical_features
        )
    )

preprocessor = ColumnTransformer(
    transformers=transformers,
    remainder="drop"
)


# ============================================================
# RANDOM FOREST
# ============================================================

rf = RandomForestClassifier(
    n_estimators=250,
    max_depth=18,
    min_samples_leaf=5,
    class_weight=None,
    random_state=SEED,
    n_jobs=-1,
)


model = Pipeline([
    (
        "preprocessor",
        preprocessor
    ),
    (
        "classifier",
        rf
    )
])


# ============================================================
# TRAIN
# ============================================================

print("\n" + "=" * 70)
print("TRAINING RANDOM FOREST")
print("=" * 70)

model.fit(
    X_train_bal,
    y_train_bal
)

print("\nTraining complete.")


# ============================================================
# PREDICTION
# ============================================================

print("\nGenerating test predictions...")

probabilities = model.predict_proba(
    X_test
)[:, 1]

predictions = (
    probabilities >= 0.5
).astype(int)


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
# RESULTS
# ============================================================

print("\n" + "=" * 70)
print("RICH CAUSAL RF RESULTS")
print("=" * 70)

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

print("\nConfusion Matrix:")

print(cm)


# ============================================================
# PROBABILITY STATISTICS
# ============================================================

print("\nProbability statistics:")

print(
    f"Min  : {probabilities.min():.6f}"
)

print(
    f"Max  : {probabilities.max():.6f}"
)

print(
    f"Mean : {probabilities.mean():.6f}"
)

print(
    f"Std  : {probabilities.std():.6f}"
)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 70)
print("TOP FEATURE IMPORTANCES")
print("=" * 70)

rf_model = model.named_steps[
    "classifier"
]

preprocessor_model = model.named_steps[
    "preprocessor"
]

feature_names = (
    preprocessor_model
    .get_feature_names_out()
)

importances = rf_model.feature_importances_

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
})

importance_df = importance_df.sort_values(
    "importance",
    ascending=False
)

print(
    importance_df.head(30).to_string(
        index=False
    )
)


# ============================================================
# PER-RUN RESULTS
# ============================================================

print("\n" + "=" * 70)
print("PER-RUN ROC-AUC")
print("=" * 70)

for run_id in sorted(TEST_RUNS):

    mask = (
        test_df["run_id"].values
        == run_id
    )

    if np.sum(mask) == 0:
        continue

    run_y = y_test.to_numpy()[mask]
    run_p = probabilities[mask]

    if len(np.unique(run_y)) < 2:
        print(
            f"{run_id}: skipped (one class)"
        )
        continue

    run_auc = roc_auc_score(
        run_y,
        run_p
    )

    print(
        f"{run_id}: {run_auc:.6f}"
    )


print("\n" + "=" * 70)
print("DONE")
print("=" * 70)