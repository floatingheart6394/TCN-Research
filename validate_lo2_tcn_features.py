import os
import re
import pandas as pd
import numpy as np

# ============================================================
# LO2 TCN FEATURE REPRESENTATION - SMALL VALIDATION
# ============================================================

INPUT = "lo2_api_events.csv"

SAMPLE_SIZE = 100_000
SEQUENCE_LENGTH = 32

print("=" * 70)
print("LO2 TCN STRUCTURED FEATURE VALIDATION")
print("=" * 70)

# ============================================================
# 1. READ SMALL SAMPLE
# ============================================================

print("\nReading sample...")

df = pd.read_csv(
    INPUT,
    usecols=[
        "run_id",
        "service",
        "timestamp",
        "api_path",
        "normalized_api_path",
        "label"
    ],
    nrows=SAMPLE_SIZE
)

print("Sample rows:", len(df))

# ============================================================
# 2. API VOCABULARY
# ============================================================

api_values = sorted(
    df["normalized_api_path"]
    .dropna()
    .unique()
)

api_to_id = {
    path: i
    for i, path in enumerate(api_values)
}

print("\nNormalized API vocabulary size:", len(api_to_id))

print("\nAPI vocabulary:")

for path, idx in api_to_id.items():
    print(f"{idx:2d} -> {path}")

# ============================================================
# 3. SERVICE VOCABULARY
# ============================================================

service_values = sorted(
    df["service"]
    .dropna()
    .unique()
)

service_to_id = {
    service: i
    for i, service in enumerate(service_values)
}

print("\nService vocabulary size:", len(service_to_id))

for service, idx in service_to_id.items():
    print(f"{idx:2d} -> {service}")

# ============================================================
# 4. STRUCTURAL FEATURE EXTRACTION
# ============================================================

UUID_PATTERN = re.compile(
    r"[0-9a-fA-F]{8}-"
    r"[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{12}"
)


def extract_features(row):

    path = str(row["api_path"])

    normalized = str(
        row["normalized_api_path"]
    )

    service = str(
        row["service"]
    )

    # --------------------------------------------------------
    # API identity
    # --------------------------------------------------------

    api_id = api_to_id.get(
        normalized,
        -1
    )

    service_id = service_to_id.get(
        service,
        -1
    )

    # --------------------------------------------------------
    # Path depth
    # --------------------------------------------------------

    path_depth = path.count("/")

    # --------------------------------------------------------
    # Structural indicators
    # --------------------------------------------------------

    has_uuid = int(
        bool(
            UUID_PATTERN.search(path)
        )
    )

    has_none = int(
        path.endswith("/none")
    )

    has_invalid_client_id = int(
        "not_a_client_id" in path
    )

    has_invalid_service_id = int(
        "not_service_id" in path
    )

    has_test_refresh_token = int(
        "AAAAAA" in path
    )

    # --------------------------------------------------------
    # Number of path components
    # --------------------------------------------------------

    components = [
        x
        for x in path.split("/")
        if x
    ]

    component_count = len(
        components
    )

    # --------------------------------------------------------
    # Return numerical representation
    # --------------------------------------------------------

    return [

        api_id,

        service_id,

        path_depth,

        component_count,

        has_uuid,

        has_none,

        has_invalid_client_id,

        has_invalid_service_id,

        has_test_refresh_token
    ]


print("\nExtracting structural features...")

feature_matrix = np.asarray(
    [
        extract_features(row)
        for _, row in df.iterrows()
    ],
    dtype=np.float32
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

    "has_AAAAAA"
]

# ============================================================
# 5. DISPLAY EVENT REPRESENTATION
# ============================================================

print("\n")
print("=" * 70)
print("EVENT REPRESENTATION")
print("=" * 70)

print(
    "Feature matrix shape:",
    feature_matrix.shape
)

print(
    "\nFeatures per event:",
    len(feature_names)
)

print("\nFeature names:")

for i, name in enumerate(feature_names):
    print(f"{i:2d} -> {name}")

print("\nFirst 10 event vectors:")

for i in range(
    min(10, len(feature_matrix))
):

    print(
        f"{i:3d}:",
        feature_matrix[i].tolist()
    )

# ============================================================
# 6. FEATURE DISTRIBUTION BY LABEL
# ============================================================

feature_df = pd.DataFrame(
    feature_matrix,
    columns=feature_names
)

feature_df["label"] = (
    df["label"]
    .astype(int)
    .values
)

print("\n")
print("=" * 70)
print("FEATURE DISTRIBUTION BY LABEL")
print("=" * 70)

print(
    feature_df
    .groupby("label")
    .mean()
    .T
    .to_string()
)

# ============================================================
# 7. STRUCTURAL FEATURE COUNTS
# ============================================================

print("\n")
print("=" * 70)
print("STRUCTURAL FEATURE COUNTS")
print("=" * 70)

structural_features = [

    "has_uuid",
    "has_none",
    "has_invalid_client_id",
    "has_invalid_service_id",
    "has_AAAAAA"
]

for feature in structural_features:

    table = pd.crosstab(
        feature_df[feature],
        feature_df["label"]
    )

    print(
        f"\n{feature}:"
    )

    print(
        table.to_string()
    )

# ============================================================
# 8. BUILD SAMPLE 32-EVENT SEQUENCES
# ============================================================

print("\n")
print("=" * 70)
print("32-EVENT TCN SEQUENCE VALIDATION")
print("=" * 70)

df = df.copy()

df["timestamp_td"] = pd.to_timedelta(
    df["timestamp"]
)

df = df.sort_values(
    [
        "run_id",
        "timestamp_td"
    ]
)

# ------------------------------------------------------------
# Event-level features again after sorting
# ------------------------------------------------------------

feature_rows = []

for _, row in df.iterrows():

    feature_rows.append(
        extract_features(row)
    )

feature_matrix = np.asarray(
    feature_rows,
    dtype=np.float32
)

# ------------------------------------------------------------
# Build sequences
# ------------------------------------------------------------

sequences = []
labels = []

current_run = None
current_features = []
current_labels = []

for i, (_, row) in enumerate(
    df.iterrows()
):

    run_id = row["run_id"]

    if (
        current_run is not None
        and
        run_id != current_run
    ):

        # Finish previous run
        usable = (
            len(current_features)
            // SEQUENCE_LENGTH
        ) * SEQUENCE_LENGTH

        for start in range(
            0,
            usable,
            SEQUENCE_LENGTH
        ):

            end = (
                start +
                SEQUENCE_LENGTH
            )

            sequences.append(
                current_features[
                    start:end
                ]
            )

            labels.append(
                max(
                    current_labels[
                        start:end
                    ]
                )
            )

        current_features = []
        current_labels = []

    current_run = run_id

    current_features.append(
        feature_matrix[i]
    )

    current_labels.append(
        int(row["label"])
    )

# ------------------------------------------------------------
# Finish final run
# ------------------------------------------------------------

usable = (
    len(current_features)
    // SEQUENCE_LENGTH
) * SEQUENCE_LENGTH

for start in range(
    0,
    usable,
    SEQUENCE_LENGTH
):

    end = (
        start +
        SEQUENCE_LENGTH
    )

    sequences.append(
        current_features[
            start:end
        ]
    )

    labels.append(
        max(
            current_labels[
                start:end
            ]
        )
    )

# ============================================================
# 9. CONVERT TO TENSOR-LIKE ARRAY
# ============================================================

if sequences:

    X = np.asarray(
        sequences,
        dtype=np.float32
    )

    y = np.asarray(
        labels,
        dtype=np.int32
    )

else:

    X = np.empty(
        (
            0,
            SEQUENCE_LENGTH,
            len(feature_names)
        ),
        dtype=np.float32
    )

    y = np.empty(
        (0,),
        dtype=np.int32
    )

print(
    "\nX shape:",
    X.shape
)

print(
    "y shape:",
    y.shape
)

print(
    "Expected:",
    "(number_of_sequences, 32, number_of_features)"
)

# ============================================================
# 10. VERIFY SEQUENCE LENGTH
# ============================================================

assert (
    X.ndim == 3
)

assert (
    X.shape[1] == SEQUENCE_LENGTH
)

assert (
    X.shape[2] == len(feature_names)
)

assert (
    len(X) == len(y)
)

print(
    "\nSequence shape validation: PASSED"
)

# ============================================================
# 11. LABEL DISTRIBUTION
# ============================================================

unique, counts = np.unique(
    y,
    return_counts=True
)

print("\nSequence labels:")

for label, count in zip(
    unique,
    counts
):

    print(
        f"Label {label}: {count:,}"
    )

# ============================================================
# 12. DISPLAY ONE COMPLETE SEQUENCE
# ============================================================

if len(X) > 0:

    print("\n")
    print("=" * 70)
    print("FIRST 32-EVENT SEQUENCE")
    print("=" * 70)

    for t in range(
        SEQUENCE_LENGTH
    ):

        print(
            f"t={t:02d}:",
            X[0, t].tolist()
        )

    print(
        "\nSequence label:",
        y[0]
    )

# ============================================================
# 13. SAVE ONLY THE SMALL VALIDATION SAMPLE
# ============================================================

np.save(
    "lo2_tcn_feature_validation_X.npy",
    X
)

np.save(
    "lo2_tcn_feature_validation_y.npy",
    y
)

print(
    "\nSaved validation tensors:"
)

print(
    "lo2_tcn_feature_validation_X.npy"
)

print(
    "lo2_tcn_feature_validation_y.npy"
)

print("\n" + "=" * 70)
print("FEATURE VALIDATION COMPLETE")
print("=" * 70)