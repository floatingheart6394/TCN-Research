import pandas as pd
from collections import Counter

INPUT = "lo2_rich_events_sample.csv"

df = pd.read_csv(INPUT)

print("=" * 80)
print("LO2 TEMPORAL / SEMANTIC PATTERN ANALYSIS")
print("=" * 80)

print("\nRows:", len(df))

# ------------------------------------------------------------
# Convert missing values
# ------------------------------------------------------------

for col in [
    "normalized_api_path",
    "handler",
    "exception_type",
    "error_code",
    "validation_field",
    "log_level"
]:
    df[col] = df[col].fillna("").astype(str)

# ------------------------------------------------------------
# Define semantic event type
# ------------------------------------------------------------

def semantic_type(row):

    if row["exception_flag"] == 1:
        return "EXCEPTION"

    if row["error_code"] != "":
        return "ERROR_CODE"

    if row["status_code"] != "":
        return "STATUS"

    if row["authentication_failure"] == 1:
        return "AUTH_FAILURE"

    if row["authentication_success"] == 1:
        return "AUTH_SUCCESS"

    if row["validation_flag"] == 1:
        return "VALIDATION"

    if row["handler"] != "":
        return "HANDLER"

    if row["normalized_api_path"] != "":
        return "API"

    if row["error_flag"] == 1:
        return "ERROR"

    return "OTHER"


df["semantic_type"] = df.apply(
    semantic_type,
    axis=1
)

# ------------------------------------------------------------
# Overall semantic distribution
# ------------------------------------------------------------

print("\n" + "=" * 80)
print("SEMANTIC EVENT DISTRIBUTION")
print("=" * 80)

dist = (
    df.groupby(
        ["label", "semantic_type"]
    )
    .size()
    .unstack(fill_value=0)
)

print(dist)

# ------------------------------------------------------------
# Normalized rates
# ------------------------------------------------------------

print("\n" + "=" * 80)
print("SEMANTIC EVENT RATES")
print("=" * 80)

for label, name in [
    (0, "NORMAL"),
    (1, "ANOMALY")
]:

    subset = df[
        df["label"] == label
    ]

    print(
        f"\n{name} events:",
        len(subset)
    )

    counts = (
        subset["semantic_type"]
        .value_counts(
            normalize=True
        )
        * 100
    )

    print(
        counts.round(3)
    )

# ------------------------------------------------------------
# Sequence construction
# ------------------------------------------------------------

print("\n" + "=" * 80)
print("TEMPORAL SEQUENCES")
print("=" * 80)

sequence_records = []

group_cols = [
    "run_id",
    "test_type",
    "service"
]

for keys, group in df.groupby(
    group_cols,
    sort=False
):

    group = group.copy()

    # Preserve file order approximately.
    # Timestamp is HH:MM:SS.mmm, so lexical
    # sorting works within the same day.
    group = group.sort_values(
        "timestamp"
    )

    types = (
        group["semantic_type"]
        .tolist()
    )

    # Remove OTHER events
    types = [
        x
        for x in types
        if x != "OTHER"
    ]

    # Compress consecutive duplicate types
    compressed = []

    for x in types:

        if not compressed or compressed[-1] != x:
            compressed.append(x)

    sequence_records.append({
        "run_id": keys[0],
        "test_type": keys[1],
        "service": keys[2],
        "label": int(
            group["label"].iloc[0]
        ),
        "sequence": " -> ".join(
            compressed
        )
    })

seq_df = pd.DataFrame(
    sequence_records
)

print(
    "\nSemantic sequences:",
    len(seq_df)
)

# ------------------------------------------------------------
# Most common patterns
# ------------------------------------------------------------

for label, name in [
    (0, "NORMAL"),
    (1, "ANOMALY")
]:

    subset = seq_df[
        seq_df["label"] == label
    ]

    print("\n" + "-" * 80)
    print(name)
    print("-" * 80)

    counts = (
        subset["sequence"]
        .value_counts()
        .head(20)
    )

    for seq, count in counts.items():

        print(
            f"{count:5d} | {seq}"
        )

# ------------------------------------------------------------
# Pair transitions
# ------------------------------------------------------------

print("\n" + "=" * 80)
print("IMPORTANT TEMPORAL TRANSITIONS")
print("=" * 80)

for label, name in [
    (0, "NORMAL"),
    (1, "ANOMALY")
]:

    subset = df[
        df["label"] == label
    ]

    transitions = Counter()

    for keys, group in subset.groupby(
        group_cols,
        sort=False
    ):

        group = group.sort_values(
            "timestamp"
        )

        types = [
            x
            for x in group[
                "semantic_type"
            ].tolist()
            if x != "OTHER"
        ]

        for a, b in zip(
            types,
            types[1:]
        ):

            transitions[
                f"{a} -> {b}"
            ] += 1

    print(
        f"\n{name}"
    )

    for transition, count in transitions.most_common(
        30
    ):

        print(
            f"{count:6d} | {transition}"
        )

# ------------------------------------------------------------
# Error-related transitions
# ------------------------------------------------------------

print("\n" + "=" * 80)
print("ERROR-RELATED TRANSITIONS")
print("=" * 80)

for label, name in [
    (0, "NORMAL"),
    (1, "ANOMALY")
]:

    subset = df[
        df["label"] == label
    ]

    transitions = Counter()

    for keys, group in subset.groupby(
        group_cols,
        sort=False
    ):

        group = group.sort_values(
            "timestamp"
        )

        types = [
            x
            for x in group[
                "semantic_type"
            ].tolist()
            if x != "OTHER"
        ]

        for i in range(
            len(types) - 1
        ):

            a = types[i]
            b = types[i + 1]

            if (
                "ERROR" in a
                or "EXCEPTION" in a
                or "ERROR" in b
                or "EXCEPTION" in b
            ):

                transitions[
                    f"{a} -> {b}"
                ] += 1

    print(
        f"\n{name}"
    )

    for transition, count in transitions.most_common(
        30
    ):

        print(
            f"{count:6d} | {transition}"
        )

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)