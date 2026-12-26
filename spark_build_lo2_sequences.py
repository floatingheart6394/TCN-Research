from pyspark.sql import SparkSession, functions as F
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

INPUT = "lo2_api_events.csv"
OUTPUT = "lo2_sequences_L32_spark"

L = 32

# Set this to True for the first test.
# After the test succeeds, change it to False for the full dataset.
TEST_ONE_RUN = False

TEST_RUN_ID = "oauth2_logs_LO2_run_1738661358"

# ============================================================
# START SPARK
# ============================================================

print("=" * 70)
print("LO2 MEMORY-EFFICIENT SPARK SEQUENCE DATASET")
print("=" * 70)

spark = (
    SparkSession.builder
    .master("local[*]")
    .appName("LO2MemoryEfficientSequences")
    .config("spark.sql.shuffle.partitions", "96")
    .config("spark.sql.adaptive.enabled", "true")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

# ============================================================
# READ ONLY REQUIRED COLUMNS
# ============================================================

print("\nReading:", INPUT)

df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(INPUT)
    .select(
        "run_id",
        "test_type",
        "service",
        "timestamp",
        "normalized_api_path",
        "label"
    )
)

# ============================================================
# OPTIONAL ONE-RUN TEST
# ============================================================

if TEST_ONE_RUN:
    print("\n*** TEST MODE ***")
    print("Run:", TEST_RUN_ID)

    df = df.filter(
        F.col("run_id") == TEST_RUN_ID
    )

print("\nInput rows:", df.count())

# ============================================================
# PREPARE TYPES
# ============================================================

df = (
    df
    .withColumn(
        "timestamp_ts",
        F.to_timestamp("timestamp")
    )
    .withColumn(
        "label",
        F.col("label").cast("integer")
    )
)

# ============================================================
# GROUP COLUMNS
# ============================================================

group_cols = [
    "run_id",
    "test_type",
    "service"
]

# ============================================================
# MEMORY-EFFICIENT SEQUENCE GENERATION
# ============================================================
#
# Spark first distributes the groups.
#
# Within each partition, mapInPandas receives batches of rows.
# We maintain a small buffer for each group.
#
# Each completed group produces:
#
#   events 0-31   -> sequence 0
#   events 32-63  -> sequence 1
#   events 64-95  -> sequence 2
#
# No sliding windows.
# No collect_list over the complete group.
# No giant aggregation object.
#
# ============================================================

output_schema = """
run_id string,
test_type string,
service string,
sequence_id long,
sequence_paths array<string>,
sequence_label int
"""


def build_sequences(pdf_iter):

    # Buffer state for the current group.
    current_group = None
    buffer = []
    sequence_id = 0

    for pdf in pdf_iter:

        if pdf.empty:
            continue

        # mapInPandas batches may not necessarily arrive as
        # one complete logical group, so process rows one by one.

        for row in pdf.itertuples(index=False):

            group = (
                row.run_id,
                row.test_type,
                row.service
            )

            # ------------------------------------------------
            # New group
            # ------------------------------------------------

            if current_group is None:
                current_group = group

            # ------------------------------------------------
            # Group changed
            # ------------------------------------------------

            elif group != current_group:

                # Any leftover events (<32) are intentionally
                # discarded because they cannot form a complete
                # sequence.

                buffer = []
                sequence_id = 0
                current_group = group

            # ------------------------------------------------
            # Add event
            # ------------------------------------------------

            buffer.append(
                (
                    row.normalized_api_path,
                    int(row.label)
                )
            )

            # ------------------------------------------------
            # Complete 32-event sequence
            # ------------------------------------------------

            if len(buffer) == L:

                paths = [
                    event[0]
                    for event in buffer
                ]

                labels = [
                    event[1]
                    for event in buffer
                ]

                sequence_label = max(labels)

                yield pd.DataFrame(
                    [{
                        "run_id": current_group[0],
                        "test_type": current_group[1],
                        "service": current_group[2],
                        "sequence_id": sequence_id,
                        "sequence_paths": paths,
                        "sequence_label": sequence_label
                    }]
                )

                sequence_id += 1
                buffer = []


# ============================================================
# IMPORTANT:
# DISTRIBUTE AND SORT BY GROUP + TIMESTAMP
# ============================================================

print("\nPreparing partitions...")

df = df.repartition(
    96,
    *group_cols
)

print("Sorting events within sequence groups...")

df = df.sortWithinPartitions(
    *group_cols,
    "timestamp_ts"
)

# ============================================================
# GENERATE SEQUENCES
# ============================================================

print("\nGenerating sequences...")

result = df.mapInPandas(
    build_sequences,
    schema=output_schema
)

# ============================================================
# COUNT
# ============================================================

total_sequences = result.count()

print("\nSequences generated:", total_sequences)

# ============================================================
# LABEL DISTRIBUTION
# ============================================================

print("\nSequence label distribution:")

(
    result
    .groupBy("sequence_label")
    .count()
    .orderBy("sequence_label")
    .show()
)

# ============================================================
# SAMPLE
# ============================================================

print("\nSample sequences:")

(
    result
    .select(
        "run_id",
        "test_type",
        "service",
        "sequence_id",
        "sequence_label",
        "sequence_paths"
    )
    .show(3, truncate=False)
)

# ============================================================
# WRITE
# ============================================================

if TEST_ONE_RUN:
    output_path = "lo2_sequences_L32_spark_test"
else:
    output_path = OUTPUT

print("\nWriting:", output_path)

(
    result
    .write
    .mode("overwrite")
    .parquet(output_path)
)

# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("SPARK SEQUENCE DATASET COMPLETE")
print("=" * 70)

print("Output:", output_path)
print("Sequences:", total_sequences)

spark.stop()