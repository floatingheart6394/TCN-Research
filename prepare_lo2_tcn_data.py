import os
import sys

# ============================================================
# WINDOWS HADOOP / SPARK CONFIGURATION
# ============================================================

HADOOP_HOME = r"C:\hadoop"

os.environ["HADOOP_HOME"] = HADOOP_HOME
os.environ["hadoop.home.dir"] = HADOOP_HOME
os.environ["PATH"] = HADOOP_HOME + r"\bin;" + os.environ["PATH"]

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession, functions as F


# ============================================================
# CONFIGURATION
# ============================================================

INPUT = "lo2_sequences_L32_spark"
CV_SPLIT = "lo2_cv_split"

OUTPUT = "lo2_tcn_data"
VOCAB_OUTPUT = "lo2_api_vocabulary"

L = 32


print("=" * 70)
print("LO2 MEMORY-EFFICIENT TCN DATA PREPARATION")
print("=" * 70)


# ============================================================
# SPARK
# ============================================================

spark = (
    SparkSession.builder
    .master("local[*]")
    .appName("LO2TCNDataPreparation")
    .config("spark.sql.shuffle.partitions", "48")
    .config("spark.driver.memory", "6g")
    .config("spark.sql.adaptive.enabled", "true")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# ============================================================
# 1. READ ONLY REQUIRED COLUMNS
# ============================================================

print("\nReading sequence dataset...")

df = spark.read.parquet(INPUT).select(
    "run_id",
    "test_type",
    "service",
    "sequence_id",
    "sequence_paths",
    "sequence_label"
)

total_sequences = df.count()

print(
    "Sequences:",
    f"{total_sequences:,}"
)


# ============================================================
# 2. CREATE SMALL API VOCABULARY
# ============================================================

print("\nCreating API vocabulary...")

# Only 23 unique API paths exist.
#
# Collecting these 23 strings is completely safe.

vocab_paths = (
    df
    .select(F.explode("sequence_paths").alias("api_path"))
    .distinct()
    .orderBy("api_path")
    .collect()
)

api_to_id = {
    row["api_path"]: idx
    for idx, row in enumerate(vocab_paths)
}

print(
    "API vocabulary size:",
    len(api_to_id)
)

print("\nAPI vocabulary:")

for api_path, api_id in api_to_id.items():
    print(
        f"{api_id:2d} -> {api_path}"
    )


# ============================================================
# 3. CREATE SPARK MAP FOR ENCODING
# ============================================================

print("\nCreating broadcast vocabulary...")

broadcast_vocab = spark.sparkContext.broadcast(
    api_to_id
)


# ============================================================
# 4. ENCODE ARRAY DIRECTLY
# ============================================================

print("\nEncoding sequences...")

#
# IMPORTANT:
#
# We do NOT explode the 32 events.
# We do NOT groupBy the 1.289M sequences.
# We do NOT collect_list().
# We do NOT sort the sequence again.
#
# sequence_paths is already ordered.
#
# We simply transform:
#
# ["endpointA", "endpointB", ...]
#
# into:
#
# [3, 7, 3, ...]
#

encode_udf = F.udf(
    lambda paths: [
        broadcast_vocab.value[p]
        for p in paths
    ],
    "array<int>"
)

encoded = df.withColumn(
    "api_sequence",
    encode_udf("sequence_paths")
)


# ============================================================
# 5. DROP ORIGINAL STRING ARRAY
# ============================================================

encoded = encoded.drop(
    "sequence_paths"
)


# ============================================================
# 6. VERIFY LENGTH USING SIMPLE FILTER
# ============================================================

print("\nChecking sequence lengths...")

bad_sequences = (
    encoded
    .filter(
        F.size("api_sequence") != L
    )
    .limit(1)
    .count()
)

if bad_sequences != 0:
    raise RuntimeError(
        "Found a sequence with length != 32."
    )

print(
    "Sequence length check: PASSED"
)


# ============================================================
# 7. READ RUN-LEVEL CV ASSIGNMENTS
# ============================================================

print("\nReading run-level CV split...")

cv = spark.read.parquet(CV_SPLIT).select(
    "run_id",
    "split",
    "fold"
)

print(
    "Run assignments:",
    cv.count()
)


# ============================================================
# 8. JOIN RUN ASSIGNMENTS
# ============================================================

print("\nJoining run-level assignments...")

result = (
    encoded
    .join(
        F.broadcast(cv),
        on="run_id",
        how="inner"
    )
)


# ============================================================
# 9. SELECT FINAL COLUMNS
# ============================================================

result = result.select(
    "run_id",
    "test_type",
    "service",
    "sequence_id",
    "api_sequence",
    "sequence_label",
    "split",
    "fold"
)


# ============================================================
# 10. VERIFY ASSIGNMENT WITHOUT FULL COUNT
# ============================================================

print("\nChecking CV assignment...")

unassigned = (
    result
    .filter(
        F.col("split").isNull()
    )
    .limit(1)
    .count()
)

if unassigned != 0:
    raise RuntimeError(
        "Found sequences without CV assignments."
    )

print(
    "CV assignment check: PASSED"
)


# ============================================================
# 11. CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("CLASS DISTRIBUTION")
print("=" * 70)

(
    result
    .groupBy(
        "split",
        "fold",
        "sequence_label"
    )
    .count()
    .orderBy(
        "split",
        "fold",
        "sequence_label"
    )
    .show(100)
)


# ============================================================
# 12. REPARTITION FOR STORAGE
# ============================================================

print("\nPreparing storage partitions...")

result = result.repartition(
    48,
    "split",
    "fold"
)


# ============================================================
# 13. WRITE TCN DATASET
# ============================================================

print("\nWriting:", OUTPUT)

(
    result
    .write
    .mode("overwrite")
    .parquet(OUTPUT)
)


# ============================================================
# 14. WRITE VOCABULARY
# ============================================================

print("\nWriting:", VOCAB_OUTPUT)

vocab_rows = [
    (api_path, api_id)
    for api_path, api_id in api_to_id.items()
]

vocab_df = spark.createDataFrame(
    vocab_rows,
    ["api_path", "api_id"]
)

(
    vocab_df
    .coalesce(1)
    .write
    .mode("overwrite")
    .parquet(VOCAB_OUTPUT)
)


# ============================================================
# 15. COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("TCN DATA PREPARATION COMPLETE")
print("=" * 70)

print(
    "Sequences :",
    f"{total_sequences:,}"
)

print(
    "Length    :",
    L
)

print(
    "Vocabulary:",
    len(api_to_id)
)

print(
    "Dataset   :",
    OUTPUT
)

print(
    "Vocabulary:",
    VOCAB_OUTPUT
)

spark.stop()