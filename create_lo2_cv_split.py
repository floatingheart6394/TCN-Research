import os
import sys

# ------------------------------------------------------------
# Windows Spark / Hadoop configuration
# ------------------------------------------------------------

HADOOP_HOME = r"C:\hadoop"

os.environ["HADOOP_HOME"] = HADOOP_HOME
os.environ["hadoop.home.dir"] = HADOOP_HOME

# Make winutils.exe and hadoop.dll discoverable
os.environ["PATH"] = (
    HADOOP_HOME + r"\bin;" + os.environ["PATH"]
)

# Make Spark use this virtual environment's Python
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession, functions as F
import random

INPUT = "lo2_sequences_L32_spark"
OUTPUT = "lo2_cv_split"

SEED = 42
N_FOLDS = 5
TEST_FRACTION = 0.20

print("=" * 70)
print("LO2 RUN-LEVEL 5-FOLD CROSS-VALIDATION SPLIT")
print("=" * 70)

spark = (
    SparkSession.builder
    .master("local[*]")
    .appName("LO2GroupCVSplit")
    .config("spark.sql.shuffle.partitions", "96")
    .config("spark.driver.extraLibraryPath", r"C:\hadoop\bin")
    .config("spark.executor.extraLibraryPath", r"C:\hadoop\bin")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

# ------------------------------------------------------------
# 1. Read validated sequence dataset
# ------------------------------------------------------------

print("\nReading:", INPUT)

df = spark.read.parquet(INPUT)

print("Sequences:", df.count())

# ------------------------------------------------------------
# 2. Calculate statistics for every run
# ------------------------------------------------------------

run_stats = (
    df.groupBy("run_id")
      .agg(
          F.count("*").alias("total_sequences"),
          F.sum(
              F.when(F.col("sequence_label") == 0, 1).otherwise(0)
          ).alias("normal_sequences"),
          F.sum(
              F.when(F.col("sequence_label") == 1, 1).otherwise(0)
          ).alias("anomalous_sequences")
      )
)

runs = run_stats.collect()

print("Runs:", len(runs))

# ------------------------------------------------------------
# 3. Deterministic ordering
# ------------------------------------------------------------

# Sort by normal-sequence count descending.
#
# This lets us distribute runs with larger normal populations
# across folds instead of accidentally putting most normal
# sequences into one fold.

runs = sorted(
    runs,
    key=lambda x: x["normal_sequences"],
    reverse=True
)

# ------------------------------------------------------------
# 4. Reserve approximately 20% of runs for final test
# ------------------------------------------------------------

random.seed(SEED)

# Shuffle runs first so test selection isn't dependent on
# chronological/run-name ordering.
random.shuffle(runs)

test_run_count = round(len(runs) * TEST_FRACTION)

test_runs = runs[:test_run_count]
development_runs = runs[test_run_count:]

print("\nFinal test runs:", len(test_runs))
print("Development runs:", len(development_runs))

# ------------------------------------------------------------
# 5. Create balanced 5-fold assignment
# ------------------------------------------------------------

# Greedy balancing:
#
# Each next run is assigned to the fold currently having
# the smallest number of normal sequences.

fold_stats = [
    {
        "fold": i,
        "runs": [],
        "normal": 0,
        "anomalous": 0,
        "total": 0
    }
    for i in range(N_FOLDS)
]

# Largest normal populations first
development_runs = sorted(
    development_runs,
    key=lambda x: x["normal_sequences"],
    reverse=True
)

for run in development_runs:

    # Select fold with lowest normal count.
    target = min(
        fold_stats,
        key=lambda x: x["normal"]
    )

    target["runs"].append(run["run_id"])
    target["normal"] += run["normal_sequences"]
    target["anomalous"] += run["anomalous_sequences"]
    target["total"] += run["total_sequences"]

# ------------------------------------------------------------
# 6. Build run assignment table
# ------------------------------------------------------------

assignments = []

test_run_ids = {r["run_id"] for r in test_runs}

for run in test_runs:
    assignments.append(
        (
            run["run_id"],
            "final_test",
            0
        )
    )

for fold in fold_stats:
    for run_id in fold["runs"]:
        assignments.append(
            (
                run_id,
                "development",
                fold["fold"] + 1
            )
        )

assignment_df = spark.createDataFrame(
    assignments,
    ["run_id", "split", "fold"]
)

# ------------------------------------------------------------
# 7. Display assignment summary
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("RUN ASSIGNMENT SUMMARY")
print("=" * 70)

assignment_df.groupBy(
    "split", "fold"
).count().orderBy(
    "split", "fold"
).show()

# ------------------------------------------------------------
# 8. Join assignments with sequence data
# ------------------------------------------------------------

print("Joining sequence data with run assignments...")

labeled_df = (
    df.join(
        assignment_df,
        on="run_id",
        how="inner"
    )
)

# ------------------------------------------------------------
# 9. Verify no sequences were lost
# ------------------------------------------------------------

original_count = df.count()
assigned_count = labeled_df.count()

print("Original sequences:", original_count)
print("Assigned sequences:", assigned_count)

if original_count != assigned_count:
    raise RuntimeError(
        f"Sequence count mismatch: "
        f"{original_count} != {assigned_count}"
    )

# ------------------------------------------------------------
# 10. Verify run uniqueness
# ------------------------------------------------------------

run_overlap = (
    assignment_df
    .groupBy("run_id")
    .count()
    .filter(F.col("count") != 1)
    .count()
)

print("Runs assigned more than once:", run_overlap)

if run_overlap != 0:
    raise RuntimeError("Run leakage detected!")

# ------------------------------------------------------------
# 11. Verify class distribution
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("CLASS DISTRIBUTION")
print("=" * 70)

labeled_df.groupBy(
    "split", "fold", "sequence_label"
).count().orderBy(
    "split", "fold", "sequence_label"
).show(100)

# ------------------------------------------------------------
# 12. Verify run counts
# ------------------------------------------------------------

print("\nRuns per split:")

labeled_df.groupBy(
    "split", "fold"
).agg(
    F.countDistinct("run_id").alias("runs"),
    F.count("*").alias("sequences"),
    F.sum(
        F.when(F.col("sequence_label") == 0, 1).otherwise(0)
    ).alias("normal"),
    F.sum(
        F.when(F.col("sequence_label") == 1, 1).otherwise(0)
    ).alias("anomalous")
).orderBy(
    "split", "fold"
).show()

# ------------------------------------------------------------
# 13. Write ONLY the tiny run-assignment table
# ------------------------------------------------------------

print("\nWriting run assignment table:", OUTPUT)

(
    assignment_df
    .coalesce(1)
    .write
    .mode("overwrite")
    .option("header", True)
    .parquet(OUTPUT)
)

# ------------------------------------------------------------
# 14. Final report
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("GROUP CV SPLIT COMPLETE")
print("=" * 70)

print("Total runs       :", len(runs))
print("Development runs:", len(development_runs))
print("Final test runs  :", len(test_runs))
print("CV folds         :", N_FOLDS)
print("Random seed      :", SEED)

print("\nFold statistics:")

for f in fold_stats:
    print(
        f"Fold {f['fold'] + 1}: "
        f"{len(f['runs'])} runs | "
        f"{f['total']:,} sequences | "
        f"{f['normal']:,} normal | "
        f"{f['anomalous']:,} anomalous"
    )

print("\nFinal test:")
print(
    f"{len(test_runs)} runs | "
    f"{sum(r['total_sequences'] for r in test_runs):,} sequences | "
    f"{sum(r['normal_sequences'] for r in test_runs):,} normal | "
    f"{sum(r['anomalous_sequences'] for r in test_runs):,} anomalous"
)

spark.stop()