from pyspark.sql import SparkSession, functions as F

INPUT = "lo2_sequences_L32_spark"

print("=" * 70)
print("LO2 RUN-LEVEL SPLIT ANALYSIS")
print("=" * 70)

spark = (
    SparkSession.builder
    .master("local[*]")
    .appName("LO2RunSplitAnalysis")
    .config("spark.sql.shuffle.partitions", "96")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

df = spark.read.parquet(INPUT)

# ------------------------------------------------------------
# Run-level statistics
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
          ).alias("anomalous_sequences"),
          F.countDistinct("test_type").alias("test_types"),
          F.countDistinct("service").alias("services")
      )
      .orderBy("run_id")
)

print("\nRun statistics:")
run_stats.show(112, truncate=False)

# ------------------------------------------------------------
# Summary
# ------------------------------------------------------------

print("\nSummary of runs:")

run_stats.select(
    "total_sequences",
    "normal_sequences",
    "anomalous_sequences"
).describe().show()

# ------------------------------------------------------------
# Check whether every run has both classes
# ------------------------------------------------------------

print("\nRuns with zero normal sequences:")

run_stats.filter(
    F.col("normal_sequences") == 0
).select(
    "run_id",
    "total_sequences",
    "normal_sequences",
    "anomalous_sequences"
).show(truncate=False)

print("\nRuns with zero anomalous sequences:")

run_stats.filter(
    F.col("anomalous_sequences") == 0
).select(
    "run_id",
    "total_sequences",
    "normal_sequences",
    "anomalous_sequences"
).show(truncate=False)

# ------------------------------------------------------------
# Test-type consistency
# ------------------------------------------------------------

print("\nDistinct test types per run:")

run_stats.groupBy("test_types").count().show()

print("\nDistinct services per run:")

run_stats.groupBy("services").count().show()

spark.stop()