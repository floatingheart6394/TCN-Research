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
from pyspark.sql.window import Window


# ============================================================
# CONFIGURATION
# ============================================================

INPUT = "lo2_sequences_L32_spark"

print("=" * 70)
print("LO2 SPARK FEATURE CHARACTERIZATION")
print("=" * 70)


spark = (
    SparkSession.builder
    .master("local[*]")
    .appName("LO2FeatureCharacterization")
    .config("spark.sql.shuffle.partitions", "96")
    .config("spark.driver.extraLibraryPath", r"C:\hadoop\bin")
    .config("spark.executor.extraLibraryPath", r"C:\hadoop\bin")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# ============================================================
# 1. READ DATASET
# ============================================================

print("\nReading:", INPUT)

df = spark.read.parquet(INPUT)

total_sequences = df.count()

print("Total sequences:", f"{total_sequences:,}")

print("\nSchema:")
df.printSchema()


# ============================================================
# 2. BASIC DATASET STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("1. BASIC DATASET STATISTICS")
print("=" * 70)

print("\nRuns:")
print(df.select("run_id").distinct().count())

print("\nTest types:")
print(df.select("test_type").distinct().count())

print("\nServices:")
print(df.select("service").distinct().count())

print("\nSequence lengths:")

df.select(
    F.size("sequence_paths").alias("sequence_length")
).groupBy(
    "sequence_length"
).count().orderBy(
    "sequence_length"
).show()


# ============================================================
# 3. CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("2. CLASS DISTRIBUTION")
print("=" * 70)

class_dist = (
    df.groupBy("sequence_label")
      .count()
      .withColumn(
          "percentage",
          F.round(
              F.col("count") * 100 / F.lit(total_sequences),
              4
          )
      )
      .orderBy("sequence_label")
)

class_dist.show()

print("""
Interpretation:
0 = NORMAL
1 = ANOMALOUS
""")


# ============================================================
# 4. API ENDPOINT VOCABULARY
# ============================================================

print("\n" + "=" * 70)
print("3. API ENDPOINT VOCABULARY")
print("=" * 70)

# Explode 32 API calls from every sequence.
events = (
    df.select(
        "sequence_label",
        F.explode("sequence_paths").alias("api_path")
    )
)

total_api_events = events.count()

unique_paths = events.select("api_path").distinct().count()

print("Total API events represented:", f"{total_api_events:,}")
print("Unique normalized API paths:", unique_paths)

print("\nMost frequent API paths:")

(
    events.groupBy("api_path")
    .count()
    .orderBy(F.desc("count"))
    .show(30, truncate=False)
)


# ============================================================
# 5. API PATH DISTRIBUTION BY CLASS
# ============================================================

print("\n" + "=" * 70)
print("4. API PATH DISTRIBUTION BY CLASS")
print("=" * 70)

print("\nNormal sequences - most frequent API paths:")

(
    events.filter(F.col("sequence_label") == 0)
    .groupBy("api_path")
    .count()
    .orderBy(F.desc("count"))
    .show(20, truncate=False)
)

print("\nAnomalous sequences - most frequent API paths:")

(
    events.filter(F.col("sequence_label") == 1)
    .groupBy("api_path")
    .count()
    .orderBy(F.desc("count"))
    .show(20, truncate=False)
)


# ============================================================
# 6. SEQUENCE DIVERSITY
# ============================================================

print("\n" + "=" * 70)
print("5. SEQUENCE DIVERSITY")
print("=" * 70)

# Number of distinct API endpoints in each 32-event sequence.

sequence_diversity = (
    df.select(
        "sequence_label",
        F.size(
            F.array_distinct("sequence_paths")
        ).alias("unique_endpoints")
    )
)

print("\nUnique endpoints per sequence:")

(
    sequence_diversity
    .groupBy("sequence_label")
    .agg(
        F.count("*").alias("sequences"),
        F.avg("unique_endpoints").alias("mean_unique_endpoints"),
        F.min("unique_endpoints").alias("min_unique_endpoints"),
        F.max("unique_endpoints").alias("max_unique_endpoints"),
        F.stddev("unique_endpoints").alias("std_unique_endpoints")
    )
    .orderBy("sequence_label")
    .show()
)


# ============================================================
# 7. REPETITION / CONCENTRATION
# ============================================================

print("\n" + "=" * 70)
print("6. ENDPOINT REPETITION")
print("=" * 70)

# For each sequence:
#   32 total events
#   number of unique endpoints
#   repeated events = 32 - unique endpoints

repetition = (
    df.select(
        "sequence_label",
        (
            F.lit(32)
            - F.size(F.array_distinct("sequence_paths"))
        ).alias("repeated_events")
    )
)

print("\nRepeated events per sequence:")

(
    repetition
    .groupBy("sequence_label")
    .agg(
        F.avg("repeated_events").alias("mean_repeated_events"),
        F.min("repeated_events").alias("min_repeated_events"),
        F.max("repeated_events").alias("max_repeated_events")
    )
    .orderBy("sequence_label")
    .show()
)


# ============================================================
# 8. SERVICE DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("7. SERVICE DISTRIBUTION")
print("=" * 70)

print("\nSequences by service:")

(
    df.groupBy("service")
    .count()
    .orderBy(F.desc("count"))
    .show()
)

print("\nService × class:")

(
    df.groupBy(
        "service",
        "sequence_label"
    )
    .count()
    .orderBy(
        "service",
        "sequence_label"
    )
    .show(100)
)


# ============================================================
# 9. TEST TYPE DISTRIBUTION
# ============================================================

print("\n" + "=" * 70)
print("8. TEST TYPE DISTRIBUTION")
print("=" * 70)

(
    df.groupBy("test_type")
    .agg(
        F.count("*").alias("sequences"),
        F.sum(
            F.when(F.col("sequence_label") == 0, 1)
             .otherwise(0)
        ).alias("normal"),
        F.sum(
            F.when(F.col("sequence_label") == 1, 1)
             .otherwise(0)
        ).alias("anomalous")
    )
    .orderBy("test_type")
    .show(60, truncate=False)
)


# ============================================================
# 10. SERVICE × TEST TYPE
# ============================================================

print("\n" + "=" * 70)
print("9. SERVICE × TEST TYPE COVERAGE")
print("=" * 70)

combination_count = (
    df.select(
        "service",
        "test_type"
    )
    .distinct()
    .count()
)

print("Service × test-type combinations:", combination_count)

expected_combinations = 6 * 54

print("Expected combinations:", expected_combinations)

if combination_count == expected_combinations:
    print("Coverage: COMPLETE")
else:
    print("Coverage: INCOMPLETE")


# ============================================================
# 11. API TRANSITION ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("10. API TRANSITION ANALYSIS")
print("=" * 70)

# ------------------------------------------------------------
# Explode each 32-event sequence while preserving position
# ------------------------------------------------------------

positions = (
    df.select(
        "run_id",
        "test_type",
        "service",
        "sequence_id",
        "sequence_label",
        F.posexplode("sequence_paths").alias(
            "position",
            "api_path"
        )
    )
)

print(
    "\nTotal sequence events after explosion:",
    f"{positions.count():,}"
)

# ------------------------------------------------------------
# Get next API event within each sequence
# ------------------------------------------------------------

next_window = (
    Window
    .partitionBy(
        "run_id",
        "test_type",
        "service",
        "sequence_id"
    )
    .orderBy("position")
)

positions = positions.withColumn(
    "next_api_path",
    F.lead("api_path").over(next_window)
)

# ------------------------------------------------------------
# Create transitions
# ------------------------------------------------------------

transitions = (
    positions
    .filter(F.col("next_api_path").isNotNull())
    .select(
        "run_id",
        "test_type",
        "service",
        "sequence_id",
        "sequence_label",
        "api_path",
        "next_api_path"
    )
)

print(
    "Total transitions:",
    f"{transitions.count():,}"
)

# ============================================================
# 12. MOST FREQUENT TRANSITIONS
# ============================================================

print("\n" + "=" * 70)
print("11. MOST FREQUENT API TRANSITIONS")
print("=" * 70)

print("\nOverall:")

(
    transitions
    .groupBy(
        "api_path",
        "next_api_path"
    )
    .count()
    .orderBy(F.desc("count"))
    .show(30, truncate=False)
)

# ------------------------------------------------------------
# Normal transitions
# ------------------------------------------------------------

print("\nNormal sequences:")

(
    transitions
    .filter(F.col("sequence_label") == 0)
    .groupBy(
        "api_path",
        "next_api_path"
    )
    .count()
    .orderBy(F.desc("count"))
    .show(20, truncate=False)
)

# ------------------------------------------------------------
# Anomalous transitions
# ------------------------------------------------------------

print("\nAnomalous sequences:")

(
    transitions
    .filter(F.col("sequence_label") == 1)
    .groupBy(
        "api_path",
        "next_api_path"
    )
    .count()
    .orderBy(F.desc("count"))
    .show(20, truncate=False)
)


# ============================================================
# 13. UNIQUE TRANSITION VOCABULARY
# ============================================================

print("\n" + "=" * 70)
print("12. TRANSITION VOCABULARY")
print("=" * 70)

unique_transitions = (
    transitions
    .select(
        "api_path",
        "next_api_path"
    )
    .distinct()
    .count()
)

print(
    "Unique API transitions:",
    unique_transitions
)

# There can be at most:
#
# 23 × 23 = 529
#
# possible directed transitions.

print(
    "Maximum possible directed transitions:",
    23 * 23
)


# ============================================================
# 14. TRANSITION DIVERSITY PER SEQUENCE
# ============================================================

print("\n" + "=" * 70)
print("13. SEQUENCE TRANSITION DIVERSITY")
print("=" * 70)

sequence_transition_diversity = (
    transitions
    .groupBy(
        "run_id",
        "test_type",
        "service",
        "sequence_id",
        "sequence_label"
    )
    .agg(
        F.countDistinct(
            F.struct(
                "api_path",
                "next_api_path"
            )
        ).alias("unique_transitions")
    )
)

print("\nTransition diversity by class:")

(
    sequence_transition_diversity
    .groupBy("sequence_label")
    .agg(
        F.count("*").alias("sequences"),

        F.avg("unique_transitions")
        .alias("mean_unique_transitions"),

        F.min("unique_transitions")
        .alias("min_unique_transitions"),

        F.max("unique_transitions")
        .alias("max_unique_transitions"),

        F.stddev("unique_transitions")
        .alias("std_unique_transitions")
    )
    .orderBy("sequence_label")
    .show()
)


# ============================================================
# 15. TRANSITION DISTRIBUTION BY CLASS
# ============================================================

print("\n" + "=" * 70)
print("14. TRANSITION DISTRIBUTION BY CLASS")
print("=" * 70)

transition_class_counts = (
    transitions
    .groupBy(
        "api_path",
        "next_api_path",
        "sequence_label"
    )
    .count()
)

# Total transitions in each class
class_transition_totals = (
    transitions
    .groupBy("sequence_label")
    .count()
    .withColumnRenamed("count", "class_total")
)

transition_distribution = (
    transition_class_counts
    .join(
        class_transition_totals,
        on="sequence_label",
        how="inner"
    )
    .withColumn(
        "percentage",
        F.round(
            F.col("count") * 100 /
            F.col("class_total"),
            6
        )
    )
)

print("\nNormal transition distribution:")

(
    transition_distribution
    .filter(F.col("sequence_label") == 0)
    .orderBy(F.desc("percentage"))
    .show(20, truncate=False)
)

print("\nAnomalous transition distribution:")

(
    transition_distribution
    .filter(F.col("sequence_label") == 1)
    .orderBy(F.desc("percentage"))
    .show(20, truncate=False)
)


# ============================================================
# 16. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FEATURE CHARACTERIZATION COMPLETE")
print("=" * 70)

print(
    "Total sequences      :",
    f"{total_sequences:,}"
)

print(
    "API events            :",
    f"{total_api_events:,}"
)

print(
    "Unique endpoints      :",
    unique_paths
)

print(
    "Unique transitions    :",
    unique_transitions
)

print(
    "Runs                  :",
    df.select("run_id").distinct().count()
)

print(
    "Test types            :",
    df.select("test_type").distinct().count()
)

print(
    "Services              :",
    df.select("service").distinct().count()
)

print("\n" + "=" * 70)
print("INTERPRETATION")
print("=" * 70)

print("""
The endpoint vocabulary is small, while sequences contain
substantial repetition.

Therefore, temporal ordering and API-to-API transitions are
potentially more informative than endpoint frequency alone.

These results will be used to determine the final TCN
input representation and architecture.
""")

spark.stop()