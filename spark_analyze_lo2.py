from pyspark.sql import SparkSession
from pyspark.sql import functions as F

INPUT = "lo2_api_events.csv"

spark = (
    SparkSession.builder
    .master("local[*]")
    .appName("LO2-Spark-Analysis")
    .config("spark.sql.shuffle.partitions", "96")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

print("=" * 70)
print("LO2 SPARK DATASET ANALYSIS")
print("=" * 70)

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

print("\n[1] Loading dataset...")

df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(INPUT)
)

print("Columns:")
print(df.columns)

print("\nSchema:")
df.printSchema()

# ------------------------------------------------------------
# 2. BASIC DATASET SIZE
# ------------------------------------------------------------

print("\n[2] Dataset size...")

total = df.count()

print(f"Total API events: {total:,}")

# ------------------------------------------------------------
# 3. LABEL DISTRIBUTION
# ------------------------------------------------------------

print("\n[3] LABEL DISTRIBUTION")

labels = (
    df.groupBy("label")
      .count()
      .orderBy("label")
)

labels.show()

# ------------------------------------------------------------
# 4. SERVICE DISTRIBUTION
# ------------------------------------------------------------

print("\n[4] SERVICE DISTRIBUTION")

services = (
    df.groupBy("service")
      .count()
      .orderBy(F.desc("count"))
)

services.show()

# ------------------------------------------------------------
# 5. TEST TYPE DISTRIBUTION
# ------------------------------------------------------------

print("\n[5] TEST TYPE DISTRIBUTION")

test_types = (
    df.groupBy("test_type")
      .count()
      .orderBy(F.desc("count"))
)

print(f"Unique test types: {test_types.count()}")

test_types.show(54, truncate=False)

# ------------------------------------------------------------
# 6. RUN DISTRIBUTION
# ------------------------------------------------------------

print("\n[6] RUN DISTRIBUTION")

run_distribution = (
    df.groupBy("run_id")
      .count()
      .orderBy("run_id")
)

print(f"Unique runs: {run_distribution.count()}")

run_distribution.describe("count").show()

# ------------------------------------------------------------
# 7. TEST TYPE × SERVICE
# ------------------------------------------------------------

print("\n[7] TEST TYPE × SERVICE")

combinations = (
    df.select("test_type", "service")
      .distinct()
)

print("Unique combinations:", combinations.count())

print("\nCombinations per service:")
(
    combinations
    .groupBy("service")
    .count()
    .orderBy("service")
    .show()
)

print("\nExpected combinations: 54 × 6 = 324")

# ------------------------------------------------------------
# 8. API ENDPOINT DISTRIBUTION
# ------------------------------------------------------------

print("\n[8] NORMALIZED API ENDPOINT DISTRIBUTION")

endpoints = (
    df.groupBy("normalized_api_path")
      .count()
      .orderBy(F.desc("count"))
)

print("Unique normalized endpoints:", endpoints.count())

endpoints.show(50, truncate=False)

# ------------------------------------------------------------
# 9. RAW API PATH CARDINALITY
# ------------------------------------------------------------

print("\n[9] RAW API PATH CARDINALITY")

raw_paths = df.select("api_path").distinct().count()

print(f"Unique raw API paths: {raw_paths:,}")

# ------------------------------------------------------------
# 10. STATUS CODE DISTRIBUTION
# ------------------------------------------------------------

print("\n[10] STATUS CODE DISTRIBUTION")

(
    df.filter(F.col("status_code").isNotNull())
      .groupBy("status_code")
      .count()
      .orderBy(F.desc("count"))
      .show(30, truncate=False)
)

# ------------------------------------------------------------
# 11. NULL ANALYSIS
# ------------------------------------------------------------

print("\n[11] NULL VALUES")

for column in df.columns:
    null_count = df.filter(F.col(column).isNull()).count()
    print(f"{column:25s}: {null_count:,}")

# ------------------------------------------------------------
# 12. LABEL × SERVICE
# ------------------------------------------------------------

print("\n[12] LABEL × SERVICE")

(
    df.groupBy("service", "label")
      .count()
      .orderBy("service", "label")
      .show()
)

# ------------------------------------------------------------
# 13. LABEL × TEST TYPE
# ------------------------------------------------------------

print("\n[13] LABEL × TEST TYPE")

(
    df.groupBy("test_type", "label")
      .count()
      .orderBy("test_type", "label")
      .show(100, truncate=False)
)

# ------------------------------------------------------------
# COMPLETE
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("SPARK ANALYSIS COMPLETE")
print("=" * 70)

spark.stop()