"""
LO2 MEMORY-EFFICIENT STRUCTURED TCN DATASET BUILDER

Input:
    lo2_sequences_L32_spark

Output:
    lo2_tcn_structured

Each sequence:
    32 events × 9 structural features

Features:
    0 -> api_id
    1 -> service_id
    2 -> path_depth
    3 -> component_count
    4 -> has_uuid
    5 -> has_none
    6 -> has_invalid_client_id
    7 -> has_invalid_service_id
    8 -> has_AAAAAA

Important:
    This version works from the already-created 32-event sequence
    dataset instead of reprocessing the 41M+ event CSV.
"""

import os
import re
import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    ArrayType,
    IntegerType,
    FloatType,
    StructType,
    StructField,
    StringType,
)


# ==============================================================
# CONFIGURATION
# ==============================================================

INPUT = "lo2_sequences_L32_spark"
OUTPUT = "lo2_tcn_structured"

SEQUENCE_LENGTH = 32
NUM_FEATURES = 9

# Use modest parallelism for a ~16 GB RAM machine.
SHUFFLE_PARTITIONS = 112


# ==============================================================
# SPARK
# ==============================================================

print("=" * 70)
print("LO2 MEMORY-EFFICIENT STRUCTURED TCN DATASET")
print("=" * 70)

spark = (
    SparkSession.builder
    .appName("LO2StructuredTCN")
    .master("local[4]")
    .config("spark.sql.shuffle.partitions", str(SHUFFLE_PARTITIONS))
    .config("spark.default.parallelism", str(SHUFFLE_PARTITIONS))
    .config("spark.sql.adaptive.enabled", "true")
    .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
    .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
    .config("spark.driver.memory", "5g")
    .config("spark.executor.memory", "5g")
    .config("spark.sql.files.maxPartitionBytes", "64m")
    .config("spark.sql.autoBroadcastJoinThreshold", "10m")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# ==============================================================
# READ EXISTING 32-EVENT SEQUENCE DATASET
# ==============================================================

print("\nReading existing 32-event sequence dataset...")

df = (
    spark.read
    .parquet(INPUT)
    .select(
        "run_id",
        "test_type",
        "service",
        "sequence_id",
        "sequence_paths",
        "sequence_label",
    )
)

print("Sequences:", df.count())


# ==============================================================
# API VOCABULARY
# ==============================================================
#
# This vocabulary is taken from the validated normalized paths.
#
# IMPORTANT:
# We deliberately preserve the 23 categories found in the
# sequence-generation dataset.
# ==============================================================

API_VOCAB = {
    "/oauth2/client": 0,
    "/oauth2/client/none": 1,
    "/oauth2/client/not_a_client_id": 2,
    "/oauth2/client/{clientId}": 3,
    "/oauth2/client/{id}": 4,
    "/oauth2/code": 5,
    "/oauth2/password/none": 6,
    "/oauth2/password/{id}": 7,
    "/oauth2/password/{userId}": 8,
    "/oauth2/refresh_token": 9,
    "/oauth2/refresh_token/AAAAAA": 10,
    "/oauth2/refresh_token/{id}": 11,
    "/oauth2/refresh_token/{refreshToken}": 12,
    "/oauth2/service": 13,
    "/oauth2/service/none": 14,
    "/oauth2/service/not_service_id": 15,
    "/oauth2/service/{id}": 16,
    "/oauth2/service/{serviceId}": 17,
    "/oauth2/token": 18,
    "/oauth2/user": 19,
    "/oauth2/user/none": 20,
    "/oauth2/user/{id}": 21,
    "/oauth2/user/{userId}": 22,
}


SERVICE_VOCAB = {
    "client": 0,
    "code": 1,
    "refresh-token": 2,
    "service": 3,
    "token": 4,
    "user": 5,
}


print("\nAPI vocabulary size:", len(API_VOCAB))
print("Service vocabulary size:", len(SERVICE_VOCAB))


# ==============================================================
# CREATE SPARK MAPS
# ==============================================================

api_map_expr = F.create_map(
    *[
        x
        for item in API_VOCAB.items()
        for x in (F.lit(item[0]), F.lit(item[1]))
    ]
)

service_map_expr = F.create_map(
    *[
        x
        for item in SERVICE_VOCAB.items()
        for x in (F.lit(item[0]), F.lit(item[1]))
    ]
)


# ==============================================================
# FEATURE EXTRACTION FUNCTION
# ==============================================================

def make_event_features(path_col, service_col):
    """
    Converts one API event into a 9-dimensional structural vector.

    Output order:

        [api_id,
         service_id,
         path_depth,
         component_count,
         has_uuid,
         has_none,
         has_invalid_client_id,
         has_invalid_service_id,
         has_AAAAAA]
    """

    api_id = F.coalesce(
        F.element_at(api_map_expr, path_col),
        F.lit(-1)
    )

    service_id = F.coalesce(
        F.element_at(service_map_expr, service_col),
        F.lit(-1)
    )

    # Number of "/" characters.
    path_depth = (
        F.length(path_col)
        - F.length(F.regexp_replace(path_col, "/", ""))
    )

    # Number of path components.
    component_count = path_depth

    # UUID-like identifier.
    has_uuid = F.when(
        F.col("_dummy") == 1,
        1
    ).otherwise(0)

    return api_id


# ==============================================================
# DIRECT ARRAY TRANSFORMATION
# ==============================================================

print("\nExtracting structured TCN features...")


# --------------------------------------------------------------
# API IDs
# --------------------------------------------------------------

api_ids = F.transform(
    "sequence_paths",
    lambda x: F.coalesce(
        F.element_at(api_map_expr, x),
        F.lit(-1)
    ).cast("float")
)


# --------------------------------------------------------------
# SERVICE IDs
# --------------------------------------------------------------

service_ids = F.transform(
    "sequence_paths",
    lambda x: F.lit(0.0)
)


# --------------------------------------------------------------
# Because each sequence belongs to one service, service_id is
# constant across the 32 events.
# --------------------------------------------------------------

service_id_value = F.coalesce(
    F.element_at(
        service_map_expr,
        F.col("service")
    ),
    F.lit(-1)
).cast("float")

service_ids = F.array_repeat(
    service_id_value,
    SEQUENCE_LENGTH
)


# --------------------------------------------------------------
# PATH DEPTH
# --------------------------------------------------------------

path_depths = F.transform(
    "sequence_paths",
    lambda x: (
        F.length(x)
        - F.length(F.regexp_replace(x, "/", ""))
    ).cast("float")
)


# --------------------------------------------------------------
# COMPONENT COUNT
#
# For the normalized OAuth2 paths used here, this is equivalent
# to path depth.
# --------------------------------------------------------------

component_counts = F.transform(
    "sequence_paths",
    lambda x: (
        F.length(x)
        - F.length(F.regexp_replace(x, "/", ""))
    ).cast("float")
)


# --------------------------------------------------------------
# UUID FLAG
# --------------------------------------------------------------

uuid_pattern = (
    r"^[0-9a-fA-F]{8}-"
    r"[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{12}$"
)

has_uuid = F.transform(
    "sequence_paths",
    lambda x: F.when(
        x.rlike(uuid_pattern),
        F.lit(1.0)
    ).otherwise(F.lit(0.0))
)


# --------------------------------------------------------------
# /none FLAG
# --------------------------------------------------------------

has_none = F.transform(
    "sequence_paths",
    lambda x: F.when(
        x.endswith("/none"),
        F.lit(1.0)
    ).otherwise(F.lit(0.0))
)


# --------------------------------------------------------------
# INVALID CLIENT ID
# --------------------------------------------------------------

has_invalid_client_id = F.transform(
    "sequence_paths",
    lambda x: F.when(
        x.contains("not_a_client_id"),
        F.lit(1.0)
    ).otherwise(F.lit(0.0))
)


# --------------------------------------------------------------
# INVALID SERVICE ID
# --------------------------------------------------------------

has_invalid_service_id = F.transform(
    "sequence_paths",
    lambda x: F.when(
        x.contains("not_service_id"),
        F.lit(1.0)
    ).otherwise(F.lit(0.0))
)


# --------------------------------------------------------------
# AAAAAA TOKEN FLAG
# --------------------------------------------------------------

has_aaaaaa = F.transform(
    "sequence_paths",
    lambda x: F.when(
        x.contains("AAAAAA"),
        F.lit(1.0)
    ).otherwise(F.lit(0.0))
)


# ==============================================================
# ZIP FEATURES INTO 32 × 9 MATRIX
# ==============================================================

print("Constructing 32 × 9 feature tensors...")


feature_arrays = F.array(
    api_ids,
    service_ids,
    path_depths,
    component_counts,
    has_uuid,
    has_none,
    has_invalid_client_id,
    has_invalid_service_id,
    has_aaaaaa,
)


# Transpose the 9 × 32 representation into 32 × 9.
#
# Spark's arrays_zip creates:
#
# [
#   {api_id[t0], service_id[t0], ...},
#   {api_id[t1], service_id[t1], ...},
#   ...
# ]
#
# We then convert each struct into a 9-element array.

zipped = F.arrays_zip(
    api_ids,
    service_ids,
    path_depths,
    component_counts,
    has_uuid,
    has_none,
    has_invalid_client_id,
    has_invalid_service_id,
    has_aaaaaa,
)


features = F.transform(
    zipped,
    lambda z: F.array(
        z["0"],
        z["1"],
        z["2"],
        z["3"],
        z["4"],
        z["5"],
        z["6"],
        z["7"],
        z["8"],
    )
)


# ==============================================================
# FINAL DATAFRAME
# ==============================================================

result = (
    df
    .withColumn("features", features)
    .select(
        "run_id",
        "test_type",
        "service",
        "sequence_id",
        "sequence_label",
        "features",
    )
)


# ==============================================================
# VALIDATE BEFORE WRITING
# ==============================================================

print("\nValidating generated tensors...")

print("Schema:")
result.printSchema()


print("\nExample tensor:")

result.select(
    "sequence_label",
    F.size("features").alias("timesteps"),
    F.size(F.element_at("features", 1)).alias("features_per_event"),
).show(5)


# ==============================================================
# CHECK SEQUENCE LENGTH
# ==============================================================

bad_length = (
    result
    .filter(
        (F.size("features") != SEQUENCE_LENGTH)
        |
        (
            F.expr(
                "exists(features, x -> size(x) != 9)"
            )
        )
    )
    .count()
)

print("Invalid tensors:", bad_length)

if bad_length != 0:
    raise RuntimeError(
        "Tensor validation failed: "
        f"{bad_length} invalid sequences."
    )


# ==============================================================
# LABEL DISTRIBUTION
# ==============================================================

print("\nLabel distribution:")

result.groupBy("sequence_label").count().orderBy(
    "sequence_label"
).show()


# ==============================================================
# RUN DISTRIBUTION
# ==============================================================

print("\nRuns:", result.select("run_id").distinct().count())
print("Tests:", result.select("test_type").distinct().count())
print("Services:", result.select("service").distinct().count())


# ==============================================================
# WRITE
# ==============================================================

print("\nWriting structured TCN dataset...")

(
    result
    .repartition(SHUFFLE_PARTITIONS, "run_id")
    .write
    .mode("overwrite")
    .option("compression", "snappy")
    .parquet(OUTPUT)
)


# ==============================================================
# FINAL VALIDATION
# ==============================================================

print("\nFinal dataset validation...")

final_df = spark.read.parquet(OUTPUT)

print("Final sequences:", final_df.count())

print("\nFinal schema:")
final_df.printSchema()

print("\nFinal labels:")
final_df.groupBy("sequence_label").count().orderBy(
    "sequence_label"
).show()

print("\nTensor dimensions:")

final_df.select(
    F.size("features").alias("timesteps"),
    F.size(F.element_at("features", 1)).alias("features_per_event"),
).groupBy(
    "timesteps",
    "features_per_event"
).count().show()


# ==============================================================
# COMPLETE
# ==============================================================

print("=" * 70)
print("STRUCTURED TCN DATASET COMPLETE")
print("=" * 70)

print("Input :", INPUT)
print("Output:", OUTPUT)
print("Timesteps:", SEQUENCE_LENGTH)
print("Features/event:", NUM_FEATURES)

spark.stop()