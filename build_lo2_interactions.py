import pandas as pd
import numpy as np
import re

INPUT = "lo2_rich_events_sample.csv"
OUTPUT = "lo2_interactions_sample.csv"

print("=" * 80)
print("LO2 INTERACTION-LEVEL FEATURE CONSTRUCTION")
print("=" * 80)

df = pd.read_csv(INPUT)

print("\nInput rows:", len(df))

# ------------------------------------------------------------------
# Clean
# ------------------------------------------------------------------

for c in [
    "run_id",
    "test_type",
    "service",
    "timestamp",
    "api_path",
    "normalized_api_path",
    "http_method",
    "log_level",
    "handler",
    "exception_type",
    "error_code",
    "error_message",
    "severity",
    "validation_field",
]:
    if c in df.columns:
        df[c] = df[c].fillna("").astype(str)

df["status_code"] = pd.to_numeric(
    df["status_code"],
    errors="coerce"
)

# ------------------------------------------------------------------
# Convert timestamp to milliseconds
# ------------------------------------------------------------------

def timestamp_ms(x):
    try:
        h, m, rest = x.split(":")
        s, ms = rest.split(".")
        return (
            int(h) * 3600000
            + int(m) * 60000
            + int(s) * 1000
            + int(ms)
        )
    except:
        return np.nan


df["timestamp_ms"] = df["timestamp"].apply(
    timestamp_ms
)

# ------------------------------------------------------------------
# API identity
# ------------------------------------------------------------------

def api_category(row):

    p = row["normalized_api_path"].lower()

    if "refresh_token" in p:
        return "REFRESH_TOKEN"

    if "/token" in p:
        return "TOKEN"

    if "/client" in p:
        return "CLIENT"

    if "/user" in p:
        return "USER"

    if "/service" in p:
        return "SERVICE"

    if "/code" in p:
        return "CODE"

    return "OTHER"


df["api_category"] = df.apply(
    api_category,
    axis=1
)

# ------------------------------------------------------------------
# Status features
# ------------------------------------------------------------------

df["status_class"] = 0

df.loc[
    df["status_code"].between(200, 299),
    "status_class"
] = 2

df.loc[
    df["status_code"].between(300, 399),
    "status_class"
] = 3

df.loc[
    df["status_code"].between(400, 499),
    "status_class"
] = 4

df.loc[
    df["status_code"].between(500, 599),
    "status_class"
] = 5

df["status_is_error"] = (
    df["status_code"] >= 400
).astype(int)

# ------------------------------------------------------------------
# Error category
# ------------------------------------------------------------------

def error_category(row):

    code = row["error_code"].upper()
    exc = row["exception_type"].upper()
    msg = row["error_message"].upper()

    if code:
        if "12029" in code:
            return "REFRESH_TOKEN_NOT_FOUND"

        if "10010" in code:
            return "AUTH_OR_REQUEST_ERROR"

        return "KNOWN_ERROR_CODE"

    if "SQLINTEGRITY" in exc:
        return "SQL_INTEGRITY"

    if "NULLPOINTER" in exc:
        return "NULL_POINTER"

    if "SQLERROR" in exc:
        return "SQL_ERROR"

    if "RUNTIMEEXCEPTION" in exc:
        return "RUNTIME_EXCEPTION"

    if "APIEXCEPTION" in exc:
        return "API_EXCEPTION"

    if exc:
        return "OTHER_EXCEPTION"

    if msg:
        return "ERROR_MESSAGE"

    return "NONE"


df["error_category"] = df.apply(
    error_category,
    axis=1
)

# ------------------------------------------------------------------
# Handler category
# ------------------------------------------------------------------

def handler_category(h):

    h = str(h)

    if "Token" in h:
        return "TOKEN_HANDLER"

    if "RefreshToken" in h:
        return "REFRESH_HANDLER"

    if "Client" in h:
        return "CLIENT_HANDLER"

    if "User" in h:
        return "USER_HANDLER"

    if "Service" in h:
        return "SERVICE_HANDLER"

    if "Code" in h:
        return "CODE_HANDLER"

    if "Exception" in h:
        return "EXCEPTION_HANDLER"

    if "LightHttp" in h:
        return "HTTP_HANDLER"

    if h:
        return "OTHER_HANDLER"

    return "NONE"


df["handler_category"] = df[
    "handler"
].apply(handler_category)

# ------------------------------------------------------------------
# Path anomaly
# ------------------------------------------------------------------

df["path_anomaly"] = (
    (
        df["path_has_none"] == 1
    )
    |
    (
        df["path_has_invalid_client"] == 1
    )
    |
    (
        df["path_has_invalid_service"] == 1
    )
    |
    (
        df["path_has_AAAAAA"] == 1
    )
).astype(int)

# ------------------------------------------------------------------
# Interaction construction
#
# We use API-bearing rows as anchors and collect the nearest
# meaningful response/error information around them.
# ------------------------------------------------------------------

groups = [
    "run_id",
    "test_type",
    "service"
]

interaction_rows = []

for keys, group in df.groupby(
    groups,
    sort=False
):

    group = group.sort_values(
        "timestamp_ms"
    ).reset_index(drop=True)

    # API-bearing events
    anchors = group[
        group["normalized_api_path"] != ""
    ]

    if len(anchors) == 0:
        continue

    times = group[
        "timestamp_ms"
    ].values

    for _, anchor in anchors.iterrows():

        t = anchor["timestamp_ms"]

        if pd.isna(t):
            continue

        # ----------------------------------------------------------
        # Look around the API event.
        # 1 second is deliberately conservative for the pilot.
        # ----------------------------------------------------------

        nearby = group[
            (group["timestamp_ms"] >= t - 1000)
            &
            (group["timestamp_ms"] <= t + 1000)
        ]

        # ----------------------------------------------------------
        # Select the closest status
        # ----------------------------------------------------------

        status_rows = nearby[
            nearby["status_code"].notna()
        ].copy()

        if len(status_rows):

            status_rows["distance"] = (
                status_rows["timestamp_ms"] - t
            ).abs()

            status_row = status_rows.sort_values(
                "distance"
            ).iloc[0]

            status_code = int(
                status_row["status_code"]
            )

        else:
            status_code = 0

        # ----------------------------------------------------------
        # Any exception nearby?
        # ----------------------------------------------------------

        exception_rows = nearby[
            nearby["exception_flag"] == 1
        ]

        exception_flag = int(
            len(exception_rows) > 0
        )

        exception_type = ""

        if len(exception_rows):

            exception_type = (
                exception_rows["exception_type"]
                .replace("", np.nan)
                .dropna()
                .iloc[0]
                if (
                    exception_rows[
                        "exception_type"
                    ]
                    .replace("", np.nan)
                    .notna()
                    .any()
                )
                else ""
            )

        # ----------------------------------------------------------
        # Error codes nearby
        # ----------------------------------------------------------

        error_rows = nearby[
            nearby["error_code"] != ""
        ]

        error_code = ""

        if len(error_rows):

            error_code = (
                error_rows["error_code"]
                .iloc[0]
            )

        # ----------------------------------------------------------
        # Authentication
        # ----------------------------------------------------------

        auth_success = int(
            nearby[
                "authentication_success"
            ].max()
            if len(nearby)
            else 0
        )

        auth_failure = int(
            nearby[
                "authentication_failure"
            ].max()
            if len(nearby)
            else 0
        )

        # ----------------------------------------------------------
        # Validation
        # ----------------------------------------------------------

        validation = int(
            nearby[
                "validation_flag"
            ].max()
            if len(nearby)
            else 0
        )

        # ----------------------------------------------------------
        # Log-level indicators
        # ----------------------------------------------------------

        error_log = int(
            (
                nearby["log_level"]
                .isin(["ERROR", "SEVERE"])
            ).any()
        )

        # ----------------------------------------------------------
        # Handler
        # ----------------------------------------------------------

        handler_rows = nearby[
            nearby["handler"] != ""
        ]

        handler = ""

        if len(handler_rows):
            handler = handler_rows[
                "handler"
            ].iloc[0]

        # ----------------------------------------------------------
        # Temporal density
        # ----------------------------------------------------------

        event_count = len(nearby)

        # Events per second in the interaction window
        event_density = event_count / 2.0

        # ----------------------------------------------------------
        # Interaction record
        # ----------------------------------------------------------

        interaction_rows.append({

            "run_id": keys[0],
            "test_type": keys[1],
            "service": keys[2],

            "timestamp_ms": t,

            "api_category":
                anchor["api_category"],

            "normalized_api_path":
                anchor["normalized_api_path"],

            "path_depth":
                anchor["path_depth"],

            "path_has_uuid":
                anchor["path_has_uuid"],

            "path_anomaly":
                anchor["path_anomaly"],

            "status_code":
                status_code,

            "status_class":
                (
                    status_code // 100
                    if status_code
                    else 0
                ),

            "status_is_error":
                int(status_code >= 400),

            "handler":
                handler,

            "exception_flag":
                exception_flag,

            "exception_type":
                exception_type,

            "error_code":
                error_code,

            "authentication_success":
                auth_success,

            "authentication_failure":
                auth_failure,

            "validation":
                validation,

            "error_log":
                error_log,

            "event_density":
                event_density,

            "local_event_count":
                event_count,

            "label":
                int(anchor["label"])
        })


interactions = pd.DataFrame(
    interaction_rows
)

# ------------------------------------------------------------------
# Remove duplicate API anchors occurring at the same timestamp
# ------------------------------------------------------------------

if len(interactions):

    interactions = interactions.drop_duplicates(
        subset=[
            "run_id",
            "test_type",
            "service",
            "timestamp_ms",
            "normalized_api_path"
        ]
    )

# ------------------------------------------------------------------
# Save
# ------------------------------------------------------------------

interactions.to_csv(
    OUTPUT,
    index=False
)

# ------------------------------------------------------------------
# Report
# ------------------------------------------------------------------

print("\n" + "=" * 80)
print("INTERACTION SUMMARY")
print("=" * 80)

print(
    "\nInteractions:",
    len(interactions)
)

print(
    "\nNormal:",
    (interactions["label"] == 0).sum()
)

print(
    "Anomaly:",
    (interactions["label"] == 1).sum()
)

print("\nAPI categories:")

print(
    interactions[
        "api_category"
    ].value_counts()
)

print("\nStatus classes:")

print(
    interactions[
        "status_class"
    ].value_counts()
)

print("\nStatus codes:")

print(
    interactions[
        "status_code"
    ].value_counts()
    .head(20)
)

print("\nError codes:")

print(
    interactions[
        "error_code"
    ]
    .replace("", np.nan)
    .dropna()
    .value_counts()
)

print("\nException types:")

print(
    interactions[
        "exception_type"
    ]
    .replace("", np.nan)
    .dropna()
    .value_counts()
    .head(15)
)

print("\nNormal vs anomaly feature means:")

features = [
    "path_depth",
    "path_has_uuid",
    "path_anomaly",
    "status_is_error",
    "exception_flag",
    "authentication_success",
    "authentication_failure",
    "validation",
    "error_log",
    "event_density",
    "local_event_count",
]

print(
    interactions.groupby(
        "label"
    )[features].mean().T
)

print("\nSaved:", OUTPUT)

print("\n" + "=" * 80)
print("INTERACTION CONSTRUCTION COMPLETE")
print("=" * 80)