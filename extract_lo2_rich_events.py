import os
import re
import csv
from collections import Counter

# ============================================================
# CONFIG
# ============================================================

ROOT = r"D:\Reshma\light-oauth2-logs\light-oauth2-logs"

OUTPUT = "lo2_rich_events_sample.csv"

# Process 5 runs for the diagnostic
MAX_RUNS = 5

# None = all anomaly tests
MAX_ANOMALY_TESTS = None


# ============================================================
# REGEX
# ============================================================

TIMESTAMP_RE = re.compile(
    r"^(\d{2}:\d{2}:\d{2}\.\d{3})"
)

LEVEL_RE = re.compile(
    r"\b(DEBUG|INFO|WARN|WARNING|ERROR|SEVERE|TRACE)\b"
)

API_PATH_RE = re.compile(
    r"(?:path\s*=\s*|normalised\s*=\s*)(/\S+)"
)

STATUS_RE = re.compile(
    r'"statusCode"\s*:\s*(\d{3})'
)

ERROR_CODE_RE = re.compile(
    r'"code"\s*:\s*"([^"]+)"'
)

ERROR_MESSAGE_RE = re.compile(
    r'"message"\s*:\s*"([^"]+)"'
)

SEVERITY_RE = re.compile(
    r'"severity"\s*:\s*"([^"]+)"'
)

EXCEPTION_RE = re.compile(
    r"\b([A-Za-z_$][\w$]*(?:Exception|Error))\b"
)

HANDLER_RE = re.compile(
    r"\b([A-Za-z0-9_$]+Handler)\b"
)

VALIDATION_FIELD_RE = re.compile(
    r",\s*([A-Za-z_][A-Za-z0-9_.]*)\s*\)?\s*$"
)

HTTP_METHOD_RE = re.compile(
    r"\b(GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\b"
)


# ============================================================
# REQUEST / CORRELATION ID REGEX
# ============================================================

# Common forms:
# requestId=...
# request_id=...
# request-id=...
# "requestId":"..."
# requestId: ...

REQUEST_ID_RE = re.compile(
    r'(?:'
    r'"requestId"\s*:\s*"([^"]+)"|'
    r'\brequest[_-]?id\s*[:=]\s*["\']?([A-Za-z0-9._:-]+)'
    r')',
    re.IGNORECASE
)


TRACE_ID_RE = re.compile(
    r'(?:'
    r'"traceId"\s*:\s*"([^"]+)"|'
    r'\btrace[_-]?id\s*[:=]\s*["\']?([A-Za-z0-9._:-]+)'
    r')',
    re.IGNORECASE
)


SPAN_ID_RE = re.compile(
    r'(?:'
    r'"spanId"\s*:\s*"([^"]+)"|'
    r'\bspan[_-]?id\s*[:=]\s*["\']?([A-Za-z0-9._:-]+)'
    r')',
    re.IGNORECASE
)


CORRELATION_ID_RE = re.compile(
    r'(?:'
    r'"correlationId"\s*:\s*"([^"]+)"|'
    r'\bcorrelation[_-]?id\s*[:=]\s*["\']?([A-Za-z0-9._:-]+)'
    r')',
    re.IGNORECASE
)


THREAD_ID_RE = re.compile(
    r'(?:'
    r'"threadId"\s*:\s*"([^"]+)"|'
    r'\bthread[_-]?id\s*[:=]\s*["\']?([A-Za-z0-9._:-]+)'
    r')',
    re.IGNORECASE
)


SESSION_ID_RE = re.compile(
    r'(?:'
    r'"sessionId"\s*:\s*"([^"]+)"|'
    r'\bsession[_-]?id\s*[:=]\s*["\']?([A-Za-z0-9._:-]+)'
    r')',
    re.IGNORECASE
)


# Also check common distributed tracing headers / fields
TRACEPARENT_RE = re.compile(
    r'\btraceparent\s*[:=]\s*["\']?([^\s,"\']+)',
    re.IGNORECASE
)


# ============================================================
# HELPERS
# ============================================================

def clean(value):
    if value is None:
        return ""

    value = value.strip()

    value = value.replace("\x00", " ")

    return value


def first_group(match):
    if match is None:
        return ""

    for group in match.groups():
        if group:
            return clean(group)

    return ""


def normalize_path(path):

    if not path:
        return ""

    path = path.strip()

    path = path.rstrip(" ,.;)")


    # UUID
    path = re.sub(
        r"/[0-9a-fA-F]{8}-"
        r"[0-9a-fA-F]{4}-"
        r"[0-9a-fA-F]{4}-"
        r"[0-9a-fA-F]{4}-"
        r"[0-9a-fA-F]{12}",
        "/{id}",
        path
    )


    # Short hexadecimal IDs
    path = re.sub(
        r"/[0-9a-fA-F]{8}(?=/|$)",
        "/{id}",
        path
    )


    # Special invalid identifiers
    path = path.replace(
        "/none",
        "/{none}"
    )

    path = path.replace(
        "/not_a_client_id",
        "/{invalid_client_id}"
    )

    path = path.replace(
        "/not_service_id",
        "/{invalid_service_id}"
    )

    path = path.replace(
        "/AAAAAA",
        "/{invalid_token}"
    )

    return path


def path_features(path):

    if not path:

        return {
            "path_depth": 0,
            "path_has_uuid": 0,
            "path_has_none": 0,
            "path_has_invalid_client": 0,
            "path_has_invalid_service": 0,
            "path_has_AAAAAA": 0,
        }


    return {

        "path_depth": path.count("/"),

        "path_has_uuid": int(
            bool(
                re.search(
                    r"[0-9a-fA-F]{8}-"
                    r"[0-9a-fA-F]{4}-"
                    r"[0-9a-fA-F]{4}-"
                    r"[0-9a-fA-F]{4}-"
                    r"[0-9a-fA-F]{12}",
                    path
                )
            )
        ),

        "path_has_none": int(
            "/none" in path
        ),

        "path_has_invalid_client": int(
            "not_a_client_id" in path
        ),

        "path_has_invalid_service": int(
            "not_service_id" in path
        ),

        "path_has_AAAAAA": int(
            "AAAAAA" in path
        ),
    }


# ============================================================
# EVENT EXTRACTION
# ============================================================

def extract_event(line, previous_event=None):

    timestamp_match = TIMESTAMP_RE.search(line)


    # --------------------------------------------------------
    # Continuation line
    # --------------------------------------------------------

    if not timestamp_match:

        if previous_event is not None:

            exception_match = EXCEPTION_RE.search(line)

            if exception_match:

                previous_event["exception_type"] = (
                    exception_match.group(1)
                )

                previous_event["exception_flag"] = 1


            if "Caused by:" in line:

                previous_event["exception_flag"] = 1


            if "Exception:" in line:

                previous_event["exception_flag"] = 1

        return None


    timestamp = timestamp_match.group(1)


    # --------------------------------------------------------
    # Level
    # --------------------------------------------------------

    level_match = LEVEL_RE.search(line)

    level = (
        level_match.group(1).upper()
        if level_match
        else ""
    )


    # --------------------------------------------------------
    # API path
    # --------------------------------------------------------

    path_match = API_PATH_RE.search(line)

    api_path = (
        path_match.group(1)
        if path_match
        else ""
    )

    api_path = clean(api_path)

    normalized = normalize_path(api_path)


    # --------------------------------------------------------
    # Status
    # --------------------------------------------------------

    status_match = STATUS_RE.search(line)

    status_code = (
        int(status_match.group(1))
        if status_match
        else None
    )


    # --------------------------------------------------------
    # Error information
    # --------------------------------------------------------

    error_code_match = ERROR_CODE_RE.search(line)

    error_code = (
        error_code_match.group(1)
        if error_code_match
        else ""
    )


    error_message_match = ERROR_MESSAGE_RE.search(line)

    error_message = (
        error_message_match.group(1)
        if error_message_match
        else ""
    )


    severity_match = SEVERITY_RE.search(line)

    severity = (
        severity_match.group(1)
        if severity_match
        else ""
    )


    # --------------------------------------------------------
    # Exception
    # --------------------------------------------------------

    exception_match = EXCEPTION_RE.search(line)

    exception_type = (
        exception_match.group(1)
        if exception_match
        else ""
    )


    # --------------------------------------------------------
    # Handler
    # --------------------------------------------------------

    handler_match = HANDLER_RE.search(line)

    handler = (
        handler_match.group(1)
        if handler_match
        else ""
    )


    # --------------------------------------------------------
    # Validation field
    # --------------------------------------------------------

    validation_field = ""

    if (
        "validate(" in line
        and "," in line
    ):

        match = VALIDATION_FIELD_RE.search(line)

        if match:

            validation_field = (
                match.group(1)
            )


    # --------------------------------------------------------
    # HTTP method
    # --------------------------------------------------------

    method_match = HTTP_METHOD_RE.search(line)

    http_method = (
        method_match.group(1)
        if method_match
        else ""
    )


    # ========================================================
    # REQUEST / TRACE / CORRELATION IDENTIFIERS
    # ========================================================

    request_id = first_group(
        REQUEST_ID_RE.search(line)
    )

    trace_id = first_group(
        TRACE_ID_RE.search(line)
    )

    span_id = first_group(
        SPAN_ID_RE.search(line)
    )

    correlation_id = first_group(
        CORRELATION_ID_RE.search(line)
    )

    thread_id = first_group(
        THREAD_ID_RE.search(line)
    )

    session_id = first_group(
        SESSION_ID_RE.search(line)
    )

    traceparent = first_group(
        TRACEPARENT_RE.search(line)
    )


    # --------------------------------------------------------
    # Semantic flags
    # --------------------------------------------------------

    lower = line.lower()


    error_flag = int(
        level in {"ERROR", "SEVERE"}
        or (
            status_code is not None
            and status_code >= 400
        )
        or bool(error_code)
        or bool(exception_type)
        or "error" in lower
        or "exception" in lower
    )


    exception_flag = int(
        bool(exception_type)
        or "exception" in lower
        or "caused by:" in lower
        or "traceback" in lower
    )


    authentication_success = int(
        "authenticated" in lower
        or
        "authentication outcome was authenticated"
        in lower
    )


    authentication_failure = int(
        "not authenticated" in lower
        or
        "authentication failed" in lower
        or
        "unauthorized" in lower
    )


    validation_flag = int(
        "validate(" in lower
        or
        "validator" in lower
        or
        "validation" in lower
    )


    # --------------------------------------------------------
    # Path features
    # --------------------------------------------------------

    pf = path_features(api_path)


    # --------------------------------------------------------
    # Event
    # --------------------------------------------------------

    event = {

        "timestamp": timestamp,

        "api_path": api_path,

        "normalized_api_path": normalized,

        "http_method": http_method,

        "status_code": (
            ""
            if status_code is None
            else status_code
        ),

        "log_level": level,

        "handler": handler,

        "exception_type": exception_type,

        "error_code": error_code,

        "error_message": error_message,

        "severity": severity,

        "validation_field": validation_field,


        # Request correlation
        "request_id": request_id,

        "trace_id": trace_id,

        "span_id": span_id,

        "correlation_id": correlation_id,

        "thread_id": thread_id,

        "session_id": session_id,

        "traceparent": traceparent,


        # Semantic features
        "error_flag": error_flag,

        "exception_flag": exception_flag,

        "authentication_success": (
            authentication_success
        ),

        "authentication_failure": (
            authentication_failure
        ),

        "validation_flag": validation_flag,

        **pf,
    }


    return event


# ============================================================
# DISCOVER RUNS
# ============================================================

run_dirs = sorted([
    os.path.join(ROOT, x)
    for x in os.listdir(ROOT)

    if (
        x.startswith("oauth2_logs_LO2_run_")
        and
        os.path.isdir(
            os.path.join(ROOT, x)
        )
    )
])


if not run_dirs:

    raise RuntimeError(
        "No LO2 run directories found."
    )


selected_runs = run_dirs[:MAX_RUNS]


print("=" * 80)
print("LO2 RICH RAW-LOG EXTRACTION")
print("=" * 80)

print("\nRoot:")
print(ROOT)

print("\nRuns available:", len(run_dirs))
print("Runs selected :", len(selected_runs))


# ============================================================
# DISCOVER TEST DIRECTORIES
# ============================================================

all_events = []


for run_dir in selected_runs:

    run_id = os.path.basename(
        run_dir
    )


    test_dirs = sorted([
        os.path.join(run_dir, x)

        for x in os.listdir(run_dir)

        if os.path.isdir(
            os.path.join(run_dir, x)
        )
    ])


    # Put correct first

    test_dirs.sort(
        key=lambda x:
        (
            0
            if
            os.path.basename(x)
            == "correct"
            else 1,

            os.path.basename(x)
        )
    )


    anomaly_count = 0


    for test_dir in test_dirs:

        test_type = os.path.basename(
            test_dir
        )


        is_anomaly = (
            test_type != "correct"
        )


        if (
            is_anomaly
            and
            MAX_ANOMALY_TESTS
            is not None
        ):

            if anomaly_count >= MAX_ANOMALY_TESTS:

                continue

            anomaly_count += 1


        print(
            "\nProcessing:",
            run_id,
            "/",
            test_type
        )


        # ----------------------------------------------------
        # Every service log file
        # ----------------------------------------------------

        for root, dirs, filenames in os.walk(
            test_dir
        ):

            for filename in filenames:

                if not filename.endswith(".log"):

                    continue


                path = os.path.join(
                    root,
                    filename
                )


                # Infer service from filename

                service = ""


                match = re.search(
                    r"oauth2-(.+?)-\d+\.log$",
                    filename
                )


                if match:

                    service = match.group(1)


                previous_event = None


                try:

                    with open(
                        path,
                        "r",
                        encoding="utf-8",
                        errors="replace"
                    ) as f:

                        for line in f:

                            line = line.rstrip(
                                "\r\n"
                            )


                            event = extract_event(
                                line,
                                previous_event
                            )


                            if event is None:

                                continue


                            event["run_id"] = run_id

                            event["test_type"] = test_type

                            event["service"] = service

                            event["source_file"] = filename

                            event["label"] = int(
                                is_anomaly
                            )


                            all_events.append(
                                event
                            )


                            previous_event = event


                except Exception as e:

                    print(
                        "ERROR reading:",
                        path
                    )

                    print(
                        " ",
                        repr(e)
                    )


# ============================================================
# SAVE
# ============================================================

columns = [

    "run_id",

    "test_type",

    "service",

    "timestamp",

    "api_path",

    "normalized_api_path",

    "http_method",

    "status_code",

    "log_level",

    "handler",

    "exception_type",

    "error_code",

    "error_message",

    "severity",

    "validation_field",


    # Request correlation IDs

    "request_id",

    "trace_id",

    "span_id",

    "correlation_id",

    "thread_id",

    "session_id",

    "traceparent",


    # Semantic features

    "error_flag",

    "exception_flag",

    "authentication_success",

    "authentication_failure",

    "validation_flag",


    # Path features

    "path_depth",

    "path_has_uuid",

    "path_has_none",

    "path_has_invalid_client",

    "path_has_invalid_service",

    "path_has_AAAAAA",


    "source_file",

    "label",
]


print("\n" + "=" * 80)
print("WRITING OUTPUT")
print("=" * 80)


with open(
    OUTPUT,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=columns
    )

    writer.writeheader()


    for event in all_events:

        writer.writerow({

            key: event.get(
                key,
                ""
            )

            for key in columns
        })


print(
    "\nSaved:",
    OUTPUT
)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("EXTRACTION SUMMARY")
print("=" * 80)


print(
    "\nTotal extracted events:",
    len(all_events)
)


label_counts = Counter(
    e["label"]
    for e in all_events
)


print("\nLabels:")

print(
    "Normal  (0):",
    label_counts[0]
)

print(
    "Anomaly (1):",
    label_counts[1]
)


# ============================================================
# RUN SUMMARY
# ============================================================

print("\nRuns extracted:")

run_counter = Counter(
    e["run_id"]
    for e in all_events
)

for run_id, count in run_counter.items():

    print(
        f"  {run_id}: {count:,} events"
    )


# ============================================================
# TEST SUMMARY
# ============================================================

print("\nTests extracted:")

test_counter = Counter(
    e["test_type"]
    for e in all_events
)

print(
    "  Number of test types:",
    len(test_counter)
)


# ============================================================
# STATUS
# ============================================================

status_present = [

    e
    for e in all_events

    if e["status_code"] != ""
]


print("\nStatus codes present:")

print(
    len(status_present),
    "/",
    len(all_events)
)


print("\nStatus-code distribution:")


status_counter = Counter(
    str(e["status_code"])
    for e in status_present
)


for k, v in status_counter.most_common():

    print(
        f"  {k}: {v}"
    )


# ============================================================
# ERROR
# ============================================================

error_events = [

    e
    for e in all_events

    if e["error_flag"] == 1
]


print("\nError-flagged events:")

print(
    len(error_events)
)


# ============================================================
# EXCEPTIONS
# ============================================================

exception_events = [

    e
    for e in all_events

    if e["exception_flag"] == 1
]


print("\nException events:")

print(
    len(exception_events)
)


print("\nTop exception types:")


exception_counter = Counter(

    e["exception_type"]

    for e in exception_events

    if e["exception_type"]
)


for k, v in exception_counter.most_common(15):

    print(
        f"  {k}: {v}"
    )


# ============================================================
# ERROR CODES
# ============================================================

print("\nTop error codes:")


error_code_counter = Counter(

    e["error_code"]

    for e in all_events

    if e["error_code"]
)


for k, v in error_code_counter.most_common(15):

    print(
        f"  {k}: {v}"
    )


# ============================================================
# HANDLERS
# ============================================================

print("\nTop handlers:")


handler_counter = Counter(

    e["handler"]

    for e in all_events

    if e["handler"]
)


for k, v in handler_counter.most_common(15):

    print(
        f"  {k}: {v}"
    )


# ============================================================
# LOG LEVELS
# ============================================================

print("\nLog levels:")


level_counter = Counter(
    e["log_level"]
    for e in all_events
)


for k, v in level_counter.most_common():

    print(
        f"  {k}: {v}"
    )


# ============================================================
# REQUEST ID DIAGNOSTICS
# ============================================================

print("\n" + "=" * 80)
print("REQUEST / TRACE CORRELATION DIAGNOSTIC")
print("=" * 80)


correlation_fields = [

    "request_id",

    "trace_id",

    "span_id",

    "correlation_id",

    "thread_id",

    "session_id",

    "traceparent",
]


for field in correlation_fields:

    present = [

        e[field]

        for e in all_events

        if e[field]
    ]


    unique_values = set(
        present
    )


    print(
        f"\n{field}:"
    )

    print(
        f"  Events with value : {len(present):,}"
    )

    print(
        f"  Unique values     : {len(unique_values):,}"
    )


    if present:

        print(
            "  Example values:"
        )

        for value in list(
            unique_values
        )[:5]:

            print(
                "   ",
                value
            )


# ============================================================
# CORRELATION COVERAGE BY SERVICE
# ============================================================

print("\n" + "=" * 80)
print("CORRELATION COVERAGE BY SERVICE")
print("=" * 80)


services = sorted(
    set(
        e["service"]
        for e in all_events
    )
)


for service in services:

    service_events = [

        e
        for e in all_events

        if e["service"] == service
    ]


    print(
        f"\nService: {service}"
    )

    print(
        "  Events:",
        len(service_events)
    )


    for field in correlation_fields:

        count = sum(
            bool(e[field])
            for e in service_events
        )


        if count:

            print(
                f"  {field:18s}: "
                f"{count:,} "
                f"({count / len(service_events):.2%})"
            )


# ============================================================
# NORMAL VS ANOMALY FEATURE RATES
# ============================================================

print("\n" + "=" * 80)
print("NORMAL VS ANOMALY FEATURE RATES")
print("=" * 80)


numeric_features = [

    "error_flag",

    "exception_flag",

    "authentication_success",

    "authentication_failure",

    "validation_flag",

    "path_has_uuid",

    "path_has_none",

    "path_has_invalid_client",

    "path_has_invalid_service",

    "path_has_AAAAAA",
]


for feature in numeric_features:

    normal = [

        e[feature]

        for e in all_events

        if e["label"] == 0
    ]


    anomaly = [

        e[feature]

        for e in all_events

        if e["label"] == 1
    ]


    if not normal or not anomaly:

        continue


    normal_rate = (
        sum(normal)
        /
        len(normal)
    )


    anomaly_rate = (
        sum(anomaly)
        /
        len(anomaly)
    )


    print(

        f"{feature:30s} "

        f"normal={normal_rate:.6f} "

        f"anomaly={anomaly_rate:.6f}"
    )


# ============================================================
# DONE
# ============================================================

print("\n" + "=" * 80)
print("RAW-LOG INSPECTION COMPLETE")
print("=" * 80)

print(
    "\nIMPORTANT:"
)

print(
    "The next step is to inspect the correlation-ID "
    "coverage above before building interactions."
)