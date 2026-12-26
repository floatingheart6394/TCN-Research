import re
import csv
from pathlib import Path

ROOT = Path(r"C:\Users\Student\Downloads\light-oauth2-logs\light-oauth2-logs")

RUN = ROOT / "oauth2_logs_LO2_run_1738661358"

OUTPUT = ROOT / "lo2_structured_sample.csv"

# Timestamp
TIMESTAMP_RE = re.compile(
    r"^(\d{2}:\d{2}:\d{2}\.\d{3})"
)

# Log level
LEVEL_RE = re.compile(
    r"\s(DEBUG|INFO|WARN|ERROR|TRACE)\s"
)

# API path
PATH_RE = re.compile(
    r"(?:path\s*=\s*|normalised\s*=\s*)(/[^\s,]+)"
)

# HTTP status inside JSON error messages
STATUS_RE = re.compile(
    r'"statusCode"\s*:\s*(\d+)'
)

# Component
COMPONENT_RE = re.compile(
    r"\s(DEBUG|INFO|WARN|ERROR|TRACE)\s+([^\s]+)"
)


def classify_event(line):
    """
    Classify the log line into a coarse event type.
    """

    if "ApiNormalisedPath" in line:
        return "API_PATH"

    if "statusCode" in line:
        return "HTTP_STATUS"

    if "MapStore" in line:
        return "CACHE_EVENT"

    if "Exception" in line or "ERROR" in line:
        return "ERROR_EVENT"

    if "Validator" in line:
        return "VALIDATION"

    if "Handler" in line:
        return "HANDLER"

    return "OTHER"


def parse_line(line, service, test_type):

    timestamp_match = TIMESTAMP_RE.search(line)
    level_match = LEVEL_RE.search(line)
    path_match = PATH_RE.search(line)
    status_match = STATUS_RE.search(line)

    if not timestamp_match:
        return None

    timestamp = timestamp_match.group(1)

    level = (
        level_match.group(1)
        if level_match
        else None
    )

    component = (
        COMPONENT_RE.search(line).group(2)
        if COMPONENT_RE.search(line)
        else None
    )

    path = (
        path_match.group(1)
        if path_match
        else None
    )

    status = (
        int(status_match.group(1))
        if status_match
        else None
    )

    event_type = classify_event(line)

    return {
        "test_type": test_type,
        "service": service,
        "timestamp": timestamp,
        "level": level,
        "component": component,
        "event_type": event_type,
        "api_path": path,
        "status_code": status,
        "message": line.strip()
    }


rows = []

print("Processing:", RUN)

for test_dir in sorted(RUN.iterdir()):

    if not test_dir.is_dir():
        continue

    test_type = test_dir.name

    print("Test:", test_type)

    for log_file in sorted(test_dir.glob("*.log")):

        # Example:
        # light-oauth2-oauth2-client-1.log
        name = log_file.name

        match = re.search(
            r"oauth2-(client|code|key|refresh-token|service|token|user)-1\.log",
            name
        )

        if not match:
            continue

        service = match.group(1)

        print(
            f"  {service}: {log_file.name}"
        )

        with open(
            log_file,
            "r",
            encoding="utf-8",
            errors="ignore"
        ) as f:

            for line in f:

                row = parse_line(
                    line,
                    service,
                    test_type
                )

                if row:
                    rows.append(row)


# Write CSV
fieldnames = [
    "test_type",
    "service",
    "timestamp",
    "level",
    "component",
    "event_type",
    "api_path",
    "status_code",
    "message"
]

with open(
    OUTPUT,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(rows)


print()
print("=" * 60)
print("DONE")
print("=" * 60)
print("Rows:", len(rows))
print("Output:", OUTPUT)