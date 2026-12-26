import re
from pathlib import Path
from collections import Counter

ROOT = Path(r"C:\Users\Student\Downloads\light-oauth2-logs\light-oauth2-logs")

# One run for initial testing
RUN = ROOT / "oauth2_logs_LO2_run_1738661358"

# Inspect these two tests
TESTS = [
    "correct",
    "access_token_missing_authorization_header_400"
]

# Patterns
timestamp_pattern = re.compile(r"^(\d{2}:\d{2}:\d{2}\.\d{3})")
path_pattern = re.compile(r"(?:path\s*=\s*|normalised\s*=\s*)(/[^\s,]+)")
status_pattern = re.compile(r'"statusCode":(\d+)')
method_pattern = re.compile(r"\b(GET|POST|PUT|DELETE|PATCH)\s+(/[^\s}]+)")


def parse_log(file_path):
    events = []

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            timestamp = timestamp_pattern.search(line)

            if not timestamp:
                continue

            path_match = path_pattern.search(line)
            status_match = status_pattern.search(line)
            method_match = method_pattern.search(line)

            events.append({
                "timestamp": timestamp.group(1),
                "path": path_match.group(1) if path_match else None,
                "status": int(status_match.group(1)) if status_match else None,
                "method": method_match.group(1) if method_match else None,
                "raw": line.strip()
            })

    return events


for test in TESTS:
    test_dir = RUN / test

    print("\n" + "=" * 70)
    print("TEST:", test)
    print("=" * 70)

    all_events = []

    for log_file in test_dir.glob("*.log"):
        events = parse_log(log_file)

        print(f"\n{log_file.name}")
        print("Events:", len(events))

        paths = Counter(
            event["path"]
            for event in events
            if event["path"] is not None
        )

        statuses = Counter(
            event["status"]
            for event in events
            if event["status"] is not None
        )

        print("Top API paths:")
        for path, count in paths.most_common(10):
            print(" ", count, path)

        print("Status codes:")
        print(dict(statuses))

        all_events.extend(events)

    print("\nTOTAL EVENTS:", len(all_events))