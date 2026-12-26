from pathlib import Path
import re
import csv

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(".")

OUTPUT_FILE = "lo2_api_events.csv"

EXCLUDED_RUNS = {
    "oauth2_logs_LO2_run_1739430001",
    "oauth2_logs_LO2_run_1739710801",
    "oauth2_logs_LO2_run_1740056401",
}

SERVICES = [
    "client",
    "code",
    "refresh-token",
    "service",
    "token",
    "user",
]

# ============================================================
# REGEX
# ============================================================

TIMESTAMP_RE = re.compile(
    r"^(\d{2}:\d{2}:\d{2}\.\d{3})"
)

PATH_RE = re.compile(
    r"(?:path\s*=\s*|normalised\s*=\s*)(/\S+)"
)

STATUS_RE = re.compile(
    r'"statusCode"\s*:\s*(\d{3})'
)


# ============================================================
# HELPERS
# ============================================================

def extract_timestamp(line):
    match = TIMESTAMP_RE.search(line)
    return match.group(1) if match else None


def extract_api_path(line):
    if "ApiNormalisedPath" not in line:
        return None

    match = PATH_RE.search(line)

    if not match:
        return None

    return match.group(1).rstrip(",.;")


def extract_status_code(line):
    match = STATUS_RE.search(line)
    return int(match.group(1)) if match else None


def normalize_api_path(path):

    if path is None:
        return None

    # UUID-like IDs
    path = re.sub(
        r"/[0-9a-fA-F]{8}-[0-9a-fA-F-]{27,}",
        "/{id}",
        path
    )

    # Short hexadecimal IDs
    path = re.sub(
        r"/[0-9a-fA-F]{8}(?=/|$)",
        "/{id}",
        path
    )

    return path


# ============================================================
# FIND RUNS
# ============================================================

runs = sorted(
    p for p in ROOT.glob("oauth2_logs_LO2_run_*")
    if p.is_dir()
)

complete_runs = []

for run_dir in runs:

    if run_dir.name in EXCLUDED_RUNS:
        continue

    test_dirs = [
        p for p in run_dir.iterdir()
        if p.is_dir()
    ]

    if len(test_dirs) != 54:
        print(
            f"Skipping incomplete run: "
            f"{run_dir.name} ({len(test_dirs)} directories)"
        )
        continue

    complete_runs.append(run_dir)


print("=" * 70)
print("LO2 API DATASET CONSTRUCTION")
print("=" * 70)

print(f"Total run directories found : {len(runs)}")
print(f"Complete runs selected       : {len(complete_runs)}")
print(f"Excluded runs                : {len(runs) - len(complete_runs)}")
print()


# ============================================================
# OUTPUT CSV
# ============================================================

columns = [
    "run_id",
    "test_type",
    "service",
    "timestamp",
    "api_path",
    "normalized_api_path",
    "status_code",
    "label",
]

# Start a fresh file.
with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as output:

    writer = csv.writer(output)

    writer.writerow(columns)

    total_events = 0

    # ========================================================
    # PROCESS ONE RUN AT A TIME
    # ========================================================

    for run_index, run_dir in enumerate(
        complete_runs,
        start=1
    ):

        run_events = 0

        print(
            f"[{run_index:3d}/{len(complete_runs)}] "
            f"Processing {run_dir.name}"
        )

        for test_dir in sorted(
            p for p in run_dir.iterdir()
            if p.is_dir()
        ):

            test_type = test_dir.name

            label = (
                0 if test_type == "correct"
                else 1
            )

            for service in SERVICES:

                log_file = (
                    test_dir /
                    f"light-oauth2-oauth2-{service}-1.log"
                )

                if not log_file.exists():
                    continue

                with log_file.open(
                    "r",
                    encoding="utf-8",
                    errors="replace"
                ) as f:

                    for line in f:

                        api_path = extract_api_path(line)

                        if api_path is None:
                            continue

                        timestamp = extract_timestamp(line)

                        if timestamp is None:
                            continue

                        status_code = extract_status_code(line)

                        writer.writerow([
                            run_dir.name,
                            test_type,
                            service,
                            timestamp,
                            api_path,
                            normalize_api_path(api_path),
                            status_code,
                            label,
                        ])

                        run_events += 1
                        total_events += 1

        print(
            f"       API events written: {run_events:,}"
        )

        # Force Python to flush the file periodically.
        output.flush()


# ============================================================
# FINISHED
# ============================================================

print()
print("=" * 70)
print("DATASET CREATED SUCCESSFULLY")
print("=" * 70)

print(f"Output file : {OUTPUT_FILE}")
print(f"Total API events written : {total_events:,}")
print()
print("No large in-memory DataFrame was used.")