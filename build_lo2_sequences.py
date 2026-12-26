import pandas as pd
import re
from pathlib import Path
from collections import defaultdict

INPUT_FILE = "lo2_api_events.csv"
OUTPUT_FILE = "lo2_sequences_L32.csv"

SEQ_LEN = 32
CHUNK_SIZE = 500_000

# ------------------------------------------------------------
# API path normalization
# ------------------------------------------------------------

UUID_PATTERN = re.compile(
    r"^[0-9a-fA-F]{8}-"
    r"[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{12}$"
)

HEX_ID_PATTERN = re.compile(r"^[0-9a-fA-F]{8,}$")


def normalize_path(path):
    if pd.isna(path):
        return "UNKNOWN"

    path = str(path)

    parts = path.split("/")

    normalized = []

    for part in parts:
        if not part:
            normalized.append(part)
            continue

        # Preserve deliberately meaningful special values
        if part.lower() in {
            "none",
            "aaaaaa",
            "not_a_client_id",
            "not_service_id",
        }:
            normalized.append(part)
            continue

        # UUID-like identifiers
        if UUID_PATTERN.match(part):
            normalized.append("{id}")
            continue

        # Hexadecimal IDs such as 78a0ee88
        if HEX_ID_PATTERN.match(part):
            normalized.append("{id}")
            continue

        normalized.append(part)

    return "/".join(normalized)


# ------------------------------------------------------------
# Output setup
# ------------------------------------------------------------

output_path = Path(OUTPUT_FILE)

if output_path.exists():
    output_path.unlink()

print("=" * 70)
print("LO2 SEQUENCE DATASET CONSTRUCTION")
print("=" * 70)
print(f"Input       : {INPUT_FILE}")
print(f"Output      : {OUTPUT_FILE}")
print(f"Sequence L  : {SEQ_LEN}")
print(f"Chunk size  : {CHUNK_SIZE}")
print()

# ------------------------------------------------------------
# We maintain a small buffer for each run/test/service group.
#
# Since the original dataset is already ordered chronologically
# within run + test_type + service, we can construct sequences
# without sorting the complete 42M-row dataset.
# ------------------------------------------------------------

buffers = defaultdict(list)

sequence_count = 0
normal_sequences = 0
anomaly_sequences = 0
rows_processed = 0
chunks = 0

first_write = True

output_columns = [
    "run_id",
    "test_type",
    "service",
    "label",
    "sequence_id",
    "endpoints",
]


def flush_sequence(run_id, test_type, service, label, events):
    global sequence_count
    global normal_sequences
    global anomaly_sequences
    global first_write

    if len(events) < SEQ_LEN:
        return

    rows = []

    # Non-overlapping windows
    usable = (len(events) // SEQ_LEN) * SEQ_LEN

    for start in range(0, usable, SEQ_LEN):
        window = events[start:start + SEQ_LEN]

        sequence_count += 1

        if label == 0:
            normal_sequences += 1
        else:
            anomaly_sequences += 1

        rows.append({
            "run_id": run_id,
            "test_type": test_type,
            "service": service,
            "label": label,
            "sequence_id": sequence_count,
            "endpoints": " || ".join(window),
        })

    if rows:
        out = pd.DataFrame(rows, columns=output_columns)

        out.to_csv(
            OUTPUT_FILE,
            mode="w" if first_write else "a",
            header=first_write,
            index=False,
        )

        first_write = False


# ------------------------------------------------------------
# Read master dataset in chunks
# ------------------------------------------------------------

usecols = [
    "run_id",
    "test_type",
    "service",
    "timestamp",
    "api_path",
    "label",
]

for chunk in pd.read_csv(
    INPUT_FILE,
    usecols=usecols,
    chunksize=CHUNK_SIZE,
):
    chunks += 1
    rows_processed += len(chunk)

    # Normalize API paths
    chunk["api_path"] = chunk["api_path"].map(normalize_path)

    # Process each group in the chunk
    for (run_id, test_type, service), group in chunk.groupby(
        ["run_id", "test_type", "service"],
        sort=False,
    ):
        # IMPORTANT:
        # label is constant for a test_type in this dataset.
        label = int(group["label"].iloc[0])

        key = (run_id, test_type, service)

        buffers[key].extend(group["api_path"].tolist())

        # We cannot flush immediately unless we know this group
        # has ended. Keep complete sequences in the buffer and
        # leave the remainder for the next chunk.
        complete_count = (len(buffers[key]) // SEQ_LEN) * SEQ_LEN

        if complete_count >= SEQ_LEN:
            complete_events = buffers[key][:complete_count]

            flush_sequence(
                run_id,
                test_type,
                service,
                label,
                complete_events,
            )

            # Keep only the remainder.
            buffers[key] = buffers[key][complete_count:]

    if chunks % 5 == 0:
        print(
            f"Processed approximately "
            f"{rows_processed:,} rows | "
            f"Sequences: {sequence_count:,}"
        )

# ------------------------------------------------------------
# Final report
# ------------------------------------------------------------

print()
print("=" * 70)
print("SEQUENCE DATASET COMPLETE")
print("=" * 70)

print(f"Rows processed       : {rows_processed:,}")
print(f"Sequences generated  : {sequence_count:,}")
print(f"Normal sequences     : {normal_sequences:,}")
print(f"Anomalous sequences  : {anomaly_sequences:,}")
print(f"Remaining buffers    : {len(buffers):,}")
print(f"Output file          : {OUTPUT_FILE}")

if sequence_count > 0:
    print()
    print("Sequence label distribution:")
    print(
        f"  Normal    : "
        f"{normal_sequences / sequence_count * 100:.2f}%"
    )
    print(
        f"  Anomalous : "
        f"{anomaly_sequences / sequence_count * 100:.2f}%"
    )