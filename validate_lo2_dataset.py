import pandas as pd
from collections import Counter

FILE = "lo2_api_events.csv"

total = 0
labels = Counter()
services = Counter()
runs = set()
tests = set()

print("=" * 70)
print("LO2 DATASET VALIDATION")
print("=" * 70)

for i, chunk in enumerate(pd.read_csv(FILE, chunksize=500_000), 1):
    total += len(chunk)

    labels.update(chunk["label"].dropna())
    services.update(chunk["service"].dropna())

    runs.update(chunk["run_id"].dropna().unique())
    tests.update(chunk["test_type"].dropna().unique())

    if i % 10 == 0:
        print(f"Processed {total:,} rows...")

print("\n" + "=" * 70)
print("RESULT")
print("=" * 70)

print(f"Total rows       : {total:,}")

print("\nLabels:")
for k, v in sorted(labels.items()):
    print(f"  {k}: {v:,}")

print("\nServices:")
for k, v in services.items():
    print(f"  {k}: {v:,}")

print(f"\nUnique runs      : {len(runs)}")
print(f"Unique test types: {len(tests)}")