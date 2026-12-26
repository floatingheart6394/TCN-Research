import pandas as pd
from collections import Counter

FILE = "lo2_api_events.csv"

run_counts = Counter()
run_normal = Counter()
run_anomaly = Counter()

run_tests = {}
run_services = {}

test_counts = Counter()
service_counts = Counter()

combo_counts = Counter()

print("=" * 70)
print("LO2 DATASET DISTRIBUTION ANALYSIS")
print("=" * 70)

for i, chunk in enumerate(pd.read_csv(FILE, chunksize=500_000), 1):

    # Overall counts
    test_counts.update(chunk["test_type"])
    service_counts.update(chunk["service"])

    # Per-run counts
    for run_id, group in chunk.groupby("run_id"):
        run_counts[run_id] += len(group)

        normal = (group["label"] == 0).sum()
        anomaly = (group["label"] == 1).sum()

        run_normal[run_id] += normal
        run_anomaly[run_id] += anomaly

        if run_id not in run_tests:
            run_tests[run_id] = set()

        if run_id not in run_services:
            run_services[run_id] = set()

        run_tests[run_id].update(group["test_type"].unique())
        run_services[run_id].update(group["service"].unique())

    # Test type + service combinations
    combo = chunk.groupby(["test_type", "service"]).size()

    for (test_type, service), count in combo.items():
        combo_counts[(test_type, service)] += count

    if i % 10 == 0:
        print(f"Processed {i * 500_000:,} rows approximately...")


print("\n" + "=" * 70)
print("1. RUN DISTRIBUTION")
print("=" * 70)

run_df = pd.DataFrame([
    {
        "run_id": run,
        "total": run_counts[run],
        "normal": run_normal[run],
        "anomaly": run_anomaly[run],
        "test_types": len(run_tests[run]),
        "services": len(run_services[run])
    }
    for run in run_counts
])

print("\nRows per run:")
print(run_df["total"].describe())

print("\nNormal events per run:")
print(run_df["normal"].describe())

print("\nAnomalous events per run:")
print(run_df["anomaly"].describe())

print("\nTest types per run:")
print(run_df["test_types"].value_counts().sort_index())

print("\nServices per run:")
print(run_df["services"].value_counts().sort_index())


print("\n" + "=" * 70)
print("2. TEST TYPE DISTRIBUTION")
print("=" * 70)

test_df = pd.DataFrame(
    test_counts.items(),
    columns=["test_type", "events"]
).sort_values("events")

print(test_df.to_string(index=False))


print("\n" + "=" * 70)
print("3. SERVICE DISTRIBUTION")
print("=" * 70)

service_df = pd.DataFrame(
    service_counts.items(),
    columns=["service", "events"]
).sort_values("events", ascending=False)

print(service_df.to_string(index=False))


print("\n" + "=" * 70)
print("4. TEST TYPE × SERVICE")
print("=" * 70)

print(f"Total combinations: {len(combo_counts)}")

expected = 54 * 6
print(f"Expected combinations: {expected}")

missing = []

for test_type in test_counts:
    for service in service_counts:
        if (test_type, service) not in combo_counts:
            missing.append((test_type, service))

print(f"Missing combinations: {len(missing)}")

if missing:
    print("\nMissing:")
    for x in missing:
        print(x)


print("\n" + "=" * 70)
print("5. RUN CONSISTENCY")
print("=" * 70)

bad_tests = run_df[run_df["test_types"] != 54]
bad_services = run_df[run_df["services"] != 6]

print(f"Runs with != 54 test types : {len(bad_tests)}")
print(f"Runs with != 6 services    : {len(bad_services)}")

if len(bad_tests):
    print("\nProblematic test-type runs:")
    print(bad_tests.to_string(index=False))

if len(bad_services):
    print("\nProblematic service runs:")
    print(bad_services.to_string(index=False))


print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)