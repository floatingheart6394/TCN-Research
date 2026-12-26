import os
import re

ROOT = r"D:\Reshma\light-oauth2-logs\light-oauth2-logs"

print("=" * 80)
print("LO2 RAW LOG INSPECTOR")
print("=" * 80)

# ============================================================
# 1. RUN DIRECTORIES
# ============================================================

run_dirs = sorted([
    os.path.join(ROOT, x)
    for x in os.listdir(ROOT)
    if x.startswith("oauth2_logs_LO2_run_")
    and os.path.isdir(os.path.join(ROOT, x))
])

print("\nNumber of run directories:", len(run_dirs))

for d in run_dirs[:10]:
    print(" ", os.path.basename(d))

# ============================================================
# 2. FILE INVENTORY
# ============================================================

print("\n" + "=" * 80)
print("SAMPLE FILE INVENTORY")
print("=" * 80)

files = []

for run_dir in run_dirs[:10]:
    for root, dirs, filenames in os.walk(run_dir):
        for filename in filenames:
            path = os.path.join(root, filename)

            try:
                size = os.path.getsize(path)
            except OSError:
                continue

            files.append((path, size))

files.sort(key=lambda x: x[0])

for path, size in files[:50]:
    print(f"{size:12,} bytes  {path}")

# ============================================================
# 3. FIND SMALL / MEDIUM TEXT-LIKE FILES
# ============================================================

print("\n" + "=" * 80)
print("TEXT-LIKE FILE SAMPLES")
print("=" * 80)

text_candidates = []

for path, size in files:

    if size == 0:
        continue

    # Avoid huge files for this first inspection
    if size > 50 * 1024 * 1024:
        continue

    try:
        with open(
            path,
            "rb"
        ) as f:
            data = f.read(32768)

        # Basic text detection
        decoded = data.decode(
            "utf-8",
            errors="ignore"
        )

        if len(decoded.strip()) > 20:
            text_candidates.append(
                (path, size, decoded)
            )

    except Exception:
        pass

for i, (path, size, text) in enumerate(
    text_candidates[:20]
):

    print("\n" + "-" * 80)
    print(f"FILE {i + 1}")
    print("Path :", path)
    print("Size :", size)

    print("\nFIRST 40 LINES:")

    lines = text.splitlines()

    for line in lines[:40]:
        print(line[:500])

# ============================================================
# 4. SEARCH FOR REQUEST / RESPONSE INFORMATION
# ============================================================

print("\n" + "=" * 80)
print("REQUEST / RESPONSE SIGNAL SEARCH")
print("=" * 80)

patterns = {
    "HTTP methods": r"\b(GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\b",
    "HTTP status": r"\b([1-5][0-9]{2})\b",
    "request": r"\b(request|req)\b",
    "response": r"\b(response|resp)\b",
    "exception": r"\b(exception|traceback|stacktrace)\b",
    "error": r"\b(error|ERROR)\b",
    "warning": r"\b(warn|warning|WARN|WARNING)\b",
    "authorization": r"\b(authorization|authorize|bearer)\b",
    "client": r"\bclient\b",
    "token": r"\btoken\b",
    "user": r"\buser\b",
    "service": r"\bservice\b",
}

pattern_counts = {
    key: 0
    for key in patterns
}

for path, size, text in text_candidates:

    for name, pattern in patterns.items():

        matches = re.findall(
            pattern,
            text,
            flags=re.IGNORECASE
        )

        pattern_counts[name] += len(matches)

for name, count in pattern_counts.items():
    print(f"{name:25s}: {count}")

# ============================================================
# 5. SHOW INTERESTING LINES
# ============================================================

print("\n" + "=" * 80)
print("INTERESTING LOG LINES")
print("=" * 80)

interesting = re.compile(
    r"(GET|POST|PUT|DELETE|PATCH|HTTP/|"
    r"status|response|request|exception|"
    r"ERROR|WARN|authorization)",
    re.IGNORECASE
)

shown = 0

for path, size, text in text_candidates:

    for line in text.splitlines():

        if interesting.search(line):

            print("\nFILE:", path)
            print(line[:1000])

            shown += 1

            if shown >= 50:
                break

    if shown >= 50:
        break

print("\n" + "=" * 80)
print("INSPECTION COMPLETE")
print("=" * 80)