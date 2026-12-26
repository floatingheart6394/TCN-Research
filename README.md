# Light-OAuth2 Research: Anomaly Detection and TCN/LSTM Benchmarking

This repository contains the code, experimental protocols, datasets metadata, model checkpoints, and forensic audit reports for an empirical **research project** on microservice log anomaly detection using the **LightOAuth2Logs (LO2v2)** benchmark.

Specifically, the primary study investigates the **computational efficiency comparison of Temporal Convolutional Networks (TCN) and 2-Layer LSTM models** for sequence-based anomaly detection under matched parameter budgets and a locked, run-level cross-validation protocol. Alongside the core deep learning study, the repository preserves earlier exploratory baselines, leakage audits, feature engineering diagnostics, and statistical verification scripts.

### Repository Scope Within the Broader Research

In the broader study comparing a Causal TCN against a 2-layer LSTM, two independent benchmarks are described:

- **AnoMod — Initial Benchmark:** Referenced in the existing research report ([`data/results/lightoauth2logs/task1_lo2_dataset_leakage_audit.md`](data/results/lightoauth2logs/task1_lo2_dataset_leakage_audit.md)), which describes AnoMod as a microservice telemetry benchmark involving multi-metric telemetry and performance counters used as the initial benchmark in the broader study. Its raw dataset, code, checkpoints, and benchmark results are **not** included in this repository, and their location is currently unconfirmed here; AnoMod results are not independently verifiable from this repository.
- **LightOAuth2Logs (LO2v2) — Subsequent Independent Benchmark:** Uses discrete API and structural log sequences from an OAuth2 microservice system and is the focus of this repository. All code, experimental protocols, leakage audits, compact Parquet datasets, trained checkpoints, and benchmark reports included here belong exclusively to **LO2v2**, not to AnoMod.

---

## Table of Contents

- [Research Objectives](#research-objectives)
- [Methodology & Experimental Design](#methodology--experimental-design)
- [Summary of Recorded Benchmark Findings](#summary-of-recorded-benchmark-findings)
- [Dataset Description](#dataset-description)
  - [Broader Research Context: AnoMod and LightOAuth2Logs](#broader-research-context-anomod-and-lightoauth2logs)
- [Research Workflow & Architecture](#research-workflow--architecture)
- [Repository Structure](#repository-structure)
- [Technologies & Dependencies](#technologies--dependencies)
- [Prerequisites (Java, Hadoop & Python)](#prerequisites-java-hadoop--python)
- [Locked Benchmark Environment Gate](#locked-benchmark-environment-gate)
- [Environment Setup & Installation](#environment-setup--installation)
- [Dataset Setup (For Teammates)](#dataset-setup-for-teammates)
- [Executing the Main Scripts](#executing-the-main-scripts)
- [Expected Outputs](#expected-outputs)
- [Known Portability Notes](#known-portability-notes)
- [Team Collaboration & Git Workflow](#team-collaboration--git-workflow)

---

## Research Objectives

1. **Controlled Architecture Benchmarking:** Measure and compare training efficiency (epoch wall-clock time, total fit time, time-to-best-checkpoint) and inference efficiency (latency and throughput at batch sizes 1, 16, and 64) between a **Causal TCN** and a parameter-matched **2-Layer LSTM** on CPU-only hardware.
2. **Leakage-Resistant Evaluation Design:** Enforce strict `run_id`-level independence across cross-validation folds and sequence boundaries (non-overlapping stride-32 windows reset per run/test/service) to avoid temporal and run-level data leakage.
3. **Feature & Signal Diagnostics:** Audit raw and derived log features using Apache Spark, Random Forests, and ablation experiments to identify redundant features, constant columns, and class-imbalance effects.
4. **Reproducible Statistical Auditing:** Verify recorded measurements, checkpoint parameter counts, confusion matrices, and exploratory hypothesis tests (paired *t*-tests and Wilcoxon signed-rank tests) via independent forensic audit scripts.

---

## Methodology & Experimental Design

The locked benchmark protocol (`data/results/lightoauth2logs/task2_lo2_benchmark_protocol.json`, version `2.0-amended-locked`) defines the following experimental controls:

- **Unit of Independence:** `run_id` (0 run overlap across folds and locked test partition).
- **Split Artifact (`lo2_cv_split/`):** 112 complete runs partitioned into:
  - **90 development runs** across **5 cross-validation folds** (72 training runs / 18 validation runs per fold).
  - **22 locked evaluation runs** (**252,136 sequences**: 4,720 normal, 247,416 anomalous; **98.13%** anomaly prevalence), evaluated once per fold without being used for model selection, early stopping, or threshold tuning.
- **Feature Representation (Option B — Pruned Operational Features):** The stored Parquet dataset `lo2_tcn_structured/` has shape `[32, 9]`. At runtime, `run_task3_lo2_benchmark.py` (lines 395–397) reshapes the flat Parquet array to `(1,289,180, 32, 9)` and slices columns `[0, 1, 2, 5, 6, 7, 8]` as `float32` to produce the locked `[32, 7]` benchmark tensor:

  | Source Index (`lo2_tcn_structured`) | Feature Name | Option B Index | Status |
  | :---: | :--- | :---: | :--- |
  | `0` | `api_id` | `0` | Kept (`categorical_mapped`, 0–22) |
  | `1` | `service_id` | `1` | Kept (`categorical_mapped`, 0–5) |
  | `2` | `path_depth` | `2` | Kept (`integer_count`, 2–3) |
  | `3` | `component_count` | — | **Excluded** (duplicate of `path_depth`) |
  | `4` | `has_uuid` | — | **Excluded** (constant `0.0` everywhere) |
  | `5` | `has_none` | `3` | Kept (`binary_indicator`, 0–1) |
  | `6` | `has_invalid_client_id` | `4` | Kept (`binary_indicator`, 0–1) |
  | `7` | `has_invalid_service_id` | `5` | Kept (`binary_indicator`, 0–1) |
  | `8` | `has_AAAAAA` | `6` | Kept (`binary_indicator`, 0–1) |
- **Parameter Parity:**
  - **Causal TCN:** **141,373** parameters
  - **2-Layer LSTM:** **141,348** parameters
  - **Difference:** 25 parameters (**0.0177%**, within the pre-registered `< 0.5%` tolerance)
- **Execution Controls:** Fixed random seed (`42`), CPU-only TensorFlow `2.20.0` / Keras `3.10.0` / NumPy `2.0.2` on Python `3.9.x`, oneDNN enabled, `intra_op_threads = 16`, `inter_op_threads = 2`.

### Technical Components
- **Distributed Processing:** Apache Spark (`PySpark`) handles ingestion, sequence construction, and run-level splitting over 41M+ raw API events.
- **Columnar Storage:** Snappy-compressed Apache Parquet with `PyArrow` for streaming reads during model training and benchmarking.
- **Classical ML Diagnostics:** `scikit-learn` (Random Forests, pipelines, evaluation metrics) for baseline experiments and feature-leakage diagnostics.
- **Deep Learning:** `TensorFlow` and `Keras 3` for Causal TCN and 2-Layer LSTM training, inference benchmarking, and `.keras` checkpoint serialization.
- **Statistical Auditing:** `SciPy` (`ttest_rel`, Wilcoxon signed-rank tests) and `NumPy` for post-hoc verification in `scratch/`.
- **Legacy Baseline:** `LogLead` and `Polars` (`analysis.py`) for exploratory parsing and shallow anomaly detection.

---

## Summary of Recorded Benchmark Findings

All numbers below come directly from the verified audit report [`data/results/lightoauth2logs/task3a_benchmark_audit.md`](data/results/lightoauth2logs/task3a_benchmark_audit.md) (5 paired folds, *N* = 5):

- **Training Efficiency:**
  - Mean epoch wall time (incl. validation): **20.99 s** (TCN, *s* = 1.79 s) vs. **27.68 s** (LSTM, *s* = 1.26 s) — **24.18% faster per epoch** (ratio `0.758`; paired *t*(4) = −6.19, *p* = 0.0035).
  - Total fit wall-clock time: **162.70 s** (TCN) vs. **165.58 s** (LSTM) — **not statistically distinguishable** (*p* = 0.962) due to fold-to-fold early-stopping variance.
  - Time to best checkpoint: **114.47 s** (TCN) vs. **84.36 s** (LSTM) — **not statistically distinguishable** (*p* = 0.657).
- **Inference Efficiency (Mean Batch Latency):**
  - `B = 1`: **0.842 ms** (TCN) vs. **1.155 ms** (LSTM) — 27.1% lower (*p* = 0.00027).
  - `B = 16`: **2.217 ms** (TCN) vs. **3.175 ms** (LSTM) — 30.2% lower (*p* = 0.000012).
  - `B = 64`: **4.659 ms** (TCN) vs. **7.695 ms** (LSTM) — 39.5% lower (*p* = 0.00143).
- **Detection Performance Caveat (Important Limitation):**
  - This study does **not** claim strong anomaly-detection accuracy on the current feature representation. As explicitly noted in `task3a_benchmark_audit.md`, the high PR-AUC on the locked partition reflects the **98.13% anomaly prevalence** rather than strong fault discrimination. Earlier sanity checks (e.g., `lo2_structured_tcn_v2_fold1_results.json`, ROC-AUC ≈ `0.509`, balanced accuracy = `0.50`) also showed limited separability under the evaluated structured features.

---

## Dataset Description

The raw dataset consists of **115 execution runs** (`oauth2_logs_LO2_run_*`) from the **LO2v2** (Light-OAuth2) microservice system, totaling **~15.23 GB**. Each run contains subdirectories for `correct` (normal) execution and 53 injected error types across 7 microservice logs:

- `client.log`, `code.log`, `key.log`, `refresh-token.log`, `service.log`, `token.log`, `user.log`

Derived datasets produced during the research workflow include:
- **`lo2_api_events.csv`** (~4.86 GB): Extracted flat API event log (excluded from Git).
- **`lo2_sequences_L32_spark/`** (~13.8 MB, Parquet): 1,289,180 non-overlapping 32-event sequences (22,356 normal / 1,266,824 anomalous; run/test/service boundaries strictly preserved).
- **`lo2_tcn_structured/`** (~43.7 MB, Parquet): Structured 32 × 9 feature tensors per sequence (`api_id`, `service_id`, `path_depth`, `component_count`, `has_uuid`, `has_none`, `has_invalid_client_id`, `has_invalid_service_id`, `has_AAAAAA`). Sliced in memory to **32 × 7** (Option B: indices `[0, 1, 2, 5, 6, 7, 8]`) by `run_task3_lo2_benchmark.py`.
- **`lo2_cv_split/`** (< 10 KB, Parquet): Run-level 5-fold cross-validation split (90 development runs across 5 folds + 22 locked evaluation runs; 0 run overlap).

### Broader Research Context: AnoMod and LightOAuth2Logs

The existing research report ([`data/results/lightoauth2logs/task1_lo2_dataset_leakage_audit.md`](data/results/lightoauth2logs/task1_lo2_dataset_leakage_audit.md), Section 13) compares **AnoMod** and **LightOAuth2Logs (LO2v2)** to assess whether LO2v2 can serve as an independent second workload for evaluating the computational-efficiency hypothesis under a different system architecture and feature representation:

| Dimension | AnoMod | LightOAuth2Logs (LO2v2) |
| :--- | :--- | :--- |
| **Benchmark Role** | Initial benchmark (as described in the Task 1 audit report) | Subsequent independent benchmark |
| **Data Modality** | Continuous multi-metric telemetry / performance counters | Discrete API paths and structural log features |
| **Sequence Length** | Fixed window (approx. `L ~ 32`, as described in the report) | Fixed window (`L = 32`) |
| **Class Distribution** | Conventional (normal majority; anomalies rare, ~1–10%) | Inverted — full dataset: 1.73% normal / 98.27% anomalous; locked evaluation partition: 98.13% anomalous |
| **Repository Availability** | Outside this repository (location unconfirmed; not verified here) | Included in this repository (code, protocols, audits, checkpoints, compact Parquet datasets) |

All benchmark metrics, statistical tests, and checkpoints reported in this repository apply solely to **LO2v2**.

---

## Research Workflow & Architecture

```text
Raw LO2v2 Logs (115 runs, ~15.2 GB)
    │
    ▼  extract_lo2_rich_events.py / build_lo2_api_dataset.py (stdlib)
lo2_api_events.csv (~4.86 GB)
    │
    ▼  spark_build_lo2_sequences.py (PySpark distributed processing)
lo2_sequences_L32_spark/ (Parquet, 13.8 MB)
    │
    ├──► create_lo2_cv_split.py (PySpark)       ──► lo2_cv_split/ (Parquet, <10 KB)
    ├──► build_lo2_tcn_structured.py (PySpark)  ──► lo2_tcn_structured/ (Parquet, 43.7 MB)
    ├──► spark_analyze_lo2*.py (PySpark)        ──► Distribution & feature audits
    ├──► rf_lo2_*.py / diagnose_lo2_features.py ──► Classical ML & leakage diagnostics
    │
    ▼  run_task3_lo2_benchmark.py / train_lo2_*.py (TensorFlow + Keras 3 + PyArrow)
data/results/lightoauth2logs/
    ├── checkpoints/ (tcn_fold_1..5.keras, lstm_fold_1..5.keras)
    └── task1..task3* JSON/MD/CSV audit & benchmark reports
    │
    ▼  scratch/build_task3a_audit.py / scratch/forensic_audit*.py (SciPy)
Verified statistical audit & prevalence reconciliation reports
```

---

## Repository Structure

| Path | Tracked in Git? | Description |
| :--- | :---: | :--- |
| `*.py` (46 scripts) | Yes | Pipeline, diagnostics, TCN/LSTM training, benchmark, and audit scripts |
| `requirements.txt` | Yes | Project dependencies with Python version notes |
| `DEPENDENCY_ANALYSIS.md` | Yes | Full AST-based dependency audit & Python 3.13 compatibility report |
| `data/results/lightoauth2logs/` | Yes | Task 1–3 audit reports (`.json`, `.md`, `.csv`) and 10 `.keras` checkpoints (~17.6 MB) |
| `lo2_cv_split/` | Yes | 5-fold run-level cross-validation split Parquet (< 10 KB) |
| `lo2_sequences_L32_spark/` | Yes (or LFS) | Spark-generated 32-event sequence Parquet dataset (13.8 MB) |
| `lo2_tcn_structured/` | Yes (or LFS) | Structured 32 × 9 sequence tensor Parquet dataset (43.7 MB) |
| `prerun results/` | Yes | Parser script and pre-computed LogLead Stage 2 CSVs |
| `scratch/` | Yes | Forensic audit and metric reconciliation scripts |
| `oauth2_logs_LO2_run_*/` | **No** (`.gitignore`) | 115 raw LO2v2 log directories (~15.23 GB) |
| `lo2_*.csv` (>100 MB) | **No** (`.gitignore`) | 11 large generated CSV files (~11.35 GB total) |
| `lo2_causal_sequences_overlap.npz` | **No** (`.gitignore`) | Overlapping sequence archive (49.74 MiB / 52.16 MB) |
| `.venv/`, `.venv311/` | **No** (`.gitignore`) | Local Python virtual environments |
| `hs_err_pid*.log`, `*.crc` | **No** (`.gitignore`) | JVM crash dumps and Hadoop checksum files |

---

## Technologies & Dependencies

See [DEPENDENCY_ANALYSIS.md](DEPENDENCY_ANALYSIS.md) for the full package-to-script matrix.

- **Distributed Processing & Storage:** `pyspark>=3.5.0,<3.6.0`, `pyarrow>=14.0.0`
- **Core Data & Machine Learning:** `numpy==2.0.2`, `pandas>=2.0.0,<3.0.0`, `scikit-learn>=1.3.0,<1.7.0`
- **Deep Learning (TCN / LSTM):** `tensorflow==2.20.0`, `keras==3.10.0`, `psutil>=5.9.0`
- **Statistical Auditing:** `scipy>=1.11.0`
- **Legacy Baseline (Optional):** `polars>=0.20.0`, `loglead>=0.3.0`

---

## Prerequisites (Java, Hadoop & Python)

### 1. Python Version
- **Recommended for development (Full Pipeline):** **Python 3.11.x**
  Supports binary wheels for PySpark 3.5, TensorFlow 2.20, Keras 3.10, NumPy 2.0.2, PyArrow, Scikit-Learn, SciPy, and LogLead.
- **Required for exact locked benchmark (`run_task3_lo2_benchmark.py`):** **Python 3.9.10**
  `verify_environment_gate()` asserts Python 3.9.x, TensorFlow 2.20.0, Keras 3.10.0, and NumPy 2.0.2 at runtime.
- **Python 3.13 Note:** `tensorflow==2.20.0`, `pyspark 3.5.x`, and `numpy==2.0.2` do **not** support Python 3.13 on Windows. Only the lightweight tabular/RF diagnostic subset can run on 3.13.

### 2. Java (Required for PySpark)
Install **Java 17** and ensure `JAVA_HOME` is set and `%JAVA_HOME%\bin` is in `PATH`:
- The project's recorded Spark JVM log (`hs_err_pid18064.log`) shows **Java SE Runtime Environment `17.0.12+8` (Java HotSpot 64-Bit Server VM `17.0.12+8-LTS-286`, Windows amd64)**; Java 8/11 were not verified in the repository artifacts.
```powershell
java -version
```

### 3. Windows Hadoop Binaries (Required for PySpark on Windows)
Spark scripts in this project expect `winutils.exe` and `hadoop.dll` at `C:\hadoop\bin` and configure:
```python
os.environ["HADOOP_HOME"] = r"C:\hadoop"
```
Ensure `C:\hadoop\bin` contains the matching Hadoop binaries before running Spark jobs.

---

## Locked Benchmark Environment Gate

In addition to the software versions above (Python `3.9.x`, TensorFlow `2.20.0`, Keras `3.10.0`, NumPy `2.0.2`), [`run_task3_lo2_benchmark.py`](run_task3_lo2_benchmark.py) enforces strict hardware and runtime assertions inside `verify_environment_gate()`:

- **Operating System:** Windows
- **Physical CPU Cores:** 16
- **Logical Processors:** 24
- **System RAM:** At least 14.0 GB
- **GPUs:** 0 GPUs detected (CPU-only execution)
- **TensorFlow oneDNN:** Enabled (`TF_ENABLE_ONEDNN_OPTS=1`)

Before running the locked benchmark in PowerShell, set the oneDNN environment variable explicitly:

```powershell
$env:TF_ENABLE_ONEDNN_OPTS = "1"
python run_task3_lo2_benchmark.py
```

A machine with different hardware, OS, GPU availability, or software specifications will fail the environment gate with a `RuntimeError` unless the gate in `run_task3_lo2_benchmark.py` is deliberately modified. The environment gate is part of the locked benchmark protocol and should not be bypassed when reporting official benchmark results.

---

## Environment Setup & Installation

### PowerShell (Windows — Recommended Python 3.11)

```powershell
# 1. Clone the repository
git clone <YOUR_GITHUB_REPO_URL>
cd light-oauth2-logs

# 2. Create a Python 3.11 virtual environment
py -3.11 -m venv .venv311

# 3. Activate the environment
.\.venv311\Scripts\Activate.ps1

# 4. Upgrade pip and packaging tools
python -m pip install --upgrade pip setuptools wheel

# 5. Install dependencies
pip install -r requirements.txt
```

### Locked Benchmark Reproduction (Python 3.9)

```powershell
py -3.9 -m venv .venv39
.\.venv39\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## Dataset Setup (For Teammates)

Large datasets are intentionally excluded from GitHub because they exceed GitHub's 100 MB per-file limit and are distributed separately.

- **Shared Archive Location:** `[SHARED DATASET ARCHIVE URL TO BE ADDED]`
- **Integrity Verification:** A **SHA-256 checksum manifest** should accompany the shared archive so teammates can verify each downloaded file before running workflows.

| External Artifact | Approximate Size | Expected Location in Repo | Required For |
| :--- | ---: | :--- | :--- |
| `oauth2_logs_LO2_run_*` (115 raw log folders) | ~15.23 GB | Repository root (`light-oauth2-logs/oauth2_logs_LO2_run_*/`) | Rebuilding flat events from raw logs (`extract_lo2_rich_events.py`, `build_lo2_api_dataset.py`, `analysis.py`) |
| `lo2_api_events.csv` | ~4.86 GB | Repository root (`light-oauth2-logs/lo2_api_events.csv`) | Re-running `spark_build_lo2_sequences.py`, `spark_analyze_lo2.py`, `build_lo2_sequences.py`, `analyze_lo2_distribution.py` |
| Large intermediate CSVs (`lo2_rich_causal.csv`, `lo2_temporal_interactions.csv`, `lo2_causal_interactions.csv`, `lo2_causal_final.csv`, `lo2_sequences_L32.csv`, `lo2_rich_events_sample.csv`, `lo2_interactions_sample.csv`, `lo2_structured_sample.csv`, `lo2_rf_temporal_predictions.csv`, `lo2_rf_causal_predictions.csv`) | ~6.49 GB combined | Repository root (`light-oauth2-logs/`) | Their respective secondary causal, interaction, sampling, and Random Forest diagnostic scripts only |
| `lo2_causal_sequences_overlap.npz` | 49.74 MiB | Repository root (`light-oauth2-logs/lo2_causal_sequences_overlap.npz`) | Overlapping causal sequence experiment (`train_lo2_overlapping_causal_tcn.py`) |

If `lo2_sequences_L32_spark/`, `lo2_tcn_structured/`, and `lo2_cv_split/` are already tracked in Git (or Git LFS), teammates can run feature diagnostics, model training, and benchmarking directly without downloading the external raw logs or large intermediate CSVs.

---

## Executing the Main Scripts

Always run scripts with the virtual environment activated from the project root:

```powershell
# 1. Build Spark 32-event sequence Parquet dataset (requires lo2_api_events.csv)
python spark_build_lo2_sequences.py

# 2. Run Spark dataset / feature analysis
python spark_analyze_lo2.py
python spark_analyze_lo2_features.py

# 3. Create 5-fold run-level CV split and structured 32x9 tensors
python create_lo2_cv_split.py
python build_lo2_tcn_structured.py

# 4. Train TCN / diagnostic models
python train_lo2_structured_tcn_v2.py
python diagnose_lo2_features.py

# 5. Run the locked TCN vs. LSTM benchmark (requires Python 3.9 & exact hardware gate)
$env:TF_ENABLE_ONEDNN_OPTS = "1"
python run_task3_lo2_benchmark.py

# 6. Run forensic statistical audit on benchmark results
python scratch\build_task3a_audit.py

# 7. Optional legacy LogLead baseline
python analysis.py
```

---

## Expected Outputs

- **Spark sequence dataset:** `lo2_sequences_L32_spark/` (Snappy Parquet, ~13.8 MB)
- **Structured tensors:** `lo2_tcn_structured/` (Snappy Parquet, ~43.7 MB)
- **CV split artifact:** `lo2_cv_split/` (Snappy Parquet, < 10 KB)
- **Model checkpoints:** `data/results/lightoauth2logs/checkpoints/{tcn,lstm}_fold_{1..5}.keras`
- **Audit & benchmark reports:** `data/results/lightoauth2logs/task{1,2,3,3a,3b,3c}_*.{json,md,csv}`

---

## Known Portability Notes

Several secondary analysis and legacy scripts contain machine-specific absolute paths from the original development machines (including Windows drive paths and Hadoop paths; no secrets or credentials are included). These paths may need to be adjusted locally before running those secondary workflows:

- `D:\Reshma\light-oauth2-logs\...` in `build_lo2_causal_interactions.py`, `rebuild_lo2_causal_features.py`, `rf_lo2_causal_ablation.py`, `rf_lo2_causal_diagnostic.py`, and `train_lo2_causal_tcn.py`
- `D:\light-oauth2-logs` in `analysis.py`
- `C:\hadoop` in `create_lo2_cv_split.py`, `diagnose_lo2_features.py`, `prepare_lo2_tcn_data.py`, and `spark_analyze_lo2_features.py`
- `C:\Users\reshm\...` references in documentation files (`DEPENDENCY_ANALYSIS.md`)

---

## Team Collaboration & Git Workflow

1. **Never commit** `.venv*/`, raw logs (`oauth2_logs_LO2_run_*/`), large CSVs (>50 MB), or JVM crash dumps (`hs_err_pid*.log`).
2. Create feature branches for changes (`git checkout -b feature/<topic>`), pull latest `main` before starting work, and submit Pull Requests for review.
3. If you add new Python packages, update `requirements.txt` and document compatibility notes in `DEPENDENCY_ANALYSIS.md`.
4. If the team decides to track large binary files (`lo2_causal_sequences_overlap.npz`, large CSVs, or `.keras`/Parquet folders) via GitHub, use **Git LFS** (`git lfs install`).
5. Never commit credentials, API keys, tokens, or `.env` files.
