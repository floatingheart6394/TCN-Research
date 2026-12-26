# Light-OAuth2-Logs: Complete Dependency Analysis

**Date:** November 2026  
**Analyzed Repository:** `light-oauth2-logs`  
**Host Environment:** Windows (Intel x86_64), Python 3.13 (system default), Python 3.11.9 (installed)

---

## 1. Executive Summary

This document presents a comprehensive static and dynamic dependency analysis for the **`light-oauth2-logs`** repository. The project implements an end-to-end Big Data and Deep Learning research workflow for anomaly detection on OAuth2 distributed microservice audit logs:

1. **Exploratory Baseline (Legacy):** LogLead-based parsing, feature extraction, and shallow anomaly detection (`analysis.py`).
2. **Big Data Processing Pipeline:** Apache Spark (PySpark) jobs that ingest over 41 million log events, partition execution streams, and construct 32-event sliding-window temporal sequence datasets serialized to Apache Parquet format (`spark_build_lo2_sequences.py`, `build_lo2_tcn_structured.py`, `create_lo2_cv_split.py`).
3. **Machine Learning & Feature Diagnostics:** Classical tree-based diagnostics (Random Forests, Decision Trees) and causal interaction ablation studies across log sources (`rf_lo2_*.py`).
4. **Deep Learning Benchmarking:** Matched Temporal Convolutional Network (TCN) versus Long Short-Term Memory (LSTM) sequence classification models trained with TensorFlow and Keras 3 (`run_task3_lo2_benchmark.py`, `train_lo2_*.py`).
5. **Statistical Auditing:** Forensic statistical recomputation and hypothesis testing (paired sample t-tests via SciPy) across 5-fold cross-validation results (`scratch/build_task3a_audit.py`).

Every Python script (`.py`), notebook (`.ipynb`), JSON configuration, and markdown artifact was parsed using Python's Abstract Syntax Tree (`ast`). Exactly **46 Python scripts** were discovered across the repository:
- **9 scripts** rely strictly on Python's Standard Library.
- **37 scripts** require third-party libraries.
- Exactly **11 third-party packages** are genuinely required across all subsystems.

---

## 2. Python 3.13 Compatibility Evaluation

### The Core Challenge
The host system currently defaults to **Python 3.13.9** (configured in the local `.venv`). However, running the full project pipeline under Python 3.13 is blocked by multiple upstream ecosystem incompatibilities:

1. **TensorFlow 2.20.0:**
   - Official stable pre-compiled wheels for TensorFlow 2.20.0 do **not** exist for Python 3.13 on PyPI (cp313-win_amd64). Attempting to run `pip install tensorflow==2.20.0` under Python 3.13 immediately terminates with `No matching distribution found`.
   - While Python 3.13 support was introduced in TensorFlow 2.21+ / nightly, installing 2.21+ violates the strict benchmark environment gate.
2. **Hardcoded Environment Gate in `run_task3_lo2_benchmark.py`:**
   - The primary benchmarking script contains an unbypassable runtime environment check (lines 58–79):
     ```python
     if not py_ver.startswith("3.9"):
         raise RuntimeError(f"Environment Gate Failure: Python={py_ver}, expected 3.9.x")
     if tf_ver != "2.20.0":
         raise RuntimeError(f"Environment Gate Failure: TensorFlow={tf_ver}, expected 2.20.0")
     if keras_ver != "3.10.0":
         raise RuntimeError(f"Environment Gate Failure: Keras={keras_ver}, expected 3.10.0")
     if np_ver != "2.0.2":
         raise RuntimeError(f"Environment Gate Failure: NumPy={np_ver}, expected 2.0.2")
     ```
   - Running `run_task3_lo2_benchmark.py` under Python 3.13 (or any version other than 3.9) triggers an immediate `RuntimeError`.
3. **PySpark 3.5.x on Python 3.13:**
   - Apache Spark 3.5.x officially supports Python 3.8 through 3.11.
   - On Python 3.13, PySpark encounters critical runtime failures during Py4J socket gateway communication, worker initialization, and cloudpickle serialization due to internal CPython 3.13 bytecode changes.
4. **NumPy 2.0.2 Binary Wheels:**
   - The locked benchmark requires `numpy==2.0.2`. Pre-compiled binary wheels for NumPy 2.0.2 on Windows exist only for Python 3.9 through 3.12. On Python 3.13, `pip` attempts to compile NumPy from source, requiring a full MSVC C/C++ toolchain and BLAS/LAPACK binaries, which typically fails on developer laptops. (NumPy wheels for 3.13 began at 2.1.0+).

### Recommended Python Version
- **For Full Development & Big Data + Deep Learning Pipelines:** **Python 3.11.x** (e.g., Python 3.11.9, which is already installed on the host system at `C:\Users\reshm\AppData\Local\Programs\Python\Python311\python.exe`). Python 3.11 has full binary wheel support for PySpark 3.5, TensorFlow 2.20, Keras 3.10, NumPy 2.0.2, Scikit-Learn, PyArrow, and LogLead.
- **For Exact Reproduction of the Locked Task 3 Benchmark:** **Python 3.9.10** (strictly enforced by `verify_environment_gate()` in `run_task3_lo2_benchmark.py`).

---

## 3. Comprehensive Dependency Inventory

The following 11 third-party packages are genuinely required by the repository:

| Package | Recommended Specifier | Category | Importing Files | Concrete Evidence & Source Location |
| :--- | :--- | :--- | :--- | :--- |
| **`numpy`** | `numpy==2.0.2` | Core / DL / ML | 24 scripts | Matrix operations, sequence window slicing, random seeds (`run_task3_lo2_benchmark.py:73`, `task2_lo2_benchmark_protocol.json`, `rf_lo2_*.py`). |
| **`pandas`** | `pandas>=2.0.0,<3.0.0` | Core / Tabular | 22 scripts | DataFrame management, Parquet-to-Pandas conversion, CSV export (`spark_build_lo2_sequences.py:2`, `run_task3_lo2_benchmark.py:21`). |
| **`scikit-learn`** | `scikit-learn>=1.3.0,<1.7.0` | ML Diagnostics | 12 scripts | `RandomForestClassifier`, `ColumnTransformer`, `OneHotEncoder`, `Pipeline`, metrics (`roc_auc_score`, `average_precision_score`, `f1_score`). |
| **`pyspark`** | `pyspark>=3.5.0,<3.6.0` | Big Data Pipeline | 10 scripts | `SparkSession`, DataFrame window functions, Parquet writer (`spark_build_lo2_sequences.py:1`, `build_lo2_tcn_structured.py:33`). |
| **`pyarrow`** | `pyarrow>=14.0.0` | Big Data Storage | 2 scripts + engine | Direct Parquet streaming (`pyarrow.parquet as pq`) in `run_task3_lo2_benchmark.py:19` and `train_lo2_tcn.py:88`; PySpark/Pandas backend. |
| **`tensorflow`** | `tensorflow==2.20.0` | Deep Learning | 7 scripts | Deep neural network training (TCN & LSTM), gradient optimization, callbacks (`run_task3_lo2_benchmark.py:22`, `train_lo2_causal_tcn.py:7`). |
| **`keras`** | `keras==3.10.0` | Deep Learning | 2 scripts | Keras 3 standalone model architecture definition and `.keras` zip artifact serialization (`run_task3_lo2_benchmark.py:23`, `scratch/forensic_audit_part2.py:51`). |
| **`psutil`** | `psutil>=5.9.0` | System Profiling | 1 script | CPU core counting, RAM limit verification, and peak RSS memory profiling (`run_task3_lo2_benchmark.py:40-42`). |
| **`scipy`** | `scipy>=1.11.0` | Statistical Audit | 2 scripts | Two-sided paired sample t-tests (`scipy.stats.ttest_rel`) and p-value validation (`scratch/build_task3a_audit.py:12`, `scratch/forensic_audit_part2.py:4`). |
| **`polars`** | `polars>=0.20.0` | Legacy Baseline | 1 script | Fast columnar DataFrame engine utilized in LogLead exploratory workflow (`analysis.py:4`). |
| **`loglead`** | `loglead>=0.3.0` | Legacy Baseline | 1 script | Log loading and drain parsing for LO2v2 logs (`analysis.py:5-11`, `README.md:47`). |

---

## 4. Standard Library Modules (Excluded)

The following modules were identified across the 46 Python scripts but belong to the Python standard library. They are **not** third-party dependencies and must never be included in `requirements.txt`:

- `collections` (`Counter`, `defaultdict`)
- `csv`
- `gc`
- `glob`
- `json`
- `os`
- `pathlib` (`Path`)
- `platform`
- `random`
- `re`
- `shutil`
- `sys`
- `time`
- `warnings`

### Pure Standard-Library Scripts (9 scripts)
These scripts require zero third-party packages and execute in any standard Python environment:
1. `build_lo2_api_dataset.py`
2. `extract_lo2_rich_events.py`
3. `generate_task3_md_report.py`
4. `inspect_lo2.py`
5. `inspect_lo2_raw_logs.py`
6. `preprocess_lo2.py`
7. `scratch/execute_task3b_corrections.py`
8. `scratch/execute_task3c_corrections.py`
9. `summarize_results.py`

---

## 5. Subsystem Categorization: Mandatory vs. Optional

Depending on the operational objective, the repository divides into five clear subsystems:

### Subsystem 1: Machine Learning Diagnostics & Tabular Preprocessing
- **Mandatory Packages:** `numpy`, `pandas`, `scikit-learn`
- **Scope:** Feature engineering, causal interaction calculations, and Random Forest baseline evaluations (`rf_lo2_*.py`, `build_lo2_*.py`).
- **Python Compatibility:** Python 3.9, 3.10, 3.11, 3.12, and 3.13.

### Subsystem 2: Big Data Sequence Pipeline (PySpark & Parquet)
- **Mandatory Packages:** `pyspark`, `pyarrow`, `pandas`, `numpy`
- **Scope:** Large-scale log transformation across 41M+ events into 32-event sliding sequence Parquet datasets (`spark_build_lo2_sequences.py`, `build_lo2_tcn_structured.py`, `create_lo2_cv_split.py`).
- **System Prerequisites:**
  - Java Runtime Environment (JRE/JDK 8, 11, or 17). (Verified via `hs_err_pid18064.log` running OpenJDK 17).
  - Windows Hadoop native binaries (`winutils.exe` and `hadoop.dll`) located in `C:\hadoop\bin`. All Spark scripts in the project configure `os.environ["HADOOP_HOME"] = r"C:\hadoop"`.
- **Python Compatibility:** Python 3.9 through 3.11 (Blocked on Python 3.13).

### Subsystem 3: Deep Learning (TCN / LSTM) & Locked Benchmark
- **Mandatory Packages:** `tensorflow`, `keras`, `pyarrow`, `numpy`, `pandas`, `scikit-learn`, `psutil`
- **Scope:** Training and benchmarking temporal convolutional models and LSTM models across 5 folds (`run_task3_lo2_benchmark.py`, `train_lo2_*.py`).
- **Python Compatibility:** Strictly Python 3.9 for `run_task3_lo2_benchmark.py`; Python 3.9–3.11 for remaining training scripts. (Blocked on Python 3.13).

### Subsystem 4: Forensic Auditing & Statistical Verification
- **Mandatory Packages:** `scipy`, `numpy`, `tensorflow`, `keras`
- **Scope:** Re-computing validation timing metrics, memory footprints, and paired sample hypothesis tests (`scratch/build_task3a_audit.py`, `scratch/forensic_audit_part2.py`).
- **Python Compatibility:** Python 3.9 through 3.11.

### Subsystem 5: Legacy LogLead Baseline Analysis (Optional)
- **Optional Packages:** `loglead`, `polars`
- **Scope:** Legacy baseline from the initial study (`analysis.py`, `prerun results/parse_results.py`).
- **Python Compatibility:** Python 3.10 through 3.13.

---

## 6. Potential Dependency Conflicts & Resolution

1. **NumPy 2.x Compatibility with TensorFlow:**
   - Historically, TensorFlow 2.15 and older were strictly incompatible with NumPy 2.x.
   - However, the benchmark configuration in this repository explicitly specifies **TensorFlow 2.20.0**, **Keras 3.10.0**, and **NumPy 2.0.2**, which were released with mutual NumPy 2.x ABI support. Do not downgrade NumPy to 1.x, as doing so violates the environment gate.
2. **Keras Standalone vs. TensorFlow Submodule:**
   - In TensorFlow 2.16+, Keras 3 became the default standalone implementation.
   - Scripts in this repo import both `import keras` and `from tensorflow.keras import layers`. Installing `tensorflow==2.20.0` and `keras==3.10.0` satisfies both import mechanisms seamlessly.
3. **Windows Native PySpark Configuration:**
   - When running PySpark on Windows without proper native binaries, PySpark fails with `UnsatisfiedLinkError: org.apache.hadoop.io.nativeio.NativeIO$Windows.access0`.
   - The scripts already contain logic pointing to `C:\hadoop`. Ensure `winutils.exe` and `hadoop.dll` are placed in `C:\hadoop\bin`.

---

## 7. Virtual Environment Setup Instructions

The local workstation currently has Python 3.13 as default and Python 3.11.9 installed at:  
`C:\Users\reshm\AppData\Local\Programs\Python\Python311\python.exe`

### Method A: Recommended Setup (Python 3.11 - Full Pipeline Support)
This environment supports all Big Data (Spark), Deep Learning (TensorFlow/Keras), Machine Learning (Scikit-Learn), and Legacy (LogLead) scripts without Python 3.13 wheel issues:

```powershell
# 1. Navigate to the project root
cd C:\Users\reshm\OneDrive\Desktop\light-oauth2-logs

# 2. Create a clean virtual environment using Python 3.11
& "C:\Users\reshm\AppData\Local\Programs\Python\Python311\python.exe" -m venv .venv311

# 3. Activate the virtual environment
.\.venv311\Scripts\Activate.ps1

# 4. Upgrade pip and build tools
python -m pip install --upgrade pip setuptools wheel

# 5. Install all dependencies from requirements.txt
pip install -r requirements.txt
```

---

### Method B: Benchmark Gate Reproduction (Python 3.9)
If you need to execute `run_task3_lo2_benchmark.py` directly without triggering the environment gate `RuntimeError`:

```powershell
# 1. Install Python 3.9.10 (if not already installed)
# winget install Python.Python.3.9

# 2. Create and activate Python 3.9 virtual environment
py -3.9 -m venv .venv39
.\.venv39\Scripts\Activate.ps1

# 3. Upgrade pip
python -m pip install --upgrade pip

# 4. Install requirements
pip install -r requirements.txt
```

---

### Method C: Lightweight Setup on Current Python 3.13
If you only need to run the data preprocessing, event extraction, and Random Forest feature diagnostic scripts on Python 3.13 without Big Data / Deep Learning:

```powershell
# 1. Activate existing Python 3.13 venv
.\.venv\Scripts\Activate.ps1

# 2. Upgrade pip
python -m pip install --upgrade pip

# 3. Install the subset of packages supporting Python 3.13
pip install "numpy>=2.1.0" "pandas>=2.2.0" "scikit-learn>=1.5.0" "pyarrow>=18.0.0" "scipy>=1.14.0" "psutil>=6.0.0" "polars>=1.10.0" "loglead>=0.3.0"
```

---

## 8. Verification and Evidence Matrix

| Script Name | `numpy` | `pandas` | `sklearn` | `pyspark` | `pyarrow` | `tensorflow` | `keras` | `psutil` | `scipy` | `polars` | `loglead` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `analysis.py` | | | ✔ | | | | | | | ✔ | ✔ |
| `analyze_lo2_distribution.py` | | ✔ | | | | | | | | | |
| `analyze_lo2_temporal_patterns.py` | | ✔ | | | | | | | | | |
| `analyze_run_split.py` | | | | ✔ | | | | | | | |
| `build_lo2_api_dataset.py` | | | | | | | | | | | |
| `build_lo2_causal_interactions.py` | ✔ | ✔ | | | | | | | | | |
| `build_lo2_interactions.py` | ✔ | ✔ | | | | | | | | | |
| `build_lo2_overlapping_causal_sequences.py` | ✔ | ✔ | | | | | | | | | |
| `build_lo2_rich_causal_features.py` | ✔ | ✔ | | | | | | | | | |
| `build_lo2_sequences.py` | | ✔ | | | | | | | | | |
| `build_lo2_tcn_structured.py` | | | | ✔ | | | | | | | |
| `build_lo2_temporal_interactions.py` | ✔ | ✔ | | | | | | | | | |
| `create_lo2_cv_split.py` | | | | ✔ | | | | | | | |
| `diagnose_lo2_features.py` | ✔ | | ✔ | ✔ | | | | | | | |
| `extract_lo2_rich_events.py` | | | | | | | | | | | |
| `generate_task3_md_report.py` | | | | | | | | | | | |
| `inspect_lo2.py` | | | | | | | | | | | |
| `inspect_lo2_raw_logs.py` | | | | | | | | | | | |
| `lo2_per_test_diagnostic.py` | ✔ | ✔ | | | | | | | | | |
| `prepare_lo2_tcn_data.py` | | | | ✔ | | | | | | | |
| `preprocess_lo2.py` | | | | | | | | | | | |
| `prerun results/parse_results.py` | | ✔ | | | | | | | | | |
| `rebuild_lo2_causal_features.py` | ✔ | ✔ | | | | | | | | | |
| `rf_lo2_causal_ablation.py` | ✔ | ✔ | ✔ | | | | | | | |
| `rf_lo2_causal_diagnostic.py` | ✔ | ✔ | ✔ | | | | | | | |
| `rf_lo2_diagnostic.py` | ✔ | ✔ | ✔ | | | | | | | |
| `rf_lo2_rich_causal_diagnostic.py` | ✔ | ✔ | ✔ | | | | | | | |
| `rf_lo2_temporal_diagnostic.py` | ✔ | ✔ | ✔ | | | | | | | |
| `run_task3_lo2_benchmark.py` | ✔ | ✔ | ✔ | | ✔ | ✔ | ✔ | ✔ | | | |
| `spark_analyze_lo2.py` | | | | ✔ | | | | | | | |
| `spark_analyze_lo2_features.py` | | | | ✔ | | | | | | | |
| `spark_build_lo2_sequences.py` | | ✔ | | ✔ | | | | | | |
| `summarize_results.py` | | | | | | | | | | | |
| `train_lo2_causal_tcn.py` | ✔ | ✔ | ✔ | | | ✔ | | | | | |
| `train_lo2_overlapping_causal_tcn.py` | ✔ | | ✔ | | | ✔ | | | | | |
| `train_lo2_structured_tcn.py` | ✔ | | | ✔ | | ✔ | | | | | |
| `train_lo2_structured_tcn_v2.py` | ✔ | ✔ | ✔ | ✔ | | ✔ | | | | | |
| `train_lo2_tcn.py` | ✔ | | ✔ | | ✔ | ✔ | | | | | |
| `validate_lo2_dataset.py` | | ✔ | | | | | | | | | |
| `validate_lo2_tcn_features.py` | ✔ | ✔ | | | | | | | | | |
| `scratch/build_task3a_audit.py` | ✔ | | | | | | | | ✔ | | |
| `scratch/check_metrics_math.py` | ✔ | | | | | | | | | | |
| `scratch/execute_task3b_corrections.py` | | | | | | | | | | | |
| `scratch/execute_task3c_corrections.py` | | | | | | | | | | | |
| `scratch/forensic_audit.py` | ✔ | | | | | | | | | | |
| `scratch/forensic_audit_part2.py` | ✔ | | | | | ✔ | ✔ | | ✔ | | |
