# LightOAuth2Logs (LO2) Dataset & Leakage Audit Report

**Study Title:** Computational Efficiency Comparison of Temporal Convolutional Networks (TCN) and LSTM for Anomaly Detection  
**Document:** TASK 1 — LightOAuth2Logs Dataset & Leakage Audit  
**Target Workload:** LightOAuth2Logs (LO2v2) Microservice Benchmark  
**Evaluation Target:** TCN vs 2-Layer LSTM Controlled Computational Benchmark  
**Date of Audit:** October 7, 2026  
**Auditor:** Antigravity Autonomous Research & Verification Agent  
**Artifact Status:** Completed (Read-Only Inspection; Zero Artifacts Overwritten or Modified)

---

## 1. Executive Summary

This report delivers a rigorous dataset provenance, sequence generation, and leakage audit of the **LightOAuth2Logs (LO2)** dataset to evaluate its suitability as a second, independent benchmark for our empirical study:
$$\text{"Computational Efficiency Comparison of Temporal Convolutional Networks (TCN) and LSTM for Anomaly Detection"}$$

Following our initial benchmark on the **AnoMod** dataset, the core objective is to determine whether a scientifically defensible, leakage-free benchmark comparing **TCN vs 2-layer LSTM** can be established on LO2 under matched computational, architectural, and operational conditions (equal input dimensions, batch size, parameter capacity, stopping criteria, and hardware execution).

### Key Audit Findings

1. **Exact Dataset Scale Verified:**
   - The primary Spark/Parquet sequence dataset `lo2_sequences_L32_spark` contains **exactly 1,289,180 sequences** of length $L=32$.
   - **Extreme Inverted Class Imbalance:** **22,356 Normal** sequences (1.734%) versus **1,266,824 Anomalous** sequences (98.266%), representing an anomaly-to-normal ratio of **56.67 : 1**.
   - The identical 1,289,180 count was cross-verified across `lo2_sequences_L32.csv` and `lo2_tcn_structured`.

2. **Strict Source Hierarchy & Traceability (100% Preserved):**
   - The dataset originates from **115 raw run directories**; exactly **112 complete runs** contain all 54 OAuth2 test scenarios (1 `correct` and 53 fault injection scenarios) across 7 microservices.
   - Three incomplete runs (`oauth2_logs_LO2_run_1739430001` with 40 tests, `oauth2_logs_LO2_run_1739710801` with 17 tests, and `oauth2_logs_LO2_run_1740056401` with 49 tests) were correctly filtered out during initial ingestion.
   - Every processed sequence in `lo2_sequences_L32_spark` is uniquely and bijectively mapped by the composite key `(run_id, test_type, service, sequence_id)` with **zero duplicates** across the entire 1,289,180 records.

3. **Sole Defensible Split Unit (`run_id`):**
   - Naive sequence-level splitting causes catastrophic same-run and temporal leakage.
   - Splitting by `test_type` is mathematically unfeasible for supervised classification because **`test_type == 'correct'` is the sole source of normal data (22,356 sequences)**; holding out test types leaves the remaining splits with 0 normal instances.
   - Splitting by microservice (`service`) converts the experiment into an out-of-domain cross-service transfer task across only 6 services.
   - **`run_id` (Execution Run)** is the only independent unit: all 112 runs contain all 54 tests, all 6 services, and both normal and anomaly instances.
   - The pre-existing `lo2_cv_split` artifact partitions the 112 runs cleanly into **5 Development Folds (18 runs each, 90 total)** and **1 Locked Final Test Split (22 runs, ~20%)** with **zero run overlap**.

4. **Severe Feature Redundancy & Signal Deficit in `lo2_tcn_structured`:**
   - In `build_lo2_tcn_structured.py`, Feature 4 (`has_uuid`) is **identically 0.0 across 100% of sequences** (dead code due to regex mismatch).
   - Feature 3 (`component_count`) is **100% mathematically duplicate** to Feature 2 (`path_depth`).
   - **503,961 sequences (39.09% of the dataset)** belonging to `token` and `code` services consist entirely of constant repetitions of a single endpoint (`/oauth2/token` or `/oauth2/code`), resulting in identical input tensors across normal and anomaly classes.
   - For the remaining 4 services, **97.66% of anomalous sequences contain only standard normal endpoints** because faults reside in HTTP status codes and payloads rather than URL strings. Consequently, models trained on `lo2_tcn_structured` achieve an ROC-AUC of ~0.509 (pure random chance).

### Final Decision: CONDITIONAL GO

The dataset is granted **CONDITIONAL GO**.  
LO2 is structurally and computationally sound for benchmarking **TCN vs 2-layer LSTM computational efficiency** (runtime latency, FLOPs, parameter capacity, throughput, and CPU scaling) on fixed tensor dimensions $(N, 32, D)$ under the strict run-level partitioning of `lo2_cv_split`. However, model training must **NOT** proceed until the next protocol task resolves feature pruning, class rebalancing (controlled training undersampling), and signal representation.
---

## 2. Dataset Inventory

The project workspace at `d:\Reshma\light-oauth2-logs` contains 123 directories and 71 files representing raw logs, intermediate CSV extractions, distributed Spark Parquet partitions, serialized NumPy arrays, and diagnostic models.

### Comprehensive Artifact Inventory Table

| Artifact Name / Path | Type / Format | Size on Disk | Row / Sample Count | Role in Hierarchy | Generating Script | Integrity Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `oauth2_logs_LO2_run_*` (115 dirs) | Raw Log Folders | ~28.5 GB | Thousands of log files | Level 2 (Raw Source) | Synthetic Test Harness | 112 Complete (54 tests), 3 Incomplete |
| `lo2_sequences_L32_spark` | Apache Parquet (194 parts) | 154.2 MB | **1,289,180** sequences | Level 7 (Primary Sequences) | `spark_build_lo2_sequences.py` | Verified: 0 nulls, 0 duplicate keys |
| `lo2_sequences_L32.csv` | Plain CSV | 943.7 MB | **1,289,180** rows | Level 7 (Sequences CSV) | `build_lo2_sequences.py` | Verified match to Spark Parquet |
| `lo2_tcn_structured` | Apache Parquet (148 parts) | 268.4 MB | **1,289,180** sequences | Level 7 (TCN Features 32x9) | `build_lo2_tcn_structured.py` | Verified: Shape (1289180, 32, 9) |
| `lo2_cv_split` | Apache Parquet (1 part) | 2.1 KB | **112** runs | Split Metadata | `create_lo2_cv_split.py` | Verified: 90 dev runs, 22 test runs |
| `lo2_causal_sequences_overlap.npz` | Compressed NPZ | 52.2 MB | X_tr: 218,860, X_te: 148,343 | Causal Sequence Subset | `build_lo2_overlapping_causal_sequences.py` | 5-run pilot subset, stride=8 |
| `lo2_rich_events_sample.csv` | Plain CSV | 682.1 MB | 3,655,735 events | Level 6 (Rich Event Extraction) | `extract_lo2_rich_events.py` | 5 runs sample (35 columns) |
| `lo2_temporal_interactions.csv` | Plain CSV | 1,029.4 MB | 2,986,805 interactions | Level 6 (Temporal Features) | `build_lo2_temporal_interactions.py` | Chronologically sorted |
| `lo2_causal_interactions.csv` | Plain CSV | 945.2 MB | 2,986,805 interactions | Level 6 (Causal State) | `build_lo2_causal_interactions.py` | 45 causal columns |
| `lo2_rich_causal.csv` | Plain CSV | 1,292.7 MB | 2,986,805 interactions | Level 6 (Full Causal Features) | `build_lo2_rich_causal_features.py` | 66 features |
| `lo2_causal_final.csv` | Plain CSV | 935.6 MB | 2,986,805 interactions | Level 6 (Causal Final) | `rebuild_lo2_causal_features.py` | 51 features |
| `lo2_tcn_feature_validation_X.npy` | NumPy NPY | 3.6 MB | 3,125 sequences | Validation Slice | `validate_lo2_tcn_features.py` | Shape (3125, 32, 9) |
| `lo2_tcn_feature_validation_y.npy` | NumPy NPY | 12.6 KB | 3,125 labels | Validation Slice | `validate_lo2_tcn_features.py` | Shape (3125,) |
| `prerun results/` | Directory | 248 KB | 4 files | LogLead Prior Benchmark | `analysis.py` | Baseline Stage 2 results |

*Checksums/Manifests:* No pre-existing MD5/SHA256 manifests existed in the repository prior to this audit.
---

## 3. Dataset Provenance & Hierarchy

Based on inspectable filesystem directories, configuration files, and Spark generation pipelines, the provenance hierarchy of LightOAuth2Logs is structured as follows:

```
Level 1: Dataset (LightOAuth2Logs v2 / LO2)
  │
  └── Level 2: Runs / Executions (115 total in raw root, 112 complete)
        │       Identifier: oauth2_logs_LO2_run_<epoch_timestamp>
        │
        └── Level 3: OAuth2 Test Scenarios (54 test directories per complete run)
              │       1 "correct" (baseline normal workload)
              │       53 fault injection scenarios (HTTP 400, 401, 404 fault variants)
              │
              └── Level 4: Microservices (7 in raw logs, 6 in API sequence extraction)
                    │       client, code, refresh-token, service, token, user (+ key in raw)
                    │
                    └── Level 5: Service Log Files
                          │       light-oauth2-oauth2-<service>-1.log
                          │
                          └── Level 6: Raw Events
                                │       ApiNormalisedPath log statements with timestamps
                                │
                                └── Level 7: Windows / Sequences
                                        32-event non-overlapping windows (1,289,180 total)
```

### Hierarchy Level Specification Table

| Level | Formal Identifier / Pattern | Total Count | Preserved in Processed Parquet? | Traceable from Sequence? | Multiplicity per Parent |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Level 1: Dataset** | `LightOAuth2Logs` | 1 | Yes (Context) | Yes | 1 |
| **Level 2: Run** | `oauth2_logs_LO2_run_<timestamp>` | 112 complete (115 raw) | Yes (`run_id` column) | Yes | 112 runs per dataset |
| **Level 3: Test Scenario** | Directory name (e.g. `correct`, `delete_token_404`) | 54 unique types | Yes (`test_type` column) | Yes | 54 tests per complete run |
| **Level 4: Service** | `client`, `code`, `refresh-token`, `service`, `token`, `user` | 6 (processed), 7 (raw) | Yes (`service` column) | Yes | 6 services per test |
| **Level 5: Log File** | `light-oauth2-oauth2-{service}-1.log` | ~42,336 files | Implied by `(run, test, service)` | Yes | 1 log file per service per test |
| **Level 6: Event** | Line with `ApiNormalisedPath` & timestamp | ~42,000,000 | Aggregated into `sequence_paths` | Yes (by offset $k \cdot 32$) | $32 \times$ sequences |
| **Level 7: Sequence** | `sequence_id` (0, 1, 2, ... $K$) | **1,289,180** | Yes (`sequence_id` column) | Yes | 1 to 142 sequences per stream |

*Service Omission Rationale:* In `build_lo2_api_dataset.py`, the `key` service log (`light-oauth2-oauth2-key-1.log`) was audited. It handles internal Hazelcast caching (`ClientMapStore`, `ServiceMapStore`) and contains exactly **0 lines with `ApiNormalisedPath`**. Consequently, `key` was omitted from the API sequence extraction, leaving 6 active microservices with REST API traffic.
---

## 4. Sequence Construction Audit

Sequence construction was audited from `spark_build_lo2_sequences.py` and `build_lo2_sequences.py`.

### Detailed Construction Parameters

- **Sequence Length ($L$):** Exactly 32 events.
- **Stride:** 32 events.
- **Window Overlap:** **No overlap**. Windows are strictly disjoint.
- **Boundary Crossing:** **Strictly forbidden**. Windows do not cross event, test scenario, service, or run boundaries. Whenever `(run_id, test_type, service)` changes, the event buffer is cleared (`buffer = []`).
- **Leftover Handling & Padding:** **No padding is used**. Leftover events ($N \pmod{32}$) at the conclusion of a log stream are dropped because they cannot form an unpadded length-32 sequence.
- **API Path Normalization:** Paths are sanitized using regular expressions replacing 36-character UUID strings and hexadecimal hashes with literal `{id}` tokens, while retaining semantic tokens (`none`, `not_a_client_id`, `not_service_id`, `AAAAAA`).
- **Label Definition:**
  $$\text{label} = \begin{cases} 0, & \text{if } \text{test\_type} == \text{"correct"} \\ 1, & \text{otherwise (all 53 fault injection scenarios)} \end{cases}$$
- **Normalization/Scaling:** No global statistical normalization, zero-centering, or z-score scaling was applied prior to sequence storage.
---

## 5. Sequence-to-Source Traceability

The most critical requirement of this audit is determining whether every processed sequence can be linked back to its original physical source execution.

### Composite Key Traceability Audit

We audited the composite primary key:
$$\mathcal{K} = (\text{run\_id}, \text{test\_type}, \text{service}, \text{sequence\_id})$$

1. **Uniqueness:**
   - Evaluated across all **1,289,180 rows** in `lo2_sequences_L32_spark`.
   - **Duplicate rows found: 0**.
   - $\mathcal{K}$ forms an exact candidate primary key.
2. **Mathematical Window Mapping:**
   - Because events were processed in sequential log order, `sequence_id` represents the exact chronological window index $k \in \{0, 1, \dots\}$.
   - Event index range in raw log: $[\text{sequence\_id} \times 32, (\text{sequence\_id} + 1) \times 32 - 1]$.
   - Source log file path: `d:\Reshma\light-oauth2-logs\<run_id>\<test_type>\light-oauth2-oauth2-<service>-1.log`.

### Source-Level Population Statistics

- **Unique Runs in Processed Data:** **112**
- **Unique Test Types:** **54** (1 Normal, 53 Fault)
- **Unique Services:** **6** (`client`, `code`, `refresh-token`, `service`, `token`, `user`)

#### Sequences per Source Run Summary ($N=112$ Runs)

| Metric | Total Sequences per Run | Normal Sequences per Run | Anomalous Sequences per Run | Normal Fraction (%) |
| :--- | :--- | :--- | :--- | :--- |
| **Minimum** | 7,015 | 34 | 6,810 | 0.38% |
| **Maximum** | 14,780 | 443 | 14,515 | 3.51% |
| **Mean** | 11,510.5 | 199.6 | 11,310.9 | 1.74% |
| **Standard Deviation** | 1,589.1 | 107.0 | 1,569.1 | 0.82% |
| **Total Across Runs** | **1,289,180** | **22,356** | **1,266,824** | **1.734%** |

*Critical Provenance Takeaway:* **Every single run among the 112 complete runs contains both normal sequences (minimum 34) and anomalous sequences (minimum 6,810).** No run is exclusively normal or exclusively anomalous.

#### Sequences per Service Summary

| Service | Total Sequences | Normal Sequences | Anomalous Sequences | Normal Fraction (%) | Unique Endpoint Patterns |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `client` | 172,248 | 2,996 | 169,252 | 1.74% | 172,244 |
| `code` | 139,261 | 2,166 | 137,095 | 1.56% | **1** (constant `/oauth2/code`) |
| `refresh-token`| 211,224 | 3,644 | 207,580 | 1.73% | 211,224 |
| `service` | 181,070 | 3,167 | 177,903 | 1.75% | 181,064 |
| `token` | 364,700 | 6,529 | 358,171 | 1.79% | **1** (constant `/oauth2/token`) |
| `user` | 220,677 | 3,854 | 216,823 | 1.75% | 220,677 |
| **All Services** | **1,289,180** | **22,356** | **1,266,824** | **1.734%** | **785,211** |
---

## 6. Leakage Analysis for Future Splits

We systematically audited eight potential leakage vectors across all artifacts:

### Detailed Evaluation of the 8 Leakage Vectors

#### 1. Same-Run Leakage: **PASS** (under Run-Level Split) / **FAIL** (under Sequence-Level Split)
- *Risk:* Sequences from execution Run $A$ appearing in both training and test sets.
- *Evidence:* In `lo2_cv_split`, all 112 runs are assigned to distinct groups (18 runs per development fold, 22 runs in final test). Run intersection between any pair of splits is exactly **0 runs**. If a researcher were to perform random sequence-level train/test splitting, sequences from the same run would contaminate both splits (FAIL). Under run-level grouping, this vector is completely eliminated (**PASS**).

#### 2. Same-Test Leakage: **WARNING**
- *Risk:* Sequences from the same test scenario (e.g. `access_token_auth_header_error_401`) appearing across splits.
- *Evidence:* Every complete run executes all 54 test scenarios. Therefore, all 54 test scenarios appear in all folds and in the final test set. If the research claim were "generalization to novel, unseen zero-shot fault scenarios", this would be an invalidating flaw. However, for evaluating "in-distribution detection efficiency across independent execution instances", this setup is standard. Furthermore, as established below, holding out `test_type` is impossible because `correct` is the only normal class. Classified as **WARNING**.

#### 3. Same-Service Leakage: **WARNING**
- *Risk:* Sequences from the same microservice appearing in all splits.
- *Evidence:* All 6 microservices appear in every fold and the final test set. Because a microservice architecture functions as an interdependent topology where all nodes must be monitored, testing on the same service set across independent executions is realistic. However, service ID (feature 1) is constant within each sequence and allows models to memorize service-specific marginals. Classified as **WARNING**.

#### 4. Temporal Overlap: **PASS**
- *Risk:* Neighboring windows sharing timestamps or events.
- *Evidence:* In `lo2_sequences_L32_spark`, $\text{stride} = \text{length} = 32$. There is **0% overlap** between adjacent windows. Window boundaries are cleared when switching streams. (Note: in the separate causal artifact `lo2_causal_sequences_overlap.npz`, stride was 8, yielding 75% overlap, but train and test were separated by run ID). For the primary dataset, this vector is clean (**PASS**).

#### 5. Duplicate / Near-Duplicate Sequences: **FAIL / WARNING**
- *Risk:* Identical sequence patterns occurring across splits with conflicting labels.
- *Evidence:* **503,961 sequences (39.09% of the entire dataset)** consist of 32 consecutive repetitions of a single endpoint (`/oauth2/token` in `token` service, and `/oauth2/code` in `code` service).
  - In `token`: 6,529 normal sequences and 358,171 anomalous sequences have **100% identical feature representations**.
  - In `code`: 2,166 normal sequences and 137,095 anomalous sequences have **100% identical feature representations**.
  - Exactly 4 sequence patterns in the final test set (accounting for 98,794 sequences, or 39.18% of the test set) are identical to patterns in the development set, yet carry contradictory labels across classes (**FAIL / WARNING**).

#### 6. Preprocessing Leakage: **PASS**
- *Risk:* Dataset-wide statistical scalers (means, standard deviations, min/max) computed before splitting.
- *Evidence:* Neither `StandardScaler` nor `MinMaxScaler` was applied globally. All structural and vocabulary mappings in `build_lo2_tcn_structured.py` rely on fixed dictionary lookups or deterministic character counts. Zero future statistical parameters leak into the validation/test folds (**PASS**).

#### 7. Label Leakage: **WARNING**
- *Risk:* Event-level labels contaminated by directory-level ground truth or explicit fault strings.
- *Evidence:*
  - Coarse labeling assigns $\text{label}=1$ to all events within a fault test directory, even if the individual request is an ordinary setup call.
  - Features 6, 7, and 8 in `lo2_tcn_structured` specifically target injected fault strings (`not_a_client_id`, `not_service_id`, `AAAAAA`). While extracted from URL text, they directly mirror the synthetic fault scripts. Classified as **WARNING**.

#### 8. Source Contamination: **PASS** (under Run-Level Split)
- *Risk:* Shared underlying process state, memory leaks, or runtime artifacts leaking across splits.
- *Evidence:* Runs are separate containerized or process executions. With run-level grouping, all execution artifacts from Run $X$ remain strictly confined to a single fold (**PASS**).
---

## 7. Candidate Independent Split Units

We evaluated five candidate units of independence:

| Candidate Split Unit | Preserves Independence? | Prevents Leakage? | Supports Both Classes in All Splits? | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **1. Sequence** (Random) | No | No (severe same-run, temporal, duplicate leakage) | Yes (artificially balanced) | **REJECTED (Scientifically Invalid)** |
| **2. Service** | No | No (cross-domain zero-shot problem, only 6 services) | Yes | **REJECTED (Changes Research Problem)** |
| **3. Test Type** (Fault Scenario) | Yes | Yes (holds out fault families) | **NO (Fatal Flaw: 0 Normal sequences in held-out splits)** | **REJECTED (Mathematically Infeasible)** |
| **4. Run + Test** (Compound) | No | No (same-run background contamination across splits) | Yes | **REJECTED (Cross-Test Run Leakage)** |
| **5. Run ID** (`run_id`) | **Yes** | **Yes (strict physical execution isolation)** | **Yes (all runs have Normal & Anomaly)** | **RECOMMENDED & ADOPTED** |

### Mathematical Infeasibility of Test-Type Splitting

A naive proposal might attempt to split by `test_type` to prevent same-test leakage. However, our audit revealed that:
$$\text{Normal Sequences} = \{s \in \mathcal{S} \mid s.\text{test\_type} == \text{"correct"}\} = 22,356$$
$$\text{Normal Sequences in remaining 53 test types} = 0$$

If `test_type` is the split unit, `correct` must be assigned to exactly one split (e.g. Training). As a result:
$$\text{Validation Normal} = 0, \quad \text{Test Normal} = 0$$
Binary classification metrics ($F_1$, ROC-AUC, PR-AUC, Balanced Accuracy) would be undefined or degenerate in validation and testing. Therefore, `test_type` **cannot** serve as the primary split unit.

**Conclusion:** **`run_id` is the ONLY valid, leakage-safe, and mathematically sound split unit for LightOAuth2Logs.**
---

## 8. Candidate Leakage-Safe Split Designs

Using `run_id` as the unit of assignment, we analyzed the existing split and candidate alternative designs across all 112 runs:

### Candidate Split Comparison Table

| Split Design | Split Role | Run Count | Normal Seqs | Anomaly Seqs | Total Seqs | Anomaly : Normal Ratio | Services | Test Types | Run Overlap |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Design 1: Existing `lo2_cv_split`**<br>*(5-Fold CV + Final Test)* | Dev Fold 1 | 18 | 3,538 | 200,193 | 203,731 | 56.6 : 1 | 6 | 54 | 0 |
| | Dev Fold 2 | 18 | 3,528 | 217,409 | 220,937 | 61.6 : 1 | 6 | 54 | 0 |
| | Dev Fold 3 | 18 | 3,522 | 210,866 | 214,388 | 59.9 : 1 | 6 | 54 | 0 |
| | Dev Fold 4 | 18 | 3,526 | 199,186 | 202,712 | 56.5 : 1 | 6 | 54 | 0 |
| | Dev Fold 5 | 18 | 3,522 | 191,754 | 195,276 | 54.4 : 1 | 6 | 54 | 0 |
| | **Final Test (Fold 0)** | **22** | **4,720** | **247,416** | **252,136** | **52.4 : 1** | **6** | **54** | **0** |
| | *Total* | *112* | *22,356* | *1,266,824* | *1,289,180* | *56.7 : 1* | *6* | *54* | *0* |
| **Design 2: 70 / 15 / 15 Split**<br>*(Greedy Balanced)* | Train (70%) | 78 | 16,399 | 886,735 | 903,134 | 54.1 : 1 | 6 | 54 | 0 |
| | Validation (15%) | 17 | 3,053 | 192,218 | 195,271 | 63.0 : 1 | 6 | 54 | 0 |
| | Final Test (15%) | 17 | 2,904 | 187,871 | 190,775 | 64.7 : 1 | 6 | 54 | 0 |
| **Design 3: 80 / 10 / 10 Split**<br>*(Greedy Balanced)* | Train (80%) | 90 | 17,636 | 1,019,408 | 1,037,044 | 57.8 : 1 | 6 | 54 | 0 |
| | Validation (10%) | 11 | 2,340 | 124,196 | 126,536 | 53.1 : 1 | 6 | 54 | 0 |
| | Final Test (10%) | 11 | 2,380 | 123,220 | 125,600 | 51.8 : 1 | 6 | 54 | 0 |

**Split Design Recommendation:** The existing `lo2_cv_split` artifact (**Design 1**) is rigorously constructed. It reserves **22 runs (19.64%)** for a locked comparative evaluation while partitioning the remaining 90 development runs into **5 balanced folds of exactly 18 runs each**, with nearly identical normal sequence counts ($pprox 3,526 \pm 7$) across all 5 folds. We recommend retaining Design 1.
---

## 9. Class Distribution Analysis

### Dataset-Wide Imbalance Breakdown

```
Total Sequences: 1,289,180
├── Normal Sequences (0):      22,356 (  1.734%) [Sole Source: "correct" test]
└── Anomalous Sequences (1): 1,266,824 ( 98.266%) [Sources: 53 fault injection tests]

Imbalance Ratio: 56.67 Anomalies per 1 Normal Instance
```

### Top 10 Fault Test Scenarios by Volume

| Test Scenario Name | Normal Sequences | Anomalous Sequences | Total Sequences | Share of Anomalies |
| :--- | :--- | :--- | :--- | :--- |
| `update_client_400_clientType` | 0 | 26,600 | 26,600 | 2.10% |
| `delete_client_404_no_client` | 0 | 26,523 | 26,523 | 2.09% |
| `get_token_page_400_no_page` | 0 | 26,267 | 26,267 | 2.07% |
| `update_password_404_user_not_found` | 0 | 26,236 | 26,236 | 2.07% |
| `update_service_404_service_id` | 0 | 25,837 | 25,837 | 2.04% |
| `invalid_code_challenge_method_pkce_400` | 0 | 25,556 | 25,556 | 2.02% |
| `access_token_illegal_grant_type_400` | 0 | 25,443 | 25,443 | 2.01% |
| `authorization_code_missing_response_type_400` | 0 | 25,287 | 25,287 | 2.00% |
| `register_user_400_no_password` | 0 | 25,265 | 25,265 | 1.99% |
| `get_user_page_400_no_page` | 0 | 25,162 | 25,162 | 1.99% |
| *All 53 Fault Scenarios Combined* | *0* | *1,266,824* | *1,266,824* | *100.00%* |
| `correct` *(Baseline Normal)* | **22,356** | **0** | **22,356** | — |

*Key Statistical Insight:* The 53 anomaly test scenarios are remarkably uniform in size, ranging from **20,977 to 26,600 sequences** each (mean $23,902.3 \pm 1,420$). Normal traffic accounts for roughly the same sequence volume as a single fault scenario ($pprox 22,356$), explaining the $56.7 : 1$ inversion.
---

## 10. Feature & Label Semantics Audit

We audited the feature definitions in `build_lo2_tcn_structured.py` and their numerical distributions in `lo2_tcn_structured`:

### Structured Feature Audit Matrix ($D=9$)

| Index | Feature Name | Data Type | Encoding / Formula | Range in Data | Status / Anomaly Discriminative Power | Leakage / Redundancy Finding |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **0** | `api_id` | Float / Int | Categorical ID from `API_VOCAB` (23 items) | $[0.0, 22.0]$ | Very Low (97.66% overlap with Normal) | Valid operational feature. |
| **1** | `service_id` | Float / Int | Categorical ID from `SERVICE_VOCAB` (6 items) | $[0.0, 5.0]$ | Zero across time (constant within sequence) | Valid operational feature. |
| **2** | `path_depth` | Float | Slash count: $\text{len}(p) - \text{len}(\text{replace}(p, "/", ""))$ | $[2.0, 3.0]$ | Very Low | Baseline structural feature. |
| **3** | `component_count` | Float | Identical formula to `path_depth` | $[2.0, 3.0]$ | Very Low | **100% REDUNDANT DUPLICATE** of Feature 2. Must be dropped. |
| **4** | `has_uuid` | Float | Regex: `r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-..."` | $[0.0, 0.0]$ | **ZERO (Dead Feature)** | **CONSTANT ZERO (0.0)** across 100% of data. Must be dropped. |
| **5** | `has_none` | Float | Binary indicator: `path.endswith("/none")` | $[0.0, 1.0]$ | High for specific tests, 0 elsewhere | Injected string artifact in 4 error tests. |
| **6** | `has_invalid_client_id` | Float | Binary indicator: `"not_a_client_id" in path` | $[0.0, 1.0]$ | High for 1 test, 0 elsewhere | Injected string artifact in 1 error test. |
| **7** | `has_invalid_service_id`| Float | Binary indicator: `"not_service_id" in path` | $[0.0, 1.0]$ | High for 1 test, 0 elsewhere | Injected string artifact in 1 error test. |
| **8** | `has_AAAAAA` | Float | Binary indicator: `"AAAAAA" in path` | $[0.0, 1.0]$ | High for 1 test, 0 elsewhere | Injected string artifact in 1 error test. |

### Diagnostic Evidence of Feature Ineffectiveness

In previous experiments recorded in `lo2_feature_diagnostic_fold1.json` and `lo2_structured_tcn_v2_fold1_results.json`:
- A Random Forest classifier trained on these 9 features achieved an ROC-AUC of **0.5162** and balanced accuracy of **0.5128**.
- A TCN model trained on these 9 features achieved an ROC-AUC of **0.5091** and balanced accuracy of **0.5000**, predicting nearly constant probabilities ($	ext{mean}=0.496, 	ext{std}=0.0039$).

### Root Cause of Classification Failure

1. **Dead Features:** Feature 4 is constant 0.0; Feature 3 is an identical clone of Feature 2. Effective dimensionality is 7, not 9.
2. **Single-Endpoint Saturation:** For `token` and `code` services (39.09% of all data), all 9 features are identically constant across normal and anomalous instances.
3. **Missing Telemetry:** The anomalous behavior in 97.66% of fault sequences occurs in HTTP status codes (e.g. 401 Unauthorized vs 200 OK) and exception traces, which are **completely omitted** from `lo2_tcn_structured`.
---

## 11. Artifact Integrity Checks

We conducted verification of the existing artifacts against reported values:

| Verification Target | Claimed / Expected Value | Verified Actual Value | Discrepancy Found? | Root Cause / Explanation |
| :--- | :--- | :--- | :--- | :--- |
| Sequence Count (`spark`) | ~1,289,180 | **1,289,180** | None | Exact match |
| Sequence Count (`csv`) | ~1,289,180 | **1,289,180** | None | Exact match |
| Sequence Count (`structured`) | ~1,289,180 | **1,289,180** | None | Exact match |
| Normal Sequence Count | ~22,356 | **22,356** | None | Exact match |
| Anomalous Sequence Count | ~1,266,824 | **1,266,824** | None | Exact match |
| Run Count in Raw Dirs | 100 in README | **115** total dirs | Yes (+15 runs) | Raw log capture was expanded beyond the original 100-run sample described in the README. |
| Complete Runs (54 tests) | Unspecified | **112** runs | None | 3 runs were incomplete (17, 40, 49 tests) and excluded. |
| Incomplete Runs Filtered | 3 runs | **3** runs | None | Excluded in `build_lo2_api_dataset.py` |
| Runs in `lo2_cv_split` | 112 runs | **112** runs | None | Exact match: 90 development + 22 final test runs |
| Sequence Key Duplicates | 0 | **0** | None | Zero key collisions across 1.289M rows |
| Missing / Null Values | 0 | **0** | None | Zero nulls across all Parquet columns |
| `has_uuid` Feature Variance | >0 (intended) | **0.0 (Constant Zero)** | **YES (Defect)** | Regex required start/end anchors on already-normalized paths. |
| `component_count` Variance | Independent | **Identical to `path_depth`** | **YES (Defect)** | Duplicate logic in `build_lo2_tcn_structured.py`. |
---

## 12. TCN vs LSTM Suitability Assessment

Can LightOAuth2Logs support a fair, rigorously matched computational comparison between **TCN** and **2-layer LSTM**?

### Architectural & Operational Parity Analysis

```
Matched Experimental Protocol:
- Tensor Dimensions:        (Batch Size B, Sequence Length L = 32, Features D = 7 or 9)
- Optimization Objective:   Binary Cross-Entropy / Focal Loss
- Batch Size & Epochs:      Identical (e.g. B = 256, 15 Epochs)
- Learning Rate Policy:     Identical Adam optimizer with matched schedule
- Parameter Capacity:       Controlled capacity (~120,000 - 150,000 trainable parameters)
- Hardware Environment:     Single-socket dedicated CPU execution (identical thread pinning)
- Profiling Dimensions:     Training Time / Epoch, Inference Latency / Batch, Peak RAM, FLOPs
```

### Detailed Evaluation Along Audit Dimensions

1. **Sequence Length Suitability ($L=32$):**
   - **TCN:** Highly suitable. Dilated causal 1D convolutions with dilations $d \in \{1, 2, 4, 8, 16\}$ and kernel size $k=3$ achieve an effective receptive field of $R = 1 + 2 \times (3 - 1) \times (1 + 2 + 4 + 8 + 16) = 125 > 32$, allowing full temporal integration without recurrence.
   - **LSTM:** Highly suitable. An unrolling depth of 32 steps is well within the typical vanishing-gradient horizon of LSTM cells and matches standard recurrent anomaly detection pipelines.
2. **Computational Scale & Memory Feasibility:**
   - The uncompressed dataset of 1,289,180 sequences requires ~1.5 GB of RAM, easily fitting in system memory.
   - Training over all 1.289M sequences on CPU would require prohibitive execution time (~8-12 hours per model).
   - However, because the normal class is limited to 22,356 sequences, applying **controlled training undersampling** (~14,000 normal + 14,000 anomaly = 28,000 training sequences per fold) reduces training runtime to **~3-5 minutes per epoch on CPU**, providing an ideal regime for precise timing and energy profiling.
3. **Fairness / Information Parity:**
   - Both models receive the identical tensor input $\mathbf{X} \in \mathbb{R}^{B \times 32 \times D}$.
   - Neither model receives future information or out-of-fold statistics.
   - The comparison tests the fundamental computational hypothesis: *Does TCN's parallelizable feedforward temporal convolution achieve superior latency/throughput over LSTM's sequential recurrence under matched parameter capacity?*

### Critical Scientific Caveat on Detection Performance

Because the secondary outcome of our broader study is anomaly detection performance (e.g. $F_1$, ROC-AUC), researchers must be cognizant that **on the existing `lo2_tcn_structured` features, both models will achieve near-chance detection performance ($	ext{AUC} \approx 0.51$)**.  
If the study requires non-trivial anomaly detection quality, richer event telemetry (status codes, exception flags) must be incorporated. If the study focuses strictly on computational efficiency under realistic microservice trace dimensions, the structural tensor workload is already sufficient.
---

## 13. Comparison with AnoMod Benchmark

To determine whether LO2 can serve as an independent second dataset for evaluating the computational efficiency hypothesis, we compare its structural properties with our prior **AnoMod** benchmark:

| Dimension | AnoMod Benchmark | LightOAuth2Logs (LO2) Benchmark | Impact on Research Comparison |
| :--- | :--- | :--- | :--- |
| **Domain & System** | Microservice service-mesh anomaly injection | LightOAuth2 OAuth2 security microservices | Independent second application domain |
| **Sequence Length ($L$)** | Fixed window (e.g. $L \approx 32$) | Fixed window ($L = 32$) | **Matched** sequence horizon |
| **Feature Representation** | Continuous telemetry metrics (CPU, RAM, latency, network) | Categorical API paths & structural counts ($D \in [7, 9]$) | Tests model efficiency across discrete vs continuous embeddings |
| **Class Distribution** | Conventional: Normal is majority (~90-99%), anomalies rare | **Inverted:** Normal is tiny minority (1.73%), anomalies dominate (98.27%) | Requires controlled training balancing in LO2 |
| **Dataset Scale** | Tens of thousands of sequences | **1,289,180** total sequences (~28k-37k balanced training folds) | Evaluates scaling under large trace volumes |
| **Unit of Independence** | Workload / Execution Trace | Execution Run (`run_id`, 112 runs) | **Matched** source-level grouping methodology |
| **Window Overlap** | Non-overlapping or fixed stride | Non-overlapping (stride = 32) | **Matched** leakage-free windowing |
| **Computational Hypothesis** | Evaluated TCN speedup over 2-layer LSTM on CPU | Evaluates whether TCN efficiency advantage replicates on LO2 | Directly addresses study generalization |

*Replication Assessment:* LO2 offers a viable, independent second workload. It shares the identical sequence length horizon ($L=32$) and source-level grouping semantics as AnoMod, while introducing a distinct microservice architecture and feature representation.
---

## 14. GO / CONDITIONAL GO / NO-GO Decision

### **Verdict: CONDITIONAL GO**

### Justification

1. **Why NOT a NO-GO:**
   - The provenance hierarchy is completely established and unbroken across all 1,289,180 sequences.
   - 112 complete independent runs exist with zero key collisions.
   - A leakage-safe split artifact (`lo2_cv_split`) is already constructed, verified, and free of run overlap.
   - The sequence length ($L=32$) and feature tensor shape are fully amenable to matched TCN and 2-layer LSTM implementations.
2. **Why NOT an Unconditional GO:**
   - Feature 4 is dead code (constant 0.0) and Feature 3 is 100% duplicate of Feature 2 in `lo2_tcn_structured`.
   - 39.09% of the dataset consists of identical single-endpoint repetitions with contradictory class labels.
   - Detection performance on structured features is degenerate (~0.51 AUC).
   - Training without explicit undersampling or class weighting will result in trivial majority-class collapse.
3. **Conditions Required Before Training May Begin:**
   - **Condition 1 (Feature Pruning):** Drop Feature 4 (`has_uuid`) and Feature 3 (`component_count`) from the tensor input, yielding an active feature dimension of $D=7$.
   - **Condition 2 (Scope Alignment):** Formally document that detection performance is near-chance on API paths alone, or re-extract rich status/exception telemetry across all 112 runs if detection quality must be demonstrated.
   - **Condition 3 (Training Balancing Protocol):** Adopt controlled training undersampling (1:1 normal-to-anomaly ratio, ~14,000 normal and 14,000 anomaly sequences per training fold) to ensure stable gradient updates and computational feasibility on CPU.
   - **Condition 4 (Split Adoption):** Officially lock `lo2_cv_split` as the mandated run-level cross-validation and evaluation protocol.
---

## 15. Recommended Next Experiment

In strict adherence to the task instructions, **no model training was performed, and no architecture was instantiated**.

### Proposed Next Task: **TASK 2 — LO2 Leakage-Safe Split & Protocol Design**

The next task should encompass:
1. **Protocol Specification:** Formalize the exact train/validation/test sampling pipeline using the locked `lo2_cv_split` partition.
2. **Input Tensor Standardization:** Define the exact $(B, 32, 7)$ tensor generator with pruned features and embedding layers.
3. **Undersampling & Batching Scheme:** Specify the deterministic balanced batching strategy for development folds.
4. **Matched Capacity Specification:** Calculate the exact TCN layer/filter parameters and 2-layer LSTM hidden state sizes that equate parameter counts (~120k-150k).
5. **CPU Benchmark Harness Design:** Specify the timing instrumentation (isolated thread execution, warm-up cycles, latency percentiles, throughput counters).

*Model training, model fitting, and benchmarking remain strictly deferred until Task 2 is finalized and approved.*

---

## 16. Limitations & Unknowns

1. **Coarse Directory Ground Truth:** All events in a fault test directory are assigned label 1, introducing label noise during test setup/teardown phases.
2. **Omission of `key` Service:** The `key` service was excluded from API sequence modeling because it generated no `ApiNormalisedPath` log lines. The benchmark monitors 6 of the 7 microservices.
3. **Incomplete Runs (3 runs):** Runs `1739430001`, `1739710801`, and `1740056401` were excluded due to incomplete test suites.
4. **Synthetic Test Workload:** All runs execute the identical 54 synthetic test scripts. While execution runs provide physical isolation, workload diversity across runs is driven by execution timing, concurrency, and thread scheduling rather than diverse user traffic.
5. **Inverted Class Distribution:** Unlike traditional anomaly detection benchmarks where anomalies represent <= 5% of instances, LO2 anomalies represent 98.27% of the raw data. Evaluation metrics must be reported using Balanced Accuracy, PR-AUC, and macro/per-class $F_1$.

---
*Report compiled and verified against local workspace artifacts.*  
*Companion machine-readable JSON:* `data/results/lightoauth2logs/task1_lo2_dataset_leakage_audit.json`  
*Source-level counts CSV:* `data/results/lightoauth2logs/task1_lo2_source_level_counts.csv`
