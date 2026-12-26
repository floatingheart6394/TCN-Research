# LO2 Leakage-Safe Split & Controlled Benchmark Protocol Design

**Study Title:** Computational Efficiency Comparison of Temporal Convolutional Networks (TCN) and 2-Layer LSTM for Anomaly Detection  
**Document:** TASK 2 — LO2 Leakage-Safe Split & Controlled Benchmark Protocol Design  
**Target Workload:** LightOAuth2Logs (LO2v2) Microservice Benchmark  
**Evaluation Target:** TCN vs 2-Layer LSTM Controlled Computational Benchmark  
**Protocol Revision:** Amended Protocol (Task 2A)  
**Date of Re-Lock:** October 8, 2026  
**Auditor / Protocol Designer:** Antigravity Autonomous Research & Verification Agent  
**Artifact Status:** LOCKED PROTOCOL DESIGN — ZERO MODELS TRAINED

---

## 1. Executive Summary

This document establishes the official, pre-registered, and leakage-safe experimental protocol for evaluating the computational efficiency of **Temporal Convolutional Networks (TCN)** versus **2-Layer Long Short-Term Memory (LSTM)** on the **LightOAuth2Logs (LO2v2)** microservice dataset.

Following the dataset and leakage audit completed in Task 1, which established that LO2 is viable under specific conditions (verdict: **CONDITIONAL GO**), Task 2 formalizes and locks every dimension of the benchmark protocol prior to any model instantiation or training. This amended revision incorporates the corrections mandated in Task 2A to ensure total precision in metric descriptions, threshold rules, and limitation disclosures.

### Key Protocol Decisions Locked in this Task

1. **Re-Verified Prerequisites (Zero Discrepancies):**
   - Exactly **112 complete run IDs** confirmed.
   - Run-level grouping via [`lo2_cv_split`](file:///d:/Reshma/light-oauth2-logs/lo2_cv_split) confirmed: **5 Development Folds (18 runs each, 90 total)** and **1 Locked Final Evaluation Partition (22 runs, 19.64%)** with strictly **zero run overlap**.
   - Sequence length $L=32$, non-overlapping stride 32, zero window overlap across streams.
   - Dataset scale: **1,289,180 total sequences** (22,356 Normal, 1,266,824 Anomalous; ratio $\approx 56.67 : 1$).
   - Composite key `(run_id, test_type, service, sequence_id)` confirmed unique across all 1.289M sequences with zero collisions.

2. **Feature Representation Locked to Option B ($D=7$):**
   - The two flawed features identified in Task 1—`component_count` (100% duplicate of `path_depth`) and `has_uuid` (identically constant 0.0)—are permanently dropped.
   - The operational feature dimension is locked at **$D = 7$** (`api_id`, `service_id`, `path_depth`, `has_none`, `has_invalid_client_id`, `has_invalid_service_id`, `has_AAAAAA`).
   - Sequence tensor shape is locked at $(B, 32, 7)$.

3. **Deterministic 1:1 Training Undersampling:**
   - Normal sequences in training folds ($pprox 14,100$ per fold) are 100% retained.
   - Anomaly sequences are sampled uniformly without replacement from the training anomaly pool to match the normal count, yielding a balanced training set of **$pprox 28,200$ sequences per fold**.
   - Deterministic seed schedule: `fold_seed = 42 + fold_id`. Identical training arrays are materialized for both TCN and LSTM.
   - **Validation and Locked Evaluation are NEVER class-balanced**: Validation retains the natural fold distribution ($pprox 200,000$ sequences), and the Locked Evaluation Partition retains its full natural volume (**252,136 sequences**).

4. **Near-Perfect Parameter Capacity Matching (< 0.02% Difference):**
   - **TCN Architecture:** 5 residual blocks (dilations 1, 2, 4, 8, 16), kernel size $K=3$, filters $F=68$, causal padding, LayerNorm, SpatialDropout(0.1), GlobalAveragePooling1D, Dense(1).  
     $$\text{Total Trainable Parameters} = \mathbf{141,373}$$
   - **2-Layer LSTM Architecture:** Layer 1 $\text{LSTM}(107, \text{return\_sequences=True})$, Layer 2 $\text{LSTM}(107, \text{return\_sequences=False})$, Dropout(0.1), Dense(1).  
     $$\text{Total Trainable Parameters} = \mathbf{141,348}$$
   - **Absolute Difference:** **25 parameters** ($0.0177\%$ mismatch), far below our pre-registered $1.0\%$ tolerance threshold.

5. **Locked Timing and Threshold Definitions:**
   - Total `model.fit` wall-clock time is locked as the primary training-time metric.
   - Per-epoch duration is designated strictly as **"epoch wall-clock time including validation overhead"** because validation occurs prior to `on_epoch_end`.
   - Threshold selection is locked to a single, deterministic macro-F1 rule on validation predictions.
   - Actual runtime will be measured during Task 3 using the locked timing protocol.

6. **Authorization Status:** **LOCKED PROTOCOL DESIGN — ZERO MODELS TRAINED**. Task 3 authorization is **CONDITIONAL GO / pending review of this amended protocol**.
---

## 2. Verified Task 1 Prerequisites

Before establishing protocol specifications, all 12 prerequisites identified in Task 1 were programmatically re-verified against the raw files, parquet directories, and metadata in [`d:\Reshma\light-oauth2-logs`](file:///d:/Reshma/light-oauth2-logs).

| # | Prerequisite Item | Task 1 Finding | Task 2 Independent Verification | Status | Evidence / Artifact Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | Complete Run Count | 112 runs | **112 runs** verified | **MATCH** | [`lo2_sequences_L32_spark`](file:///d:/Reshma/light-oauth2-logs/lo2_sequences_L32_spark), distinct `run_id` |
| **2** | `lo2_cv_split` Assignments | 112 rows (5 dev folds $\times 18$ + 1 eval $\times 22$) | **112 rows** (90 dev, 22 eval) | **MATCH** | [`lo2_cv_split`](file:///d:/Reshma/light-oauth2-logs/lo2_cv_split), parquet table read |
| **3** | Pairwise Fold Run Overlap | 0 shared runs | **0 shared runs** | **MATCH** | Exhaustive pairwise set intersection across all 6 partitions |
| **4** | Sequence Length | $L = 32$ | **$L = 32$** (all rows) | **MATCH** | Sequence paths length set is `{32}` |
| **5** | Sequence Stride | 32 (non-overlapping) | **32** (non-overlapping) | **MATCH** | Verified in [`spark_build_lo2_sequences.py`](file:///d:/Reshma/light-oauth2-logs/spark_build_lo2_sequences.py) |
| **6** | Boundary Crossing | No window crosses stream boundaries | **Zero boundary crossings** | **MATCH** | Buffer flush on `(run_id, test_type, service)` group transition |
| **7** | Raw Feature Count | 9 features | **9 features** per time step | **MATCH** | Parquet array dimension in [`lo2_tcn_structured`](file:///d:/Reshma/light-oauth2-logs/lo2_tcn_structured) |
| **8** | Feature 3 Redundancy | `component_count == path_depth` | **Max abs difference = 0.0** | **MATCH** | Verified across all sample fragments |
| **9** | Feature 4 Constant Zero | `has_uuid == 0.0` everywhere | **Max value = 0.0** | **MATCH** | Verified across all sample fragments |
| **10** | Dataset Class Counts | 22,356 Normal / 1,266,824 Anomaly | **22,356 Normal / 1,266,824 Anomaly** | **MATCH** | Verified in [`lo2_sequences_L32_spark`](file:///d:/Reshma/light-oauth2-logs/lo2_sequences_L32_spark) (Total: 1,289,180) |
| **11** | Source Traceability | Uniquely identifiable back to raw runs | **100% Traceable** | **MATCH** | Every sequence maps to run folder and service log |
| **12** | Sequence Key Collisions | 0 key collisions | **0 key collisions** | **MATCH** | Key `(run_id, test_type, service, sequence_id)` is strictly unique |

*Conclusion:* All prerequisites match the Task 1 findings with zero discrepancies.
---

## 3. Locked Split Protocol

### Independent Unit of Assignment: `run_id`

In accordance with Section 7 of the Task 1 Audit, the **Execution Run (`run_id`)** is locked as the sole independent unit of assignment.

```
Total Complete Runs: 112
├── Development Runs (Cross-Validation Pool):  90 Runs (80.36%)
│     ├── Fold 1: 18 Runs (Val: 203,731 seqs | Train: 833,313 seqs)
│     ├── Fold 2: 18 Runs (Val: 220,937 seqs | Train: 816,107 seqs)
│     ├── Fold 3: 18 Runs (Val: 214,388 seqs | Train: 822,656 seqs)
│     ├── Fold 4: 18 Runs (Val: 202,712 seqs | Train: 834,332 seqs)
│     └── Fold 5: 18 Runs (Val: 195,276 seqs | Train: 841,768 seqs)
└── Locked Comparative Evaluation Partition:   22 Runs (19.64%)
      └── Final Test (Fold 0): 252,136 seqs (4,720 Normal, 247,416 Anomaly)
```

### Partition Role Specifications

1. **Development Cross-Validation (Folds 1 to 5):**
   - For any fold $k \in \{1, 2, 3, 4, 5\}$:
     - **Validation Partition:** All sequences belonging to the 18 runs assigned to Fold $k$. Evaluated under natural class imbalance (no undersampling).
     - **Training Partition:** Sequences originating from the 72 runs belonging to the remaining 4 development folds $\{1, 2, 3, 4, 5\} \setminus \{k\}$. Subject to controlled 1:1 training undersampling.
2. **Locked Comparative Evaluation Partition (Fold 0, 22 Runs):**
   - Strictly sequestered during model development.
   - **Absolute Pre-Registration Rules:** The 22 evaluation runs must **NEVER** be accessed, inspected, or transformed for:
     - Feature selection or feature importance ranking
     - Training sampling ratio selection
     - Architecture search or filter/hidden unit sizing
     - Hyperparameter selection (learning rate, batch size, dropout)
     - Decision threshold tuning
     - Early stopping checks or checkpoint selection
   - **Evaluation Wording:** For each fold, the trained TCN model and trained LSTM model are each evaluated exactly once on the common locked evaluation partition. The locked evaluation data are not used for model selection, threshold selection, early stopping, or any other tuning.
   - Terminology: Formally designated as the **"Locked Comparative Evaluation Partition"**.
---

## 4. Feature Representation Decision

We evaluated three mutually exclusive candidate feature representation options:

### Candidate Feature Representation Comparison

| Evaluation Dimension | Option A: Original 9 Features | Option B: Pruned Operational Features ($D=7$) | Option C: Reconstructed Rich Telemetry |
| :--- | :--- | :--- | :--- |
| **Input Dimension ($D$)** | 9 | **7** | 24 to 35 |
| **Dead/Duplicate Features** | Retains duplicate Feature 3 and dead Feature 4 | **Eliminated (both dropped)** | None |
| **Information Content** | Weak anomaly signal | Weak anomaly signal (identical to Option A) | Moderate (contains status codes, exceptions) |
| **Leakage Risk** | Low | **Low** | High (risk of post-event logging artifacts) |
| **Reproducibility** | Immediate from [`lo2_tcn_structured`](file:///d:/Reshma/light-oauth2-logs/lo2_tcn_structured) | **Immediate via column indexing `[0,1,2,5,6,7,8]`** | Low (requires re-parsing 28.5 GB of raw logs) |
| **Computational Fairness** | Equal for TCN and LSTM | **Equal for TCN and LSTM** | Equal for TCN and LSTM |
| **Compatibility with Sequence Grid** | Native ($1,289,180 \times 32 \times 9$) | **Native ($1,289,180 \times 32 \times 7$)** | Requires complete re-segmentation |
| **Verdict** | REJECTED (Wasteful arithmetic) | **LOCKED & ADOPTED** | DEFERRED TO FUTURE STUDY |

### Locked Feature Specification (Option B, $D=7$)

Input sequence tensor dimension is permanently locked at:
$$\mathbf{X} \in \mathbb{R}^{B \times 32 \times 7}$$

The 7 features are extracted from [`lo2_tcn_structured`](file:///d:/Reshma/light-oauth2-logs/lo2_tcn_structured) by slicing columns `[0, 1, 2, 5, 6, 7, 8]` in the following exact ordering:

1. `api_id` (Index 0, Float/Int): Categorical identifier of normalized endpoint path from `API_VOCAB` (values $0$ to $22$, or $-1$ for unknown).
2. `service_id` (Index 1, Float/Int): Categorical identifier of the microservice handling the request from `SERVICE_VOCAB` (values $0$ to $5$). Constant across the 32 time steps within any sequence.
3. `path_depth` (Index 2, Float): Integer count of slash (`/`) delimiters in the endpoint URL.
4. `has_none` (Index 3, Float): Binary indicator ($1.0$ if endpoint ends with `"/none"`, else $0.0$).
5. `has_invalid_client_id` (Index 4, Float): Binary indicator ($1.0$ if endpoint contains `"not_a_client_id"`, else $0.0$).
6. `has_invalid_service_id` (Index 5, Float): Binary indicator ($1.0$ if endpoint contains `"not_service_id"`, else $0.0$).
7. `has_AAAAAA` (Index 6, Float): Binary indicator ($1.0$ if endpoint contains `"AAAAAA"`, else $0.0$).

*Excluded Columns:* Feature 3 (`component_count`) is omitted as an identical duplicate of Feature 2. Feature 4 (`has_uuid`) is omitted as an uninformative constant ($0.0$).
---

## 5. Test-Identity & Label-Proxy Audit

To prevent false claims of zero-shot fault generalization, we explicitly audited the semantic role of each retained feature:

| Feature Name | Primary Semantic Role | Audit Classification | Justification & Retention Protocol |
| :--- | :--- | :--- | :--- |
| `api_id` | Microservice route identification | **Operational Signal** | Standard routing telemetry. Essential for sequence modeling. Retained. |
| `service_id` | Architecture component routing | **Operational Signal** | Identifies generating container node. Essential for microservice topology. Retained. |
| `path_depth` | REST hierarchy complexity | **Operational Signal** | Structural property of HTTP request URL. Retained. |
| `has_none` | Query/path parameter defect | **Test-Identity Proxy** | Present in synthetic bad-request tests (`register_user_400_no_password`). Retained as an observable runtime token. |
| `has_invalid_client_id` | Synthetic client ID error | **Test-Identity Proxy** | Present in `authorization_code_invalid_client_id_404`. Retained as an observable runtime token. |
| `has_invalid_service_id`| Synthetic service ID error | **Test-Identity Proxy** | Present in `register_service_400_service_id`. Retained as an observable runtime token. |
| `has_AAAAAA` | Synthetic malformed token | **Test-Identity Proxy** | Present in `verification_failed_pkce_400`. Retained as an observable runtime token. |

### Protocol Caveat on Proxy Features

These four indicator features (`has_none`, `has_invalid_client_id`, `has_invalid_service_id`, `has_AAAAAA`) directly correlate with synthetic error injection strings. However, because they are extracted from the actual HTTP request line logged by Undertow at runtime—and not from post-event diagnostic headers or error logs—they represent valid runtime trace tokens. They are retained in the benchmark under the explicit pre-registered caveat that they reflect **in-distribution fault detection of known error patterns**, rather than generalized semantic anomaly discovery.
---

## 6. Training Sampling Protocol

### Evaluation of Candidate Training Strategies

Because LO2 exhibits an extreme inverted imbalance ($56.67 : 1$ anomaly-to-normal ratio), training on all 830k training sequences per fold would incur substantial compute dominated by redundant anomalous traffic. We evaluated four candidate balancing strategies:

| Strategy | Training Sequences / Fold | Feasibility on CPU | Risk of Majority Collapse | Equal Exposure for TCN & LSTM? | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. 1:1 Undersampling** | **$\approx 28,200$** | **High (manageable volume)** | **Zero (Balanced Gradients)** | **Yes (Identical sampled tensors)** | **LOCKED & ADOPTED** |
| **2. Fixed 5:1 Ratio** | $\approx 84,600$ | Moderate | Moderate | Yes | REJECTED (Higher compute, no efficiency gain) |
| **3. Full Class Weighting** | $\approx 830,000$ | Prohibitive (high compute) | High (Gradient instability) | Yes | REJECTED (Impractical computational burden) |
| **4. Combined Sample + Weight** | $\approx 56,400$ | Moderate | Low | Yes | REJECTED (Unnecessary hyperparameter complexity) |

### Formal 1:1 Training Undersampling Specification

1. **Normal Sequence Inclusion (100% Retained):**
   - In any development training fold, all available normal sequences from the 72 training runs are retained without dropping.
2. **Anomaly Sequence Sampling:**
   - An exact matching number $N_{\text{ano}} = N_{\text{norm}}$ of anomaly sequences are sampled uniformly without replacement from the available training anomaly pool.
3. **Deterministic Sampling Schedule:**
   - Master random seed: `SEED = 42`.
   - Per-fold random seed: `fold_seed = SEED + fold_id` (Fold 1: 43, Fold 2: 44, Fold 3: 45, Fold 4: 46, Fold 5: 47).
   - Sampling is performed **once per fold** prior to model training.
   - The selected sequence indices are saved to an immutable index array, ensuring that **both TCN and LSTM train on the exact same identical sequences in the exact same order**.

### Training Set Dimensions per Development Fold

| Fold Index | Training Runs | Available Normal | Available Anomaly | Sampled Normal | Sampled Anomaly | Total Balanced Training Sequences |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Fold 1** | 72 runs (Folds 2,3,4,5) | 14,098 | 819,215 | **14,098** | **14,098** | **28,196** |
| **Fold 2** | 72 runs (Folds 1,3,4,5) | 14,108 | 801,999 | **14,108** | **14,108** | **28,216** |
| **Fold 3** | 72 runs (Folds 1,2,4,5) | 14,114 | 808,542 | **14,114** | **14,114** | **28,228** |
| **Fold 4** | 72 runs (Folds 1,2,3,5) | 14,110 | 820,222 | **14,110** | **14,110** | **28,220** |
| **Fold 5** | 72 runs (Folds 1,2,3,4) | 14,114 | 827,654 | **14,114** | **14,114** | **28,228** |
---

## 7. Validation Protocol

Validation partitions evaluate intermediate generalization and govern checkpoint selection.

### Validation Specifications

1. **Natural Distribution Retained:**
   - Validation sets are **never class-balanced or undersampled**.
   - Preserves the realistic operational distribution ($pprox 1.7\%$ normal, $pprox 98.3\%$ anomaly).
2. **Validation Dataset Scale:**
   - Fold 1: 18 runs, 3,538 normal, 200,193 anomaly (**203,731 sequences total**).
   - Fold 2: 18 runs, 3,528 normal, 217,409 anomaly (**220,937 sequences total**).
   - Fold 3: 18 runs, 3,522 normal, 210,866 anomaly (**214,388 sequences total**).
   - Fold 4: 18 runs, 3,526 normal, 199,186 anomaly (**202,712 sequences total**).
   - Fold 5: 18 runs, 3,522 normal, 191,754 anomaly (**195,276 sequences total**).
3. **Validation Batch Size:** $B_{\text{val}} = 1024$ (vectorized batch evaluation on CPU).
4. **Checkpoint Criterion:** Monitored on validation loss (`val_loss`). Best weights restored at conclusion of fit.
5. **Locked Threshold Selection Rule:**
   $$\text{"Select the threshold that maximizes validation macro-F1, where macro-F1 is the unweighted mean of normal-class F1 and anomaly-class F1. Evaluate thresholds using a deterministic candidate set derived from the validation predictions. If multiple thresholds produce the same maximum macro-F1, select the threshold closest to 0.50. If still tied, select the smallest threshold."}$$
   This single, unambiguous rule governs threshold selection across all folds. No alternative criteria are permitted.
---

## 8. Locked Evaluation Protocol

The Locked Comparative Evaluation Partition serves as the final arbiter for computational efficiency and detection comparison.

### Locked Evaluation Specifications

1. **Partition Composition:**
   - Exactly **22 complete runs** (Fold 0 in `lo2_cv_split`).
   - Normal sequences: **4,720** ($1.872\%$).
   - Anomalous sequences: **247,416** ($98.128\%$).
   - Total evaluation volume: **252,136 sequences**.
2. **Natural Imbalance Retained:** Evaluated strictly under its natural distribution (zero undersampling).
3. **Execution Rules & Formal Wording:**
   $$\text{"For each fold, the trained TCN model and trained LSTM model are each evaluated exactly once on the common locked evaluation partition. The locked evaluation data are not used for model selection, threshold selection, early stopping, or any other tuning."}$$
   - Predictions are generated with batch size $B_{\text{eval}} = 1024$.
   - The decision threshold $\tau^*$ determined on the corresponding validation fold using the locked macro-F1 rule is applied without modification.
   - Evaluates whether computational efficiency profiles (latency, throughput) scale consistently on a large trace volume.
---

## 9. Matched TCN Architecture Specification

The TCN model is parameterized to match the capacity of the 2-layer LSTM while ensuring full temporal receptive field coverage for $L=32$.

```
TCN Model Architecture Diagram:
Input Tensor: (B, 32, 7)
  │
  ├── 1x1 Conv Projection: Conv1D(filters=68, kernel_size=1) -> (B, 32, 68)
  │
  ├── Residual Block 1: Dilation d = 1,  K = 3, Filters = 68, Causal, LayerNorm, SpatialDropout(0.1)
  ├── Residual Block 2: Dilation d = 2,  K = 3, Filters = 68, Causal, LayerNorm, SpatialDropout(0.1)
  ├── Residual Block 3: Dilation d = 4,  K = 3, Filters = 68, Causal, LayerNorm, SpatialDropout(0.1)
  ├── Residual Block 4: Dilation d = 8,  K = 3, Filters = 68, Causal, LayerNorm, SpatialDropout(0.1)
  └── Residual Block 5: Dilation d = 16, K = 3, Filters = 68, Causal, LayerNorm, SpatialDropout(0.1)
        │
        ├── GlobalAveragePooling1D -> (B, 68)
        └── Dense(1, activation='sigmoid') -> (B, 1) Output Probability
```

### Analytical TCN Parameter Breakdown

1. **Input Projection:**
   $$\text{Weights: } 1 \times 7 \times 68 = 476, \quad \text{Biases: } 68 \implies \mathbf{544\text{ parameters}}$$
2. **Residual Blocks ($N=5$ blocks with dilations $d \in \{1, 2, 4, 8, 16\}$):**
   In each block:
   - Conv1D (1): $3 \times 68 \times 68 = 13,872$ weights, 68 biases $\implies 13,940$ params
   - LayerNorm (1): 68 scale, 68 offset $\implies 136$ params
   - SpatialDropout1D(0.1): 0 params
   - Conv1D (2): $3 \times 68 \times 68 = 13,872$ weights, 68 biases $\implies 13,940$ params
   - LayerNorm (2): 68 scale, 68 offset $\implies 136$ params
   - Residual connection: Identity addition (input already has 68 filters) $\implies 0$ params
   - Total per block: $13,940 + 136 + 13,940 + 136 = 28,152$ params.
   - Across 5 blocks:
     $$5 \times 28,152 = \mathbf{140,760\text{ parameters}}$$
3. **Head / Output Layer:**
   - GlobalAveragePooling1D: 0 params
   - Dense Head: $68 \times 1 = 68$ weights, 1 bias $\implies \mathbf{69\text{ parameters}}$
4. **Total Trainable TCN Parameters:**
   $$544 + 140,760 + 69 = \mathbf{141,373\text{ parameters}}$$

*Receptive Field Verification:*
$$R = 1 + 2 \times (K - 1) \times \sum_{i=0}^{4} 2^i = 1 + 2 \times 2 \times (1 + 2 + 4 + 8 + 16) = 1 + 4 \times 31 = 125 > 32$$
The receptive field covers the entire 32-step sequence horizon nearly 4 times over.
---

## 10. Matched 2-Layer LSTM Architecture Specification

The 2-layer LSTM is designed with symmetric hidden states ($H_1 = H_2 = 107$) to mirror the capacity of the TCN.

```
LSTM Model Architecture Diagram:
Input Tensor: (B, 32, 7)
  │
  ├── LSTM Layer 1: Units = 107, return_sequences=True,  Dropout=0.1 -> (B, 32, 107)
  │
  ├── LSTM Layer 2: Units = 107, return_sequences=False, Dropout=0.1 -> (B, 107)
  │
  └── Dense Output Head: Dense(1, activation='sigmoid') -> (B, 1) Output Probability
```

### Analytical LSTM Parameter Breakdown

Standard Keras/TensorFlow LSTM parameter equation:
$$P_{\text{LSTM}} = 4 \times \text{units} \times (\text{input\_dim} + \text{units} + 1)$$

1. **Layer 1: $\text{LSTM}(H_1 = 107, \text{return\_sequences=True})$:**
   $$P_{\text{LSTM1}} = 4 \times 107 \times (7 + 107 + 1) = 428 \times 115 = \mathbf{49,220\text{ parameters}}$$
2. **Layer 2: $\text{LSTM}(H_2 = 107, \text{return\_sequences=False})$:**
   $$P_{\text{LSTM2}} = 4 \times 107 \times (107 + 107 + 1) = 428 \times 215 = \mathbf{92,020\text{ parameters}}$$
3. **Dense Output Head: $\text{Dense}(1, \text{activation='sigmoid'})$:**
   $$P_{\text{head}} = 107 \times 1 + 1 = \mathbf{108\text{ parameters}}$$
4. **Total Trainable LSTM Parameters:**
   $$49,220 + 92,020 + 108 = \mathbf{141,348\text{ parameters}}$$
---

## 11. Parameter Matching Calculation

### Capacity Parity Verification

| Architecture Component | Proposed TCN ($F=68, K=3, 5\text{ blocks}$) | Proposed 2-Layer LSTM ($H_1=107, H_2=107$) | Absolute Delta | Percentage Delta |
| :--- | :--- | :--- | :--- | :--- |
| **Input Feature Dim ($D$)** | 7 | 7 | 0 | 0.00% |
| **Sequence Horizon ($L$)** | 32 | 32 | 0 | 0.00% |
| **Input Stage Parameters** | 544 (1x1 Conv Projection) | 49,220 (Recurrent Layer 1) | — | — |
| **Core Sequence Processing** | 140,760 (5 Residual Blocks) | 92,020 (Recurrent Layer 2) | — | — |
| **Output Head Parameters** | 69 (Dense) | 108 (Dense) | 39 | — |
| **Total Trainable Parameters** | **141,373** | **141,348** | **25** | **0.0177%** |

$$\text{Parameter Difference (\%)} = \frac{|141,373 - 141,348|}{141,373} \times 100\% = \mathbf{0.017684\%}$$

*Tolerance Compliance:* The pre-registered tolerance threshold for parameter capacity matching is $< 1.0\%$. The achieved difference of **0.0177%** (a 25-parameter delta on a 141k-parameter model) represents virtually identical model capacity, ensuring rigorous fairness.
---

## 12. Training Protocol

Both architectures must be trained under strictly identical optimization conditions:

- **Framework:** TensorFlow 2.20.0 / Keras 3.10.0
- **Loss Function:** Binary Cross-Entropy (`tf.keras.losses.BinaryCrossentropy()`)
- **Optimizer:** Adam (`tf.keras.optimizers.Adam`)
  - Initial Learning Rate: $\eta = 1.0 \times 10^{-3}$
  - $\beta_1 = 0.9, \quad \beta_2 = 0.999, \quad \epsilon = 1.0 \times 10^{-7}$
  - Gradient Clipping: `clipnorm = 1.0`
- **Training Batch Size:** $B_{\text{train}} = 256$
- **Epoch Horizon:** Maximum 15 epochs
- **Early Stopping Callback:**
  - Monitored Metric: Validation Loss (`val_loss`)
  - Patience: 3 epochs
  - Mode: `min`
  - Restore Best Weights: `True`
- **Model Checkpointing:** Checkpoint saved on improvement of `val_loss`.
- **Deterministic Operations:**
  - Python hash seed fixed (`PYTHONHASHSEED=42`)
  - NumPy random seed fixed (`np.random.seed(42)`)
  - TensorFlow random seed fixed (`tf.random.set_seed(42)`)
  - TensorFlow deterministic ops enabled (`tf.config.experimental.enable_op_determinism()`)
---

## 13. Computational Timing Protocol

To prevent distortion from framework overheads or garbage collection, timing instrumentation is locked to high-resolution monotonic clocks:

### Timing Instrumentation Architecture

- **Clock Source:** `time.perf_counter_ns()` (nanosecond-resolution monotonic clock).
- **Callback Instrumentation:**
  ```python
  class BenchmarkTimingCallback(tf.keras.callbacks.Callback):
      def on_train_begin(self, logs=None):
          self.fit_start_ns = time.perf_counter_ns()
          self.epoch_times_ns = []

      def on_epoch_begin(self, epoch, logs=None):
          self.epoch_start_ns = time.perf_counter_ns()

      def on_epoch_end(self, epoch, logs=None):
          # Note: Validation runs prior to on_epoch_end in Keras,
          # therefore this duration includes validation overhead.
          elapsed = time.perf_counter_ns() - self.epoch_start_ns
          self.epoch_times_ns.append(elapsed)

      def on_train_end(self, logs=None):
          self.total_fit_ns = time.perf_counter_ns() - self.fit_start_ns
  ```

### Disentangled Metrics

1. **Total Fit Wall-Clock Time ($T_{\text{fit}}$):** Primary training-time metric measuring end-to-end duration of `model.fit()`.
2. **Epoch Wall-Clock Time Including Validation Overhead ($T_{\text{epoch}}$):** Arithmetic mean and median execution time across completed epochs, measured between `on_epoch_begin` and `on_epoch_end`.
3. **Time to Best Checkpoint ($T_{\text{best}}$):** Cumulative wall-clock time from `fit_start` to the conclusion of the epoch yielding the restored checkpoint.
4. **Peak Memory Consumption ($M_{\text{peak}}$):** Sampled via `psutil.Process().memory_info().rss / (1024 * 1024)` before and after training.
---

## 14. Inference Timing Protocol

Inference profiling evaluates steady-state model serving efficiency across realistic deployment workloads.

### Pre-Registered Inference Configurations

Benchmarked batch sizes:
$$B \in \{1, 16, 64\}$$

For each batch size $B$:
1. **Tensor Preparation:** Synthetic or sequestered evaluation tensor $\mathbf{X}_{B} \in \mathbb{R}^{B \times 32 \times 7}$ pre-allocated in RAM.
2. **Warm-up Iterations:** **10 consecutive batches** executed without timing to prime oneDNN CPU execution kernels and instruction caches.
3. **Timed Iterations:** **100 consecutive batches** timed individually using `time.perf_counter_ns()`.
4. **Calculated Metrics:**
   - Mean Latency per Batch (ms)
   - Median Latency per Batch (ms)
   - 95th Percentile Latency (p95, ms)
   - 99th Percentile Latency (p99, ms)
   - Single-Sample Latency (ms / sequence)
   - Inference Throughput (sequences / second)
   - Peak RSS Memory during inference (MB)
5. **Execution Device:** CPU-only. Thread count pinned strictly to physical cores (16 threads).
---

## 15. Hardware & Software Environment Gate

To guarantee reproducibility and prevent hardware throttle bias, every future execution run must verify and log the environment gate:

### Environment Gate Specifications

| Dimension | Mandatory Specification | Verified Workspace Value | Gate Verification Rule |
| :--- | :--- | :--- | :--- |
| **Operating System** | Windows 10 (AMD64) | Windows 10 Build 10.0.17763 | Must match OS family |
| **CPU Model** | Intel Core i9 / 13th-14th Gen Class | Intel64 Family 6 Model 183 Stepping 1 | Must log processor ID |
| **Physical CPU Cores** | 16 physical cores | 16 cores | Must match exactly (16) |
| **Logical Processors** | 24 logical threads | 24 threads | Must match exactly (24) |
| **Total System RAM** | $\ge 15.0\text{ GB}$ | 15.67 GB | Abort if $< 14.0\text{ GB}$ available |
| **Python Version** | Python 3.9.x (64-bit) | Python 3.9.10 | Must match major/minor |
| **TensorFlow Version** | TensorFlow 2.20.0 | 2.20.0 | Must match exact release |
| **Keras Version** | Keras 3.10.0 | 3.10.0 | Must match exact release |
| **NumPy Version** | NumPy 2.0.2 | 2.0.2 | Must match exact release |
| **oneDNN Acceleration**| Enabled (`TF_ENABLE_ONEDNN_OPTS=1`)| ON (verified) | Must be identical for both models |
| **TF Threading** | Pinned Intra-Op Threads = 16 | Pinned at startup | Must be configured identically |

*Gate Action:* If any library version, core count, or acceleration setting fails to match, the benchmark script must raise an environment error and **STOP immediately**.
---

## 16. Fairness Rules

To ensure scientific defensibility, the following fairness rules are strictly enforced:

```
Fairness Checklist (TCN vs 2-Layer LSTM):
[x] Identical Input Sequences: Exactly identical tensors (B, 32, 7)
[x] Identical Feature Ordering: Same 7 feature columns in same order
[x] Identical Training Samples: Same 1:1 sampled sequences per fold
[x] Identical Validation Sets: Same ~200k sequences per fold
[x] Identical Evaluation Set: Same 252,136 locked evaluation sequences
[x] Identical Batch Sizes: Train B=256, Eval B=1024, Inference B in {1, 16, 64}
[x] Identical Optimizer: Adam (lr=1e-3, clipnorm=1.0)
[x] Identical Stopping Rule: val_loss patience=3
[x] Identical Random Seed: SEED=42
[x] Identical Hardware: Same pinned CPU cores on same machine
[x] Matched Parameter Capacity: 141,373 vs 141,348 (< 0.02% difference)
```

No architecture-specific hyperparameter tuning, learning rate adjustments, or selective thresholding is permitted.
---

## 17. Constant-Sequence Handling

Task 1 revealed that **503,961 sequences (39.09% of all data)** consist of repeated single-endpoint calls (`/oauth2/token` and `/oauth2/code`), resulting in identical input tensors across normal and anomaly classes.

### Evaluated Handling Options

- **Option A (Retain All Sequences):** Keep all sequences as generated.
- **Option B (Filter Non-Informative Sequences):** Drop the constant single-endpoint streams.
- **Option C (Retain for Primary Benchmark + Descriptive Sensitivity Analysis):** Keep all sequences for the primary benchmark to reflect true workload trace volume, but run a post-hoc descriptive sensitivity breakdown isolating the non-constant services (`client`, `service`, `user`, `refresh-token`).

### Recommendation: **Option C**

1. **Primary Computational Benchmark:** Retains all sequences. In a microservice computational benchmark, the primary outcome is tensor execution latency, FLOPs, and throughput on real log volume. Excluding 39% of data would artificially reduce workload scale.
2. **Secondary Sensitivity Analysis:** The evaluation script will report metrics both overall and partitioned by microservice, isolating whether the constant tokens disproportionately impact anomaly classification.
---

## 18. Computational Scale Analysis

### Computational Sizing per Development Fold (Theoretical Estimates)

| Dimension | Metric / Calculation | Theoretical Estimate |
| :--- | :--- | :--- |
| **Training Set Size** | $N_{\text{train}}$ (1:1 sampled) | **28,196 to 28,228 sequences** |
| **Training Tensor Memory (Theoretical Estimate)** | $(N_{\text{train}}, 32, 7)$ Float32 | $28,200 \times 32 \times 7 \times 4\text{ bytes} \approx \mathbf{25.27\text{ MB}}$ |
| **Batches per Epoch** | $\lceil N_{\text{train}} / 256 \rceil$ | **111 batches / epoch** |
| **Maximum Gradient Steps** | $111 \times 15\text{ epochs}$ | **1,665 gradient updates / fold** |
| **Validation Set Size** | $N_{\text{val}}$ (Natural distribution) | **195,276 to 220,937 sequences** |
| **Validation Tensor Memory (Theoretical Estimate)** | $(N_{\text{val}}, 32, 7)$ Float32 | $\approx 200,000 \times 32 \times 7 \times 4\text{ bytes} \approx \mathbf{179.2\text{ MB}}$ |
| **Locked Evaluation Size** | $N_{\text{eval}}$ (22 runs) | **252,136 sequences** |
| **Locked Eval Tensor Memory (Theoretical Estimate)**| $(N_{\text{eval}}, 32, 7)$ Float32 | $252,136 \times 32 \times 7 \times 4\text{ bytes} \approx \mathbf{225.9\text{ MB}}$ |
| **Peak RAM per Model (Theoretical Estimate)** | Tensors + Weights + Gradients | $\mathbf{\approx 450\text{ MB}}$ (Theoretical estimate; system RAM is 15.67 GB) |

*Runtime Protocol Note:* **Actual runtime will be measured during Task 3 using the locked timing protocol.** No empirical training durations are claimed or assumed in this design-only protocol.
---

## 19. Primary and Secondary Metrics

In alignment with our study title, computational efficiency is the primary outcome, while anomaly detection quality is strictly secondary.

### Primary Computational Efficiency Metrics (Pre-Registered)

1. `total_fit_wall_time_sec`: Primary training-time metric measuring end-to-end wall-clock duration of `model.fit()` (seconds).
2. `mean_epoch_wall_clock_time_including_val_overhead_sec`: Arithmetic mean of per-epoch wall-clock duration including validation overhead (seconds).
3. `median_epoch_wall_clock_time_including_val_overhead_sec`: Median per-epoch wall-clock duration including validation overhead (seconds).
4. `time_to_best_checkpoint_sec`: Elapsed time from training start to the epoch yielding the best validation loss (seconds).
5. `executed_epochs`: Number of epochs completed before early stopping.
6. `inference_latency_mean_ms`: Mean inference duration per sequence (milliseconds / sample).
7. `inference_latency_median_ms`: Median inference duration per sequence (milliseconds / sample).
8. `inference_latency_p95_ms`: 95th percentile inference latency (milliseconds / sample).
9. `inference_latency_p99_ms`: 99th percentile inference latency (milliseconds / sample).
10. `throughput_samples_per_sec`: Processed sequences per second during steady-state inference.
11. `training_peak_rss_mb`: Peak resident set size memory during training (MB).
12. `inference_peak_rss_mb`: Peak resident set size memory during inference (MB).
13. `trainable_parameter_count`: Exact count of trainable weights ($141,373$ vs $141,348$).

### Secondary Detection Metrics

1. `roc_auc`: Area under the Receiver Operating Characteristic curve.
2. `pr_auc`: Area under the Precision-Recall curve.
3. `balanced_accuracy`: Arithmetic mean of sensitivity and specificity at tuned threshold $\tau^*$.
4. `f1_macro`: Macro-averaged F1 score across normal and anomaly classes at threshold $\tau^*$.
5. `normal_f1`: F1 score specifically for the minority normal class ($0$).
6. `anomaly_f1`: F1 score specifically for the dominant anomaly class ($1$).
7. `confusion_matrix`: Raw $2 \times 2$ counts of true positives, false positives, true negatives, and false negatives.
---

## 20. Pre-Registered Stop Conditions

The benchmark harness must abort immediately if any of the following conditions occur:

1. **Split Non-Reproducibility:** Run assignment deviates from [`lo2_cv_split`](file:///d:/Reshma/light-oauth2-logs/lo2_cv_split).
2. **Source Contamination:** Any run appears in both training and validation or evaluation.
3. **Tensor Shape Mismatch:** Input tensor shape deviates from $(B, 32, 7)$.
4. **Parameter Mismatch Violation:** The difference between TCN and LSTM parameters exceeds $0.5\%$ (our design achieves $0.0177\%$, well within limits).
5. **Sequestration Breach:** The Locked Comparative Evaluation Partition (Fold 0, 22 runs) is accessed during training, validation, or threshold tuning.
6. **Hardware Environment Gate Failure:** CPU core count, thread allocation, or core software versions deviate from Section 15.
7. **Clock Non-Monotonicity:** An elapsed time delta $\Delta t \le 0$ is detected from `time.perf_counter_ns()`.
8. **Sample Array Discrepancy:** TCN and LSTM receive differing training sequence arrays.
---

## 21. Final Locked Experimental Protocol

The complete locked experimental protocol is summarized below:

- **Workload:** LightOAuth2Logs v2 (`lo2_sequences_L32_spark`, 1,289,180 sequences).
- **Split Unit:** Execution Run (`run_id`).
- **Partitions:** 5 Development Folds (18 runs each, 90 total) + 1 Locked Comparative Evaluation Partition (22 runs).
- **Input Tensor:** $L=32, D=7$ (`api_id`, `service_id`, `path_depth`, `has_none`, `has_invalid_client_id`, `has_invalid_service_id`, `has_AAAAAA`).
- **Training Strategy:** 1:1 deterministic undersampling ($pprox 28,200$ sequences/fold), master seed 42.
- **Validation Strategy:** Natural imbalance ($pprox 200,000$ sequences/fold), early stopping patience 3 on `val_loss`.
- **Threshold Selection:** Maximizes validation macro-F1 (unweighted mean of normal F1 and anomaly F1), deterministic candidate evaluation, tie-breaker closest to 0.50, then smallest threshold.
- **Evaluation Strategy:** For each fold, the trained TCN model and trained LSTM model are each evaluated exactly once on the common locked evaluation partition (252,136 sequences). The locked evaluation data are not used for model selection, threshold selection, early stopping, or any other tuning.
- **Model Capacities:**
  - TCN: $F=68, K=3, 5\text{ blocks} \implies \mathbf{141,373\text{ parameters}}$.
  - 2-Layer LSTM: $H_1=107, H_2=107 \implies \mathbf{141,348\text{ parameters}}$.
  - Delta: **25 parameters (0.0177%)**.
- **Optimization:** Adam, learning rate $1\times 10^{-3}$, batch size 256, max epochs 15, binary cross-entropy.
- **Execution:** CPU-only, pinned to 16 physical cores, high-resolution `time.perf_counter_ns()` logging.
- **Primary Deliverable:** Comparative computational efficiency profile across 5 development folds and final locked evaluation.
---

## 22. Limitations

1. **Synthetic Workload:** All runs execute 54 synthetic test scripts. While physical run isolation is strict, test scenarios are fixed.
2. **Inverted Class Distribution:** Anomalies comprise $98.27\%$ of the data. Controlled training undersampling is required to maintain stable gradients.
3. **Structural Feature Signal:** The 7 API features provide limited discrimination between normal and anomalous endpoints for certain microservices (`token`, `code`). Detection quality will be near-chance on pure URL paths, reaffirming that detection metrics are strictly secondary.
4. **Categorical-ID Mapping Limitation:** Features `api_id` and `service_id` are numeric mapped identifiers rather than learned categorical embeddings.
   - Both TCN and LSTM receive exactly the same representation, preserving strict computational fairness.
   - However, numeric ID encoding may impose an artificial ordinal relationship between distinct discrete categories.
   - This is an explicit representation limitation of the benchmark and should not be interpreted as semantic ordering.
5. **Single-Socket CPU Benchmark:** Results reflect CPU execution on modern x86-64 architecture; GPU scaling characteristics are not profiled.
---

## 23. Decision: GO / CONDITIONAL GO / NO-GO FOR TASK 3

### **Final Status: LOCKED PROTOCOL DESIGN — ZERO MODELS TRAINED**

### Justification

The protocol corrections specified in Task 2A have been fully incorporated:
1. Epoch timing is precisely defined as **"epoch wall-clock time including validation overhead"**, with total `model.fit` wall-clock time as primary.
2. Threshold selection is locked to a single, unambiguous deterministic validation macro-F1 optimization rule with explicit tie-breaking.
3. All unsupported runtime claims have been removed; actual runtime will be measured during Task 3 using the locked timing protocol. Theoretical memory values are labeled as estimates.
4. Locked evaluation wording is updated to explicitly define exact per-fold evaluation rules on the sequestered partition.
5. The representation limitation regarding numeric categorical IDs (`api_id` and `service_id`) is explicitly documented.

**Task 3 authorization: CONDITIONAL GO / pending review of this amended protocol.**

---
*Protocol locked and verified against local workspace artifacts.*  
*Companion machine-readable JSON:* [`data/results/lightoauth2logs/task2_lo2_benchmark_protocol.json`](file:///d:/Reshma/light-oauth2-logs/data/results/lightoauth2logs/task2_lo2_benchmark_protocol.json)
