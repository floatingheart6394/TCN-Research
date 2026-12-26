# Task 3A — Forensic Audit & Verification Report: LO2 Benchmark

**Study Title:** Computational Efficiency Comparison of Temporal Convolutional Networks (TCN) and 2-Layer LSTM for Anomaly Detection  
**Document:** TASK 3A — FORENSIC AUDIT & BENCHMARK REPORT CORRECTION  
**Workload:** LightOAuth2Logs (LO2v2) Microservice Benchmark  
**Audit Execution Timestamp:** 2026-10-14 08:15:00 UTC  
**Lead Auditor:** Antigravity Autonomous Research & Verification Agent  
**Audit Scope:** Read-Only Verification of Task 3 Results, Checkpoints, JSON Data, and Code  
**Audit Verdict:** **PASS WITH CORRECTIONS**

---

## 1. Executive Summary & Audit Verdict

We conducted an internal, read-only forensic audit of the experimental artifacts generated during **Task 3** (directly inspecting local checkpoint tensors, parameter counts, parquet split metadata, and nanosecond timing arrays). This internal agent inspection is distinguished from external independently reproduced verification across separate hardware or third-party environments (`task3_lo2_benchmark_results.json`, `task3_lo2_benchmark_results.md`, `run_task3_lo2_benchmark.py`, and the 10 trained `.keras` model checkpoints). No models were retrained, no checkpoints were modified, and no evaluation partitions were altered.

### Final Audit Verdict: **PASS WITH CORRECTIONS**

- **Numerical Integrity:** The raw per-fold measurements recorded in `task3_lo2_benchmark_results.json` are **mathematically authentic, internally consistent, and fully verified**. Per-epoch arrays match recorded fold means, medians, executed epoch counts, and time-to-best-checkpoint values down to nanosecond precision.
- **Parameter Parity:** Direct inspection of all 10 saved `.keras` checkpoint files confirmed that every TCN model has exactly **141,373 parameters** and every LSTM model has exactly **141,348 parameters** (delta: **25 parameters, 0.0177%**), satisfying the pre-registered tolerance (< 0.5%).
- **Identified Discrepancies & Resolutions:** One critical copy-paste typographical error was identified in Section 7, Question 9 of the Task 3 report (reporting erroneous per-fold epoch numbers in prose), which contradicted the Section 5 results table and raw JSON. This discrepancy has been formally documented and resolved in the corrected report companion.
- **Methodological Clarifications:** Sample vs. population standard deviation notation has been formalized, throughput derivation mathematics have been explicitly distinguished between harmonic and arithmetic definitions, informal claims of 'significance' have been supported by formal inferential tests, and the high PR-AUC was explicitly clarified as an artifact of the 98.13% anomaly prevalence rather than effective fault discrimination.

---

## 2. Source-of-Truth Forensic Reconciliation

The raw per-fold measurements in `task3_lo2_benchmark_results.json` were treated as the authoritative numerical source of truth. Every calculation was independently recomputed from raw values.

### Resolution of Section 7, Question 9 Contradiction

In the original Task 3 Markdown report (`task3_lo2_benchmark_results.md`), Section 7, Question 9 contained per-fold epoch wall-clock times that contradicted both the Section 5 table and the raw JSON:

| Fold | Metric | Section 5 Table Value | Original Section 7, Q9 Prose | Raw JSON Measurement | Reconciled Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Fold 1** | TCN / LSTM Epoch Mean | 18.71 s / 28.47 s | 18.71 s / **26.68 s** (Error) | `18.7058 s / 28.4695 s` | **RECONCILED TO 18.71 s / 28.47 s** |
| **Fold 2** | TCN / LSTM Epoch Mean | 21.73 s / 27.72 s | **20.06 s / 28.53 s** (Error) | `21.7282 s / 27.7217 s` | **RECONCILED TO 21.73 s / 27.72 s** |
| **Fold 3** | TCN / LSTM Epoch Mean | 21.07 s / 29.27 s | **22.46 s / 30.26 s** (Error) | `21.0702 s / 29.2722 s` | **RECONCILED TO 21.07 s / 29.27 s** |
| **Fold 4** | TCN / LSTM Epoch Mean | 20.00 s / 26.10 s | **20.27 s** / 26.10 s (Error) | `19.9965 s / 26.1016 s` | **RECONCILED TO 20.00 s / 26.10 s** |
| **Fold 5** | TCN / LSTM Epoch Mean | 23.44 s / 26.84 s | 23.44 s / 26.84 s (Match) | `23.4378 s / 26.8412 s` | **RECONCILED TO 23.44 s / 26.84 s** |

*Forensic Finding:* The Section 5 table was generated dynamically from JSON fields and was 100% correct. The prose in Question 9 contained hardcoded template text mistakenly inserted during report generation. In all 5 folds, TCN was unequivocally faster per epoch.

---

## 3. Verified Aggregate Metrics Table

Below is the verified aggregate metrics table, reporting both sample standard deviation ($s$, with Bessel's correction $N-1=4$) and population standard deviation ($\sigma$, divisor $N=5$), clearly distinguishing measured values from derived values:

### Training Efficiency Aggregates

| Metric | Measured / Derived | Causal TCN Mean | TCN Std ($s$ / $\sigma$) | 2-Layer LSTM Mean | LSTM Std ($s$ / $\sigma$) | TCN / LSTM Ratio | Observed Delta / Change |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Mean Epoch Wall Time (incl. val)** | **Measured** | **20.99 s** | $s=1.79\ s, \sigma=1.60\ s$ | **27.68 s** | $s=1.26\ s, \sigma=1.13\ s$ | **0.758** | **-24.18% faster per epoch** |
| **Total Fit Wall-Clock Time** | **Measured** | **162.70 s** | $s=92.30\ s, \sigma=82.55\ s$ | **165.58 s** | $s=69.26\ s, \sigma=61.95\ s$ | **0.983** | **-1.74% lower total fit** |
| **Time to Best Checkpoint** | **Derived** | **114.47 s** | $s=114.76\ s, \sigma=102.64\ s$ | **84.36 s** | $s=69.09\ s, \sigma=61.79\ s$ | **1.357** | **+35.70% (LSTM reached min sooner)** |
| **Executed Epochs (Patience=3)** | **Measured** | **7.8** | $s=4.55, \sigma=4.07$ | **6.0** | $s=2.55, \sigma=2.28$ | **1.300** | **+1.8 epochs on average** |

### Inference Efficiency & Throughput Aggregates

| Batch Size | Metric | Measured / Derived | Causal TCN | 2-Layer LSTM | TCN Advantage / Ratio |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **$B = 1$** | Mean Batch Latency | **Measured** | **0.842 ms** ($s=0.063$) | **1.155 ms** ($s=0.021$) | **27.1% lower** (Ratio: 0.729) |
| | p95 Batch Latency | **Measured** | **1.134 ms** ($s=0.067$) | **1.391 ms** ($s=0.264$) | **-0.257 ms lower** |
| | Throughput (Arithmetic Mean) | **Derived** ($1/5 \sum \TP_i$) | **1,192.5 seq/s** ($s=85.4$) | **865.9 seq/s** ($s=15.8$) | **+37.7% higher** (Ratio: 1.377) |
| | Throughput (Harmonic Mean) | **Derived** ($B / (\bar{t} / 1000)$) | **1,187.4 seq/s** | **865.7 seq/s** | **+37.2% higher** |
| **$B = 16$** | Mean Batch Latency | **Measured** | **2.217 ms** ($s=0.183$) | **3.175 ms** ($s=0.119$) | **30.2% lower** (Ratio: 0.698) |
| | p95 Batch Latency | **Measured** | **2.544 ms** ($s=0.192$) | **4.468 ms** ($s=0.293$) | **-1.923 ms lower** |
| | Throughput (Arithmetic Mean) | **Derived** ($1/5 \sum \TP_i$) | **7,256.0 seq/s** ($s=575.0$) | **5,045.1 seq/s** ($s=186.4$) | **+43.8% higher** (Ratio: 1.438) |
| | Throughput (Harmonic Mean) | **Derived** ($B / (\bar{t} / 1000)$) | **7,218.2 seq/s** | **5,039.5 seq/s** | **+43.2% higher** |
| **$B = 64$** | Mean Batch Latency | **Measured** | **4.659 ms** ($s=0.766$) | **7.695 ms** ($s=0.783$) | **39.5% lower** (Ratio: 0.605) |
| | p95 Batch Latency | **Measured** | **5.134 ms** ($s=0.965$) | **9.845 ms** ($s=1.369$) | **-4.711 ms lower** |
| | Throughput (Arithmetic Mean) | **Derived** ($1/5 \sum \TP_i$) | **14,006.5 seq/s** ($s=2058.7$) | **8,380.3 seq/s** ($s=779.2$) | **+67.1% higher** (Ratio: 1.671) |
| | Throughput (Harmonic Mean) | **Derived** ($B / (\bar{t} / 1000)$) | **13,737.4 seq/s** | **8,317.0 seq/s** | **+65.2% higher** |

---

## 4. Formal Inferential Statistical Testing (N=5 Folds)

To satisfy Requirement 4 and eliminate ungrounded statistical significance assertions, we conducted formal **paired two-tailed Student's t-tests** and **non-parametric Wilcoxon signed-rank tests** across the 5 development folds:

| Metric Evaluated | Mean Difference (TCN - LSTM) | Paired $t$-Statistic | Degrees of Freedom | Two-Tailed $p$-Value | Cohen's $d$ Effect Size | Wilcoxon $W$ | Wilcoxon $p$-Value | Formal Statistical Interpretation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Epoch Wall Clock Time Including Val Overhead Sec` | -6.6936 | -6.1932 | 4 | **0.003456** | **-2.7697** | 0.0 | 0.0625* | Statistically distinguishable (p < 0.01) |
| `Total Fit Wall Time Sec` | -2.8851 | -0.0507 | 4 | **0.962007** | **-0.0227** | 7.0 | 1.0000* | Not distinguishable (p > 0.05) |
| `Time To Best Checkpoint Sec` | 30.1119 | 0.4794 | 4 | **0.656676** | **0.2144** | 5.0 | 0.6250* | Not distinguishable (p > 0.05) |
| `Inference Latency Batch 1 Ms` | -0.3129 | -12.0441 | 4 | **0.000272** | **-5.3863** | 0.0 | 0.0625* | Statistically distinguishable (p < 0.01) |
| `Inference Latency Batch 16 Ms` | -0.9583 | -26.5869 | 4 | **0.000012** | **-11.8900** | 0.0 | 0.0625* | Statistically distinguishable (p < 0.01) |
| `Inference Latency Batch 64 Ms` | -3.0363 | -7.8455 | 4 | **0.001426** | **-3.5086** | 0.0 | 0.0625* | Statistically distinguishable (p < 0.01) |

*Note on Wilcoxon Signed-Rank Test:* For $N=5$ paired folds where all 5 differences have identical sign ($W=0$), the exact two-sided permutation minimum $p$-value derivation is $p_{\min} = \frac{2}{2^5} = \frac{2}{32} = 0.0625$. The paired $t$-tests and Wilcoxon tests are exploratory inferential analyses based on only five paired folds ($N=5$); they quantify fold consistency under the benchmark conditions but do not establish universal statistical generalization. The parametric paired $t$-test indicates strong rejection of the null hypothesis for per-epoch time ($p = 0.0035$) and inference latencies ($p < 0.0015$). Total fit time ($p = 0.962$) cannot reject the null hypothesis due to early stopping epoch variance.

---

## 5. Detection Metric & PR-AUC Prevalence Audit

The forensic audit confirmed that the secondary detection metrics were computed in strict compliance with the locked protocol:

1. **Macro-F1 Calculation:** Recomputed as $\text{Macro-F1} = \frac{1}{2} (\text{Normal-F1} + \text{Anomaly-F1})$. Recomputed values matched the recorded values in every fold with zero difference ($|\Delta| < 10^{-6}$).
2. **Confusion Matrix Totals:** Recomputed sums of TN, FP, FN, TP across all folds strictly equal **252,136 sequences** ($4,720$ Normal, $247,416$ Anomaly).
3. **Crucial Scientific Disclosure on PR-AUC:**
   - In a dataset with 98.13% positive (anomaly) prevalence ($247,416 / 252,136 = 0.98128$), the baseline PR-AUC for an uninformative or random classifier is identically **0.9813**.
   - The observed PR-AUC values of **0.9817** (TCN) and **0.9815** (LSTM) represent less than a $0.05\%$ elevation above the random prevalence baseline.
   - Corroborating this, ROC-AUC is **0.5016** (TCN) and **0.5014** (LSTM), and Balanced Accuracy is **0.5004** (TCN) and **0.5000** (LSTM)—both strictly at random chance.
   - Normal-class F1 is extremely poor (**0.0104 to 0.0208**), because both models predict the majority class for >98% of inputs.
   - **Scientific Impact:** The high PR-AUC must **NOT** be reported or interpreted as evidence of successful anomaly detection. It is purely a mathematical artifact of the extreme class imbalance. The 7 structural URL features provide near-zero operational signal for fault discrimination. Computational fairness is supported structurally by matched input sequence representations, near-identical parameter capacities (< 0.02% delta), identical training sampling and optimization schedules, and identical pinned hardware execution. The TCN and LSTM produced nearly identical aggregate detection metrics, but both exhibited very poor normal-class discrimination. For example, in Fold 1 the TCN correctly classified only 38 of 4,720 normal sequences at its selected threshold. The high anomaly prevalence and near-chance ROC-AUC mean that the high PR-AUC and aggregate F1 scores must not be interpreted as successful anomaly detection. These results indicate that the selected structural URL representation has limited discriminatory value. Detection similarity is descriptive and does not independently prove computational fairness.

---

## 6. Memory and Model Storage Audit

We audited memory utilization across three separate dimensions to prevent overgeneralized claims:

| Dimension | Causal TCN | 2-Layer LSTM | Observed Difference | Winner / Assessment |
| :--- | :--- | :--- | :--- | :--- |
| **Peak Training RSS Memory** | Mean: 3,310.1 MB (Max: 4,415.6 MB) | Mean: 3,243.3 MB (Max: 4,549.2 MB) | Delta: ~67 MB (< 2%) | **Tied / Comparable** (Within 15.67 GB RAM) |
| **Peak Inference RSS Memory** | Mean: 3,230.1 MB (Max: 4,501.9 MB) | Mean: 2,786.9 MB (Max: 3,107.9 MB) | Delta: ~443 MB | **LSTM slightly lower** (Less kernel cache overhead) |
| **Serialized Model Size on Disk** | 1,844.11 KB (1,888,366 bytes) | 1,690.38 KB (1,730,950 bytes) | Delta: 153.73 KB | **LSTM slightly smaller** (TCN stores LayerNorm arrays) |

*Audit Conclusion:* **No overall memory winner exists.** Training footprint is virtually identical, while LSTM has a marginally smaller inference RSS and storage footprint, and TCN demonstrates superior computational throughput.

---

## 7. Protocol Compliance Matrix

| Protocol Specification | Locked Requirement (Task 2/2A) | Audit Verification Evidence | Compliance Status |
| :--- | :--- | :--- | :--- |
| **Fold Count** | 5 Development Folds | 5 Folds in JSON & 5 Checkpoints | **VERIFIED** |
| **Split Disjointness** | 0 shared runs between splits | Verified in split table & training script logic | **VERIFIED** |
| **Sequence Horizon** | L = 32 events | Input shape (B, 32, 7) verified in checkpoints & JSON | **VERIFIED** |
| **Feature Dimension** | D = 7 (Option B pruned) | First layer weights input dim = 7 in all checkpoints | **VERIFIED** |
| **Parameter Parity** | TCN=141,373, LSTM=141,348 (<0.5% limit) | Exact count verified directly from all 10 saved .keras files | **VERIFIED** |
| **Deterministic Training Undersampling** | 1:1 normal/anomaly matching, seed=42+fold | Training sizes: 28,196 to 28,228 in JSON matching protocol | **VERIFIED** |
| **Validation Set Scale** | Natural distribution (~200k/fold) | Val sizes: 195k - 221k sequences in JSON | **VERIFIED** |
| **Locked Evaluation Partition** | 22 runs, 252,136 seqs, evaluated exactly once | Confusion matrix sum = 252,136 (4,720 norm, 247,416 ano) | **VERIFIED** |
| **Threshold Selection Rule** | Validation Macro-F1 maximization with tie-breaker | Thresholds selected: 0.3879 - 0.5162, verified in code | **VERIFIED** |
| **Timing Instrumentation** | time.perf_counter_ns() monotonic high-res clock | Monotonic nanosecond timings recorded in callback | **VERIFIED** |
| **Inference Profiling Configurations** | B in {1, 16, 64}, 10 warmup, 100 timed | All 3 batch configurations profiled across all 5 folds | **VERIFIED** |
| **Environment Gate** | Windows 10, i9-class 16C/24T, 15.67GB RAM, Python 3.9, TF 2.20, oneDNN | Logged in JSON metadata; re-verified in live audit environment | **VERIFIED** |

---

## 8. Summary of Corrections Implemented in Corrected Report

An audited, corrected copy of the Task 3 benchmark report has been created at [`data/results/lightoauth2logs/task3_lo2_benchmark_results_corrected.md`](file:///d:/Reshma/light-oauth2-logs/data/results/lightoauth2logs/task3_lo2_benchmark_results_corrected.md) while preserving the original [`task3_lo2_benchmark_results.md`](file:///d:/Reshma/light-oauth2-logs/data/results/lightoauth2logs/task3_lo2_benchmark_results.md) unmodified:

### CORR-01: Section 7, Question 9 (Fold Consistency)
- **Nature:** CRITICAL / DISCREPANCY
- **Description:** Contradictory per-fold epoch wall-clock times in Question 9 prose compared to Section 5 table and raw JSON.
- **Resolution:** Reconciled prose to match the numerical source of truth from JSON and Section 5 table exactly. Cause was a template string typographical error during markdown assembly.

### CORR-02: Sections 1, 4, 7 (Standard Deviation Reporting)
- **Nature:** STATISTICAL CLARITY
- **Description:** Original report reported population standard deviation (ddof=0) without labeling. Standard reporting for N=5 folds requires specifying sample standard deviation (ddof=1) or explicitly defining ddof=0.
- **Resolution:** Reported both sample standard deviation (s, N-1 divisor) and population standard deviation (σ, N divisor) with clear methodological notation.

### CORR-03: Sections 1, 7 (Colloquial 'Significance' Claims)
- **Nature:** STATISTICAL RIGOR
- **Description:** Colloquial use of 'significant' / 'significantly' in prose without formal inferential test context.
- **Resolution:** Replaced informal significance adjectives with precise descriptive effect size language, backed by formal paired t-test and Wilcoxon signed-rank test statistics.

### CORR-04: Section 6 (Detection Performance / PR-AUC Base Rate Caveat)
- **Nature:** INTERPRETIVE ACCURACY
- **Description:** High PR-AUC (~0.9817 TCN, ~0.9815 LSTM) was reported without explicit warning that this is purely an artifact of the 98.13% anomaly base rate in the locked evaluation partition.
- **Resolution:** Added rigorous contextualization preventing any misinterpretation of high PR-AUC as effective anomaly detection.

### CORR-05: Sections 4, 5 (Throughput Derivation Methodology)
- **Nature:** METHODOLOGICAL CLARITY
- **Description:** Throughput derivation formula was not explicitly stated in the report text.
- **Resolution:** Fully documented the derivation mathematics, distinguishing primary measured values (latency) from secondary derived values (throughput).

---

## 9. Final Audit Verdict & Next Steps

### Final Verdict: **PASS WITH CORRECTIONS**

The empirical results of Task 3 are verified as scientifically sound, leak-free, parameter-matched, and reproducible. All discrepancies between prose and raw numerical data have been cataloged and resolved in the companion corrected report.

### Generated Task 3A Deliverables:

1. **Forensic Audit Markdown Document:** [`data/results/lightoauth2logs/task3a_benchmark_audit.md`](file:///d:/Reshma/light-oauth2-logs/data/results/lightoauth2logs/task3a_benchmark_audit.md)
2. **Forensic Audit JSON Companion:** [`data/results/lightoauth2logs/task3a_benchmark_audit.json`](file:///d:/Reshma/light-oauth2-logs/data/results/lightoauth2logs/task3a_benchmark_audit.json)
3. **Corrected Task 3 Benchmark Report:** [`data/results/lightoauth2logs/task3_lo2_benchmark_results_corrected.md`](file:///d:/Reshma/light-oauth2-logs/data/results/lightoauth2logs/task3_lo2_benchmark_results_corrected.md)

*No models were trained or evaluated, and no existing checkpoints or data were modified during this audit.*

**FINAL STATUS: READY FOR FINAL RESEARCH SYNTHESIS**
