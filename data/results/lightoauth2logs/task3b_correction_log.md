# Task 3B — Final Scientific Wording & Statistical Correction Log

**Study Title:** Computational Efficiency Comparison of Temporal Convolutional Networks (TCN) and 2-Layer LSTM for Anomaly Detection  
**Document:** TASK 3B — CONCISE CORRECTION LOG & FINAL READINESS DECLARATION  
**Workload:** LightOAuth2Logs (LO2v2) Microservice Benchmark  
**Timestamp:** 2026-10-14 08:35:00 UTC  
**Auditor / Lead Experimenter:** Antigravity Autonomous Research & Verification Agent  
**Final Status:** **READY FOR FINAL RESEARCH SYNTHESIS**

---

## 1. Executive Summary & Action Registry

Following the completion of the Task 3A forensic audit, Task 3B applied five targeted scientific wording and statistical corrections across the benchmark artifacts. No models were retrained, no checkpoints were modified, and all raw numerical measurements were preserved.

## 2. Itemized Task 3B Corrections

### TASK3B-01: Exact Wilcoxon Minimum p-value Derivation for N=5

- **Original Formulation:** p_min = (1/2)^4 = 0.0625
- **Corrected Formulation:** p_min = 2 / (2^5) = 2 / 32 = 0.0625
- **Scientific Rationale:** In a two-sided signed-rank test on N=5 paired observations, there are 2^5 = 32 equally likely sign assignments under the null hypothesis. The two extreme permutations (all signs negative or all signs positive) correspond to 2 out of 32 outcomes, yielding exact two-sided p_min = 2 / 32 = 0.0625. Preserved the reported p-value.
- **Affected Files:**
  - [`data/results/lightoauth2logs/task3a_benchmark_audit.md`](file:///D:/Reshma/light-oauth2-logs/data/results/lightoauth2logs/task3a_benchmark_audit.md)
  - [`data/results/lightoauth2logs/task3a_benchmark_audit.json`](file:///D:/Reshma/light-oauth2-logs/data/results/lightoauth2logs/task3a_benchmark_audit.json)
  - [`data/results/lightoauth2logs/task3_lo2_benchmark_results_final.md`](file:///D:/Reshma/light-oauth2-logs/data/results/lightoauth2logs/task3_lo2_benchmark_results_final.md)
  - [`data/results/lightoauth2logs/task3_lo2_benchmark_results_corrected.md`](file:///D:/Reshma/light-oauth2-logs/data/results/lightoauth2logs/task3_lo2_benchmark_results_corrected.md)

### TASK3B-02: Qualification of Inferential Tests as Exploratory (N=5 Folds)

- **Original Formulation:** Reported paired t-tests and Wilcoxon tests without explicitly framing their exploratory scope on small cross-validation sample size.
- **Corrected Formulation:** Explicitly qualified paired t-tests and Wilcoxon signed-rank tests as exploratory inferential analyses based on only five paired folds (N=5). Documented that while they characterize fold-to-fold consistency under the benchmark conditions, N=5 has bounded statistical power and does not establish universal statistical generalization.
- **Scientific Rationale:** Cross-validation folds share training data across iterations and violate strict independent-sampling assumptions; inferential tests on CV folds must be framed as exploratory descriptive indicators of fold consistency.
- **Affected Files:**
  - [`data/results/lightoauth2logs/task3_lo2_benchmark_results_final.md`](file:///D:/Reshma/light-oauth2-logs/data/results/lightoauth2logs/task3_lo2_benchmark_results_final.md)
  - [`data/results/lightoauth2logs/task3_lo2_benchmark_results_corrected.md`](file:///D:/Reshma/light-oauth2-logs/data/results/lightoauth2logs/task3_lo2_benchmark_results_corrected.md)
  - [`data/results/lightoauth2logs/task3a_benchmark_audit.md`](file:///D:/Reshma/light-oauth2-logs/data/results/lightoauth2logs/task3a_benchmark_audit.md)
  - [`data/results/lightoauth2logs/task3a_benchmark_audit.json`](file:///D:/Reshma/light-oauth2-logs/data/results/lightoauth2logs/task3a_benchmark_audit.json)

### TASK3B-03: Replaced Claims that Detection Performance 'Proves Computational Fairness'

- **Original Formulation:** 'Both TCN and LSTM are equivalently affected, proving computational fairness.' / 'Neither model displayed a detection advantage, preserving fairness.'
- **Corrected Formulation (Updated per Task 3C):** The TCN and LSTM produced nearly identical aggregate detection metrics, but both exhibited very poor normal-class discrimination. For example, in Fold 1 the TCN correctly classified only 38 of 4,720 normal sequences at its selected threshold. The high anomaly prevalence and near-chance ROC-AUC mean that the high PR-AUC and aggregate F1 scores must not be interpreted as successful anomaly detection. These results indicate that the selected structural URL representation has limited discriminatory value. Detection similarity is descriptive and does not independently prove computational fairness.
- **Scientific Rationale:** Experimental fairness is an experimental control property established by input, architectural, optimization, and hardware parity, not an empirical consequence of task performance.
- **Affected Files:**
  - [`data/results/lightoauth2logs/task3_lo2_benchmark_results_final.md`](file:///D:/Reshma/light-oauth2-logs/data/results/lightoauth2logs/task3_lo2_benchmark_results_final.md)
  - [`data/results/lightoauth2logs/task3_lo2_benchmark_results_corrected.md`](file:///D:/Reshma/light-oauth2-logs/data/results/lightoauth2logs/task3_lo2_benchmark_results_corrected.md)
  - [`data/results/lightoauth2logs/task3a_benchmark_audit.md`](file:///D:/Reshma/light-oauth2-logs/data/results/lightoauth2logs/task3a_benchmark_audit.md)

### TASK3B-04: Delineation of Internal Agent Audit from Independent Reproduction

- **Original Formulation:** Phrased audit verification in broad terms that could be confused with external multi-party reproduction.
- **Corrected Formulation:** Clearly distinguished verification documented by this internal agent forensic audit (direct inspection of local serialized checkpoints, parameter counts, parquet split metadata, and nanosecond clock arrays) from external independently reproduced verification across separate hardware or third-party labs.
- **Scientific Rationale:** Preserves strict factual accuracy regarding the provenance and boundary of the audit.
- **Affected Files:**
  - [`data/results/lightoauth2logs/task3a_benchmark_audit.md`](file:///D:/Reshma/light-oauth2-logs/data/results/lightoauth2logs/task3a_benchmark_audit.md)
  - [`data/results/lightoauth2logs/task3_lo2_benchmark_results_final.md`](file:///D:/Reshma/light-oauth2-logs/data/results/lightoauth2logs/task3_lo2_benchmark_results_final.md)
  - [`data/results/lightoauth2logs/task3_lo2_benchmark_results_corrected.md`](file:///D:/Reshma/light-oauth2-logs/data/results/lightoauth2logs/task3_lo2_benchmark_results_corrected.md)

### TASK3B-05: Preservation of All Numerical Measurements and Derived Rates

- **Original Formulation:** Verified all raw measurements and derived metrics.
- **Corrected Formulation:** Preserved 100% of measured values (fit times, epoch durations, inference latencies, peak RSS, parameter counts) and derived rates (throughputs, ratios, percentage deltas) without alteration.
- **Scientific Rationale:** Zero demonstrable arithmetic errors were found in raw JSON measurements; numerical integrity is fully intact.
- **Affected Files:**
  - [`data/results/lightoauth2logs/task3_lo2_benchmark_results.json`](file:///D:/Reshma/light-oauth2-logs/data/results/lightoauth2logs/task3_lo2_benchmark_results.json)
  - [`data/results/lightoauth2logs/task3_lo2_benchmark_results_final.md`](file:///D:/Reshma/light-oauth2-logs/data/results/lightoauth2logs/task3_lo2_benchmark_results_final.md)
  - [`data/results/lightoauth2logs/task3_lo2_benchmark_results_corrected.md`](file:///D:/Reshma/light-oauth2-logs/data/results/lightoauth2logs/task3_lo2_benchmark_results_corrected.md)

---

## 3. Preservation of Benchmark Measurements Summary

All measured and derived values remain fully verified and preserved from the raw JSON source of truth:

- **Causal TCN Trainable Parameters:** $141,373$

- **2-Layer LSTM Trainable Parameters:** $141,348$ (Delta: $25\text{ params}, 0.0177\%$)

- **Mean Epoch Wall-Clock Duration (incl. val):** TCN $20.99\text{ s}$ vs LSTM $27.68\text{ s}$ (Ratio: $0.758$, **-24.18% faster per epoch**)

- **Total Fit Wall-Clock Time:** TCN $162.70\text{ s}$ vs LSTM $165.58\text{ s}$ (Ratio: $0.983$, **-1.74%**)

- **Time to Best Checkpoint:** TCN $114.47\text{ s}$ vs LSTM $84.36\text{ s}$ (Ratio: $1.357$, LSTM reached minimum validation loss earlier)

- **Inference Latency ($B=1$):** TCN $0.842\text{ ms}$ vs LSTM $1.155\text{ ms}$ (**-27.09% latency**)

- **Inference Latency ($B=16$):** TCN $2.217\text{ ms}$ vs LSTM $3.175\text{ ms}$ (**-30.18% latency**)

- **Inference Latency ($B=64$):** TCN $4.659\text{ ms}$ vs LSTM $7.695\text{ ms}$ (**-39.46% latency**)

- **Inference Throughput ($B=1$):** TCN $1,192.5\text{ seq/s}$ vs LSTM $865.9\text{ seq/s}$ (**+37.71% throughput**)

- **Inference Throughput ($B=16$):** TCN $7,256.0\text{ seq/s}$ vs LSTM $5,045.1\text{ seq/s}$ (**+43.82% throughput**)

- **Inference Throughput ($B=64$):** TCN $14,006.5\text{ seq/s}$ vs LSTM $8,380.3\text{ seq/s}$ (**+67.14% throughput**)

- **Secondary Detection Quality:** Macro-$F_1$ $0.4998$ (TCN) vs $0.4997$ (LSTM); ROC-AUC $0.5016$ (TCN) vs $0.5014$ (LSTM); PR-AUC $0.9817$ (TCN) vs $0.9815$ (LSTM, baseline prevalence $98.13\%$)

---

## 4. Final Research Readiness Declaration

### Final Status: **READY FOR FINAL RESEARCH SYNTHESIS**

No unresolved material discrepancies remain in the numerical measurements, mathematical derivations, or prose reports. All artifacts comply with the pre-registered locked protocol and the requirements of Task 2, Task 2A, Task 3, Task 3A, and Task 3B.

---

## 5. Task 3C Addendum — Final Detection-Interpretation Correction

**Action:** Replaced any previous claim that similar detection metrics prove neither model degenerated into trivial majority-class prediction.

**Authoritative Interpretation Locked:**
> "The TCN and LSTM produced nearly identical aggregate detection metrics, but both exhibited very poor normal-class discrimination. For example, in Fold 1 the TCN correctly classified only 38 of 4,720 normal sequences at its selected threshold. The high anomaly prevalence and near-chance ROC-AUC mean that the high PR-AUC and aggregate F1 scores must not be interpreted as successful anomaly detection. These results indicate that the selected structural URL representation has limited discriminatory value. Detection similarity is descriptive and does not independently prove computational fairness."

- **Verification of Zero Alteration:** Zero retraining, zero inference reruns, zero raw measurement changes, zero threshold modifications, and zero checkpoint modifications occurred.
- **Status:** **APPLIED & VERIFIED**
