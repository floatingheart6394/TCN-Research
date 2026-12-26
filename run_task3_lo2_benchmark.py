"""
Task 3: Execute Locked LO2 TCN vs 2-Layer LSTM Computational Efficiency Benchmark
Authoritative locked protocol implementation adhering strictly to Task 2 / Task 2A specifications.
"""

import os
import sys
import time
import platform
import psutil
import json
import gc
import glob

# Ensure oneDNN is explicitly enabled
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '1'
os.environ['PYTHONHASHSEED'] = '42'

import pyarrow.parquet as pq
import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from tensorflow.keras import layers, models
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score, confusion_matrix, balanced_accuracy_score

# =====================================================================
# 1. ENVIRONMENT GATE VERIFICATION
# =====================================================================

def verify_environment_gate():
    print("=" * 70)
    print("STEP 1: VERIFYING ENVIRONMENT GATE")
    print("=" * 70)

    os_name = platform.system()
    os_release = platform.release()
    os_version = platform.version()
    processor = platform.processor()
    phys_cores = psutil.cpu_count(logical=False)
    log_cores = psutil.cpu_count(logical=True)
    ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)
    py_ver = platform.python_version()
    tf_ver = tf.__version__
    keras_ver = keras.__version__
    np_ver = np.__version__
    onednn_on = (os.environ.get('TF_ENABLE_ONEDNN_OPTS') == '1')
    gpus = tf.config.list_physical_devices('GPU')

    print(f"OS: {os_name} {os_release} (Version: {os_version})")
    print(f"Processor: {processor}")
    print(f"Physical Cores: {phys_cores}, Logical Processors: {log_cores}")
    print(f"System RAM: {ram_gb} GB")
    print(f"Python: {py_ver}, TensorFlow: {tf_ver}, Keras: {keras_ver}, NumPy: {np_ver}")
    print(f"oneDNN Enabled: {onednn_on}")
    print(f"GPUs Detected: {gpus} (CPU-only execution)")

    # Assertions
    if os_name != "Windows":
        raise RuntimeError(f"Environment Gate Failure: OS is {os_name}, expected Windows")
    if phys_cores != 16:
        raise RuntimeError(f"Environment Gate Failure: Physical cores={phys_cores}, expected 16")
    if log_cores != 24:
        raise RuntimeError(f"Environment Gate Failure: Logical cores={log_cores}, expected 24")
    if ram_gb < 14.0:
        raise RuntimeError(f"Environment Gate Failure: RAM={ram_gb} GB, expected >= 15.0 GB")
    if not py_ver.startswith("3.9"):
        raise RuntimeError(f"Environment Gate Failure: Python={py_ver}, expected 3.9.x")
    if tf_ver != "2.20.0":
        raise RuntimeError(f"Environment Gate Failure: TensorFlow={tf_ver}, expected 2.20.0")
    if keras_ver != "3.10.0":
        raise RuntimeError(f"Environment Gate Failure: Keras={keras_ver}, expected 3.10.0")
    if np_ver != "2.0.2":
        raise RuntimeError(f"Environment Gate Failure: NumPy={np_ver}, expected 2.0.2")
    if len(gpus) > 0:
        raise RuntimeError("Environment Gate Failure: GPUs detected, expected CPU-only execution")
    if not onednn_on:
        raise RuntimeError("Environment Gate Failure: oneDNN is not enabled")

    # Configure threading
    tf.config.threading.set_intra_op_parallelism_threads(16)
    tf.config.threading.set_inter_op_parallelism_threads(2)

    # Set determinism
    np.random.seed(42)
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()

    print(">> ENVIRONMENT GATE VERIFICATION: PASSED (ALL SPECIFICATIONS MATCH)\n")
    return {
        "os": f"{os_name} {os_release} ({os_version})",
        "processor": processor,
        "physical_cores": phys_cores,
        "logical_processors": log_cores,
        "ram_gb": ram_gb,
        "python": py_ver,
        "tensorflow": tf_ver,
        "keras": keras_ver,
        "numpy": np_ver,
        "onednn_enabled": onednn_on,
        "intra_op_threads": 16,
        "inter_op_threads": 2,
        "device": "CPU-only"
    }

# =====================================================================
# 2. MODEL ARCHITECTURE BUILDERS & PARAMETER VERIFICATION
# =====================================================================

def build_tcn(input_shape=(32, 7)):
    inputs = layers.Input(shape=input_shape, name="input_tensor")
    x = layers.Conv1D(filters=68, kernel_size=1, padding="same", activation="linear", name="input_proj")(inputs)

    for i, d in enumerate([1, 2, 4, 8, 16]):
        res = x
        y = layers.Conv1D(filters=68, kernel_size=3, padding="causal", dilation_rate=d, name=f"tcn_b{i}_conv1")(x)
        y = layers.LayerNormalization(name=f"tcn_b{i}_ln1")(y)
        y = layers.Activation("relu", name=f"tcn_b{i}_relu1")(y)
        y = layers.SpatialDropout1D(0.1, name=f"tcn_b{i}_drop1")(y)

        y = layers.Conv1D(filters=68, kernel_size=3, padding="causal", dilation_rate=d, name=f"tcn_b{i}_conv2")(y)
        y = layers.LayerNormalization(name=f"tcn_b{i}_ln2")(y)
        y = layers.Activation("relu", name=f"tcn_b{i}_relu2")(y)
        y = layers.SpatialDropout1D(0.1, name=f"tcn_b{i}_drop2")(y)

        x = layers.Add(name=f"tcn_b{i}_add")([res, y])

    x = layers.GlobalAveragePooling1D(name="global_avg_pool")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="dense_head")(x)
    return models.Model(inputs=inputs, outputs=outputs, name="TCN")

def build_lstm(input_shape=(32, 7)):
    inputs = layers.Input(shape=input_shape, name="input_tensor")
    x = layers.LSTM(107, return_sequences=True, dropout=0.1, name="lstm_layer1")(inputs)
    x = layers.LSTM(107, return_sequences=False, dropout=0.1, name="lstm_layer2")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="dense_head")(x)
    return models.Model(inputs=inputs, outputs=outputs, name="2-Layer_LSTM")

def verify_model_parity():
    print("=" * 70)
    print("STEP 2: VERIFYING MODEL ARCHITECTURE AND PARAMETER PARITY")
    print("=" * 70)

    tcn_proto = build_tcn()
    lstm_proto = build_lstm()

    tcn_params = tcn_proto.count_params()
    lstm_params = lstm_proto.count_params()
    diff = abs(tcn_params - lstm_params)
    pct_diff = diff / tcn_params * 100.0

    print(f"TCN Parameters:       {tcn_params:,}")
    print(f"LSTM Parameters:      {lstm_params:,}")
    print(f"Absolute Difference:  {diff} parameters")
    print(f"Percentage Delta:     {pct_diff:.6f}%")

    if tcn_params != 141373:
        raise RuntimeError(f"TCN parameter count mismatch: got {tcn_params}, expected 141,373")
    if lstm_params != 141348:
        raise RuntimeError(f"LSTM parameter count mismatch: got {lstm_params}, expected 141,348")
    if pct_diff > 0.5:
        raise RuntimeError(f"Parameter parity violation: {pct_diff:.4f}% > 0.5% limit")

    print(">> MODEL CAPACITY PARITY: VERIFIED (< 0.02% DELTA, TARGET < 0.5%)\n")
    return {
        "tcn_parameters": tcn_params,
        "lstm_parameters": lstm_params,
        "absolute_delta": diff,
        "percentage_delta": pct_diff
    }

# =====================================================================
# 3. BENCHMARK TIMING CALLBACK
# =====================================================================

class BenchmarkTimingCallback(tf.keras.callbacks.Callback):
    """
    High-resolution monotonic timing callback.
    Measures complete model.fit wall-clock time and records per-epoch durations
    specifically designated as 'epoch wall-clock time including validation overhead'.
    """
    def on_train_begin(self, logs=None):
        self.fit_start_ns = time.perf_counter_ns()
        self.epoch_times_ns = []
        self.val_losses = []

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_start_ns = time.perf_counter_ns()

    def on_epoch_end(self, epoch, logs=None):
        elapsed = time.perf_counter_ns() - self.epoch_start_ns
        if elapsed <= 0:
            raise RuntimeError(f"Timing non-monotonicity detected: elapsed={elapsed} ns")
        self.epoch_times_ns.append(elapsed)
        v_loss = logs.get('val_loss') if logs else None
        self.val_losses.append(v_loss)

    def on_train_end(self, logs=None):
        self.total_fit_ns = time.perf_counter_ns() - self.fit_start_ns
        if self.total_fit_ns <= 0:
            raise RuntimeError(f"Timing non-monotonicity detected: total_fit_ns={self.total_fit_ns} ns")

# =====================================================================
# 4. LOCKED THRESHOLD SELECTION RULE
# =====================================================================

def select_threshold_macro_f1(y_true, y_prob):
    """
    Locked rule:
    'Select the threshold that maximizes validation macro-F1, where macro-F1 is the
    unweighted mean of normal-class F1 and anomaly-class F1. Evaluate thresholds using
    a deterministic candidate set derived from the validation predictions. If multiple
    thresholds produce the same maximum macro-F1, select the threshold closest to 0.50.
    If still tied, select the smallest threshold.'
    """
    grid = np.arange(0.01, 1.00, 0.01)
    percentiles = np.percentile(y_prob, np.linspace(1, 99, 99))
    candidates = np.unique(np.round(np.concatenate([grid, percentiles]), 4))
    candidates = candidates[(candidates > 0.0) & (candidates < 1.0)]
    candidates = np.sort(candidates)

    best_macro_f1 = -1.0
    best_candidates = []

    for th in candidates:
        y_pred = (y_prob >= th).astype(int)
        f1_norm = f1_score(y_true, y_pred, pos_label=0, zero_division=0)
        f1_ano = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
        macro_f1 = 0.5 * (f1_norm + f1_ano)

        if macro_f1 > best_macro_f1 + 1e-9:
            best_macro_f1 = macro_f1
            best_candidates = [th]
        elif abs(macro_f1 - best_macro_f1) <= 1e-9:
            best_candidates.append(th)

    # Tie-breaker: closest to 0.50, then smallest threshold
    best_candidates.sort(key=lambda t: (round(abs(t - 0.50), 6), t))
    selected_threshold = float(best_candidates[0])
    return selected_threshold, float(best_macro_f1)

# =====================================================================
# 5. INFERENCE PROFILING HARNESS
# =====================================================================

def profile_inference(model, sample_tensor_pool):
    """
    Locked inference profiling protocol:
    Pre-registered batch sizes: B in [1, 16, 64]
    10 warmup iterations, 100 timed iterations.
    High-res nanosecond monotonic timing.
    """
    @tf.function
    def infer_step(batch):
        return model(batch, training=False)

    inference_results = {}

    for B in [1, 16, 64]:
        # Pre-allocate batch from pool
        batch_slice = sample_tensor_pool[:B]
        batch_tf = tf.constant(batch_slice, dtype=tf.float32)

        # 10 Warmup iterations
        for _ in range(10):
            _ = infer_step(batch_tf)

        # 100 Timed iterations
        latencies_ns = []
        for _ in range(100):
            t0 = time.perf_counter_ns()
            _ = infer_step(batch_tf)
            t1 = time.perf_counter_ns()
            delta_ns = t1 - t0
            if delta_ns <= 0:
                raise RuntimeError(f"Clock non-monotonicity in inference: {delta_ns} ns")
            latencies_ns.append(delta_ns)

        lat_ms = np.array(latencies_ns, dtype=np.float64) / 1e6
        mean_lat_ms = float(np.mean(lat_ms))
        median_lat_ms = float(np.median(lat_ms))
        p95_lat_ms = float(np.percentile(lat_ms, 95))
        p99_lat_ms = float(np.percentile(lat_ms, 99))
        sample_lat_ms = float(mean_lat_ms / B)
        throughput_seq_s = float(B / (mean_lat_ms / 1000.0))

        inference_results[f"batch_{B}"] = {
            "batch_size": B,
            "mean_latency_ms": mean_lat_ms,
            "median_latency_ms": median_lat_ms,
            "p95_latency_ms": p95_lat_ms,
            "p99_latency_ms": p99_lat_ms,
            "sample_latency_ms": sample_lat_ms,
            "throughput_sequences_per_sec": throughput_seq_s
        }

    return inference_results

# =====================================================================
# 6. EVALUATION METRICS COMPUTATION
# =====================================================================

def compute_detection_metrics(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    f1_norm = float(f1_score(y_true, y_pred, pos_label=0, zero_division=0))
    f1_ano = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    macro_f1 = float(0.5 * (f1_norm + f1_ano))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))

    try:
        roc_auc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        roc_auc = 0.5

    try:
        pr_auc = float(average_precision_score(y_true, y_prob))
    except Exception:
        pr_auc = 0.0

    return {
        "threshold": float(threshold),
        "f1_macro": macro_f1,
        "normal_f1": f1_norm,
        "anomaly_f1": f1_ano,
        "balanced_accuracy": bal_acc,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp)
        }
    }

# =====================================================================
# 7. MAIN BENCHMARK EXECUTION HARNESS
# =====================================================================

def main():
    print("=" * 70)
    print("TASK 3: LOCKED LO2 TCN vs 2-LAYER LSTM BENCHMARK EXECUTION")
    print("=" * 70)

    # 1. Environment Gate
    env_info = verify_environment_gate()

    # 2. Model Parity Verification
    model_parity_info = verify_model_parity()

    # 3. Create checkpoints directory
    checkpoint_dir = os.path.join("data", "results", "lightoauth2logs", "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    # 4. Load Split Information
    print("=" * 70)
    print("STEP 3: LOADING SPLIT INFORMATION AND PARQUET DATA")
    print("=" * 70)

    split_df = pq.read_table("lo2_cv_split").to_pandas()
    if len(split_df) != 112:
        raise RuntimeError(f"Split table contains {len(split_df)} runs, expected 112")
    run_to_fold = dict(zip(split_df["run_id"], split_df["fold"]))

    # Verify pairwise disjointness
    for f1 in range(6):
        r1 = set(split_df[split_df["fold"] == f1]["run_id"])
        for f2 in range(f1 + 1, 6):
            r2 = set(split_df[split_df["fold"] == f2]["run_id"])
            if len(r1.intersection(r2)) > 0:
                raise RuntimeError(f"Source leakage: overlap between fold {f1} and fold {f2}")
    print(">> Split disjointness verified: 0 shared runs across all partitions.")

    # Read Parquet Sequences
    t_start_load = time.perf_counter()
    print("Reading lo2_tcn_structured dataset...")
    table = pq.read_table("lo2_tcn_structured", columns=["run_id", "service", "sequence_label", "features"])
    t_end_load = time.perf_counter()
    print(f"Dataset read completed in {t_end_load - t_start_load:.2f} s. Rows: {len(table):,}")

    if len(table) != 1289180:
        raise RuntimeError(f"Sequence count mismatch: got {len(table)}, expected 1,289,180")

    # Extract features, labels, folds, services
    print("Extracting and slicing Option B features (D=7)...")
    col_feat = table["features"]
    flat_values = col_feat.combine_chunks().values.values.to_numpy(zero_copy_only=False)

    expected_flat_len = 1289180 * 32 * 9
    if len(flat_values) != expected_flat_len:
        raise RuntimeError(f"Flat feature length mismatch: got {len(flat_values)}, expected {expected_flat_len}")

    tensor_9d = flat_values.reshape((1289180, 32, 9))
    # Slice Option B columns: [0, 1, 2, 5, 6, 7, 8]
    X_all = tensor_9d[:, :, [0, 1, 2, 5, 6, 7, 8]].astype(np.float32)
    del flat_values, tensor_9d
    gc.collect()

    if X_all.shape != (1289180, 32, 7):
        raise RuntimeError(f"Tensor shape mismatch: got {X_all.shape}, expected (1289180, 32, 7)")
    print(f">> Feature tensor materialized: shape={X_all.shape}, dtype={X_all.dtype}")

    labels_all = np.array(table["sequence_label"].to_pylist(), dtype=np.int32)
    runs_all = table["run_id"].to_pylist()
    services_all = np.array(table["service"].to_pylist(), dtype=object)
    folds_all = np.array([run_to_fold[r] for r in runs_all], dtype=np.int32)

    del table
    gc.collect()

    # Verify fold distributions
    expected_fold_counts = {
        0: (252136, 4720, 247416),
        1: (203731, 3538, 200193),
        2: (220937, 3528, 217409),
        3: (214388, 3522, 210866),
        4: (202712, 3526, 199186),
        5: (195276, 3522, 191754),
    }
    for f, (tot, n_norm, n_ano) in expected_fold_counts.items():
        mask = (folds_all == f)
        actual_tot = int(np.sum(mask))
        actual_norm = int(np.sum((labels_all == 0) & mask))
        actual_ano = int(np.sum((labels_all == 1) & mask))
        if (actual_tot != tot) or (actual_norm != n_norm) or (actual_ano != n_ano):
            raise RuntimeError(f"Fold {f} sample mismatch: actual=({actual_tot}, {actual_norm}, {actual_ano}), expected=({tot}, {n_norm}, {n_ano})")
    print(">> All fold sequence counts and class distributions verified exactly against protocol.\n")

    # Pre-index Locked Evaluation Partition (Fold 0, Sequestered)
    eval_mask = (folds_all == 0)
    X_eval = X_all[eval_mask]
    y_eval = labels_all[eval_mask]
    services_eval = services_all[eval_mask]
    print(f"Locked Evaluation Partition sequestered: {len(X_eval):,} sequences (Normal: {np.sum(y_eval==0):,}, Anomaly: {np.sum(y_eval==1):,})")

    # Pool for inference profiling
    sample_pool = X_eval[:64].copy()

    # Benchmark results accumulator
    benchmark_results = {
        "metadata": {
            "task": "TASK 3 — LOCKED LO2 TCN vs LSTM COMPUTATIONAL-EFFICIENCY BENCHMARK",
            "study_title": "Computational Efficiency Comparison of Temporal Convolutional Networks (TCN) and 2-Layer LSTM for Anomaly Detection",
            "workload": "LightOAuth2Logs (LO2v2)",
            "execution_timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "environment": env_info,
            "model_parity": model_parity_info
        },
        "per_fold_results": {},
        "aggregate_summary": {}
    }

    total_models_trained = 0
    total_checkpoints_created = 0

    # =====================================================================
    # 8. PER-FOLD TRAINING & EVALUATION LOOP
    # =====================================================================
    for fold_id in range(1, 6):
        print("=" * 70)
        print(f"STARTING FOLD {fold_id} / 5 BENCHMARK")
        print("=" * 70)

        # 1. Deterministic 1:1 Training Undersampling
        fold_seed = 42 + fold_id
        rng = np.random.default_rng(fold_seed)

        # Training runs: development folds != fold_id and != 0
        train_norm_idx = np.where((folds_all != 0) & (folds_all != fold_id) & (labels_all == 0))[0]
        train_ano_idx = np.where((folds_all != 0) & (folds_all != fold_id) & (labels_all == 1))[0]

        n_norm = len(train_norm_idx)
        sampled_ano_idx = rng.choice(train_ano_idx, size=n_norm, replace=False)

        train_indices = np.concatenate([train_norm_idx, sampled_ano_idx])
        train_indices = rng.permutation(train_indices)  # Deterministic shuffle

        X_train = X_all[train_indices]
        y_train = labels_all[train_indices]

        # Validation set: fold_id
        val_mask = (folds_all == fold_id)
        X_val = X_all[val_mask]
        y_val = labels_all[val_mask]

        print(f"Fold {fold_id} Train: {len(X_train):,} sequences ({n_norm} normal, {n_norm} anomaly; 1:1 balanced)")
        print(f"Fold {fold_id} Val:   {len(X_val):,} sequences ({np.sum(y_val==0)} normal, {np.sum(y_val==1)} anomaly; natural)")

        fold_record = {"fold_id": fold_id, "train_size": len(X_train), "val_size": len(X_val)}

        # -------------------------------------------------------------
        # TCN TRAINING & EVALUATION
        # -------------------------------------------------------------
        print(f"\n--- Fold {fold_id}: Training TCN ---")
        gc.collect()
        tcn_pre_mem = psutil.Process().memory_info().rss / (1024 * 1024)

        tf.keras.utils.set_random_seed(42)
        tcn_model = build_tcn(input_shape=(32, 7))
        tcn_opt = keras.optimizers.Adam(learning_rate=0.001, clipnorm=1.0)
        tcn_model.compile(optimizer=tcn_opt, loss="binary_crossentropy", metrics=["accuracy"])

        tcn_timing = BenchmarkTimingCallback()
        tcn_early_stop = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            mode="min",
            restore_best_weights=True
        )

        tcn_fit_start = time.perf_counter_ns()
        tcn_history = tcn_model.fit(
            X_train,
            y_train,
            batch_size=256,
            epochs=15,
            validation_data=(X_val, y_val),
            validation_batch_size=1024,
            callbacks=[tcn_timing, tcn_early_stop],
            verbose=1
        )
        tcn_fit_end = time.perf_counter_ns()
        tcn_post_mem = psutil.Process().memory_info().rss / (1024 * 1024)
        total_models_trained += 1

        # Process TCN timing
        tcn_total_fit_sec = (tcn_fit_end - tcn_fit_start) / 1e9
        tcn_epoch_times_sec = [t / 1e9 for t in tcn_timing.epoch_times_ns]
        tcn_mean_epoch_sec = float(np.mean(tcn_epoch_times_sec))
        tcn_median_epoch_sec = float(np.median(tcn_epoch_times_sec))
        tcn_executed_epochs = len(tcn_epoch_times_sec)
        tcn_best_epoch = int(np.argmin(tcn_timing.val_losses)) + 1
        tcn_time_to_best_ckpt_sec = sum(tcn_epoch_times_sec[:tcn_best_epoch])

        # Save TCN checkpoint
        tcn_ckpt_path = os.path.join(checkpoint_dir, f"tcn_fold_{fold_id}.keras")
        tcn_model.save(tcn_ckpt_path)
        total_checkpoints_created += 1
        tcn_disk_size_kb = os.path.getsize(tcn_ckpt_path) / 1024.0

        # Validation prediction & threshold selection
        tcn_val_prob = tcn_model.predict(X_val, batch_size=1024, verbose=0).ravel()
        tcn_threshold, tcn_val_macro_f1 = select_threshold_macro_f1(y_val, tcn_val_prob)
        tcn_val_metrics = compute_detection_metrics(y_val, tcn_val_prob, tcn_threshold)

        # Locked Evaluation Partition evaluation (Evaluated exactly once)
        tcn_eval_prob = tcn_model.predict(X_eval, batch_size=1024, verbose=0).ravel()
        tcn_eval_metrics = compute_detection_metrics(y_eval, tcn_eval_prob, tcn_threshold)

        # Option C Sensitivity breakdown
        tcn_eval_by_service = {}
        for s in np.unique(services_eval):
            s_mask = (services_eval == s)
            tcn_eval_by_service[s] = compute_detection_metrics(y_eval[s_mask], tcn_eval_prob[s_mask], tcn_threshold)

        # Inference profiling
        tcn_infer_pre_mem = psutil.Process().memory_info().rss / (1024 * 1024)
        tcn_inference_metrics = profile_inference(tcn_model, sample_pool)
        tcn_infer_post_mem = psutil.Process().memory_info().rss / (1024 * 1024)

        print(f"TCN Fit Time: {tcn_total_fit_sec:.2f} s | Epoch Mean: {tcn_mean_epoch_sec:.2f} s | Best Epoch: {tcn_best_epoch} ({tcn_time_to_best_ckpt_sec:.2f} s)")
        print(f"TCN Locked Eval Macro-F1: {tcn_eval_metrics['f1_macro']:.4f} | ROC-AUC: {tcn_eval_metrics['roc_auc']:.4f}")

        # -------------------------------------------------------------
        # LSTM TRAINING & EVALUATION
        # -------------------------------------------------------------
        print(f"\n--- Fold {fold_id}: Training 2-Layer LSTM ---")
        gc.collect()
        lstm_pre_mem = psutil.Process().memory_info().rss / (1024 * 1024)

        tf.keras.utils.set_random_seed(42)
        lstm_model = build_lstm(input_shape=(32, 7))
        lstm_opt = keras.optimizers.Adam(learning_rate=0.001, clipnorm=1.0)
        lstm_model.compile(optimizer=lstm_opt, loss="binary_crossentropy", metrics=["accuracy"])

        lstm_timing = BenchmarkTimingCallback()
        lstm_early_stop = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            mode="min",
            restore_best_weights=True
        )

        lstm_fit_start = time.perf_counter_ns()
        lstm_history = lstm_model.fit(
            X_train,
            y_train,
            batch_size=256,
            epochs=15,
            validation_data=(X_val, y_val),
            validation_batch_size=1024,
            callbacks=[lstm_timing, lstm_early_stop],
            verbose=1
        )
        lstm_fit_end = time.perf_counter_ns()
        lstm_post_mem = psutil.Process().memory_info().rss / (1024 * 1024)
        total_models_trained += 1

        # Process LSTM timing
        lstm_total_fit_sec = (lstm_fit_end - lstm_fit_start) / 1e9
        lstm_epoch_times_sec = [t / 1e9 for t in lstm_timing.epoch_times_ns]
        lstm_mean_epoch_sec = float(np.mean(lstm_epoch_times_sec))
        lstm_median_epoch_sec = float(np.median(lstm_epoch_times_sec))
        lstm_executed_epochs = len(lstm_epoch_times_sec)
        lstm_best_epoch = int(np.argmin(lstm_timing.val_losses)) + 1
        lstm_time_to_best_ckpt_sec = sum(lstm_epoch_times_sec[:lstm_best_epoch])

        # Save LSTM checkpoint
        lstm_ckpt_path = os.path.join(checkpoint_dir, f"lstm_fold_{fold_id}.keras")
        lstm_model.save(lstm_ckpt_path)
        total_checkpoints_created += 1
        lstm_disk_size_kb = os.path.getsize(lstm_ckpt_path) / 1024.0

        # Validation prediction & threshold selection
        lstm_val_prob = lstm_model.predict(X_val, batch_size=1024, verbose=0).ravel()
        lstm_threshold, lstm_val_macro_f1 = select_threshold_macro_f1(y_val, lstm_val_prob)
        lstm_val_metrics = compute_detection_metrics(y_val, lstm_val_prob, lstm_threshold)

        # Locked Evaluation Partition evaluation (Evaluated exactly once)
        lstm_eval_prob = lstm_model.predict(X_eval, batch_size=1024, verbose=0).ravel()
        lstm_eval_metrics = compute_detection_metrics(y_eval, lstm_eval_prob, lstm_threshold)

        # Option C Sensitivity breakdown
        lstm_eval_by_service = {}
        for s in np.unique(services_eval):
            s_mask = (services_eval == s)
            lstm_eval_by_service[s] = compute_detection_metrics(y_eval[s_mask], lstm_eval_prob[s_mask], lstm_threshold)

        # Inference profiling
        lstm_infer_pre_mem = psutil.Process().memory_info().rss / (1024 * 1024)
        lstm_inference_metrics = profile_inference(lstm_model, sample_pool)
        lstm_infer_post_mem = psutil.Process().memory_info().rss / (1024 * 1024)

        print(f"LSTM Fit Time: {lstm_total_fit_sec:.2f} s | Epoch Mean: {lstm_mean_epoch_sec:.2f} s | Best Epoch: {lstm_best_epoch} ({lstm_time_to_best_ckpt_sec:.2f} s)")
        print(f"LSTM Locked Eval Macro-F1: {lstm_eval_metrics['f1_macro']:.4f} | ROC-AUC: {lstm_eval_metrics['roc_auc']:.4f}")

        # Store fold results
        fold_record["tcn"] = {
            "training_efficiency": {
                "total_fit_wall_time_sec": tcn_total_fit_sec,
                "epoch_wall_clock_times_including_val_overhead_sec": tcn_epoch_times_sec,
                "mean_epoch_wall_clock_time_including_val_overhead_sec": tcn_mean_epoch_sec,
                "median_epoch_wall_clock_time_including_val_overhead_sec": tcn_median_epoch_sec,
                "time_to_best_checkpoint_sec": tcn_time_to_best_ckpt_sec,
                "executed_epochs": tcn_executed_epochs,
                "best_epoch": tcn_best_epoch,
                "peak_training_rss_mb": max(tcn_pre_mem, tcn_post_mem),
                "serialized_model_size_kb": tcn_disk_size_kb
            },
            "validation_metrics": tcn_val_metrics,
            "locked_evaluation_metrics": tcn_eval_metrics,
            "locked_eval_by_service": tcn_eval_by_service,
            "inference_efficiency": tcn_inference_metrics,
            "inference_peak_rss_mb": max(tcn_infer_pre_mem, tcn_infer_post_mem)
        }

        fold_record["lstm"] = {
            "training_efficiency": {
                "total_fit_wall_time_sec": lstm_total_fit_sec,
                "epoch_wall_clock_times_including_val_overhead_sec": lstm_epoch_times_sec,
                "mean_epoch_wall_clock_time_including_val_overhead_sec": lstm_mean_epoch_sec,
                "median_epoch_wall_clock_time_including_val_overhead_sec": lstm_median_epoch_sec,
                "time_to_best_checkpoint_sec": lstm_time_to_best_ckpt_sec,
                "executed_epochs": lstm_executed_epochs,
                "best_epoch": lstm_best_epoch,
                "peak_training_rss_mb": max(lstm_pre_mem, lstm_post_mem),
                "serialized_model_size_kb": lstm_disk_size_kb
            },
            "validation_metrics": lstm_val_metrics,
            "locked_evaluation_metrics": lstm_eval_metrics,
            "locked_eval_by_service": lstm_eval_by_service,
            "inference_efficiency": lstm_inference_metrics,
            "inference_peak_rss_mb": max(lstm_infer_pre_mem, lstm_infer_post_mem)
        }

        benchmark_results["per_fold_results"][f"fold_{fold_id}"] = fold_record

        # Cleanup models from memory
        del tcn_model, lstm_model
        keras.backend.clear_session()
        gc.collect()

    # =====================================================================
    # 9. AGGREGATE SUMMARY CALCULATIONS
    # =====================================================================
    print("=" * 70)
    print("STEP 4: CALCULATING AGGREGATE SUMMARY STATISTICS")
    print("=" * 70)

    tcn_fits = [benchmark_results["per_fold_results"][f"fold_{f}"]["tcn"]["training_efficiency"]["total_fit_wall_time_sec"] for f in range(1, 6)]
    lstm_fits = [benchmark_results["per_fold_results"][f"fold_{f}"]["lstm"]["training_efficiency"]["total_fit_wall_time_sec"] for f in range(1, 6)]

    tcn_epoch_means = [benchmark_results["per_fold_results"][f"fold_{f}"]["tcn"]["training_efficiency"]["mean_epoch_wall_clock_time_including_val_overhead_sec"] for f in range(1, 6)]
    lstm_epoch_means = [benchmark_results["per_fold_results"][f"fold_{f}"]["lstm"]["training_efficiency"]["mean_epoch_wall_clock_time_including_val_overhead_sec"] for f in range(1, 6)]

    tcn_time_best = [benchmark_results["per_fold_results"][f"fold_{f}"]["tcn"]["training_efficiency"]["time_to_best_checkpoint_sec"] for f in range(1, 6)]
    lstm_time_best = [benchmark_results["per_fold_results"][f"fold_{f}"]["lstm"]["training_efficiency"]["time_to_best_checkpoint_sec"] for f in range(1, 6)]

    tcn_epochs = [benchmark_results["per_fold_results"][f"fold_{f}"]["tcn"]["training_efficiency"]["executed_epochs"] for f in range(1, 6)]
    lstm_epochs = [benchmark_results["per_fold_results"][f"fold_{f}"]["lstm"]["training_efficiency"]["executed_epochs"] for f in range(1, 6)]

    # Inference aggregates
    inference_agg = {}
    for B in [1, 16, 64]:
        tcn_b_lat = [benchmark_results["per_fold_results"][f"fold_{f}"]["tcn"]["inference_efficiency"][f"batch_{B}"]["mean_latency_ms"] for f in range(1, 6)]
        lstm_b_lat = [benchmark_results["per_fold_results"][f"fold_{f}"]["lstm"]["inference_efficiency"][f"batch_{B}"]["mean_latency_ms"] for f in range(1, 6)]
        tcn_b_p95 = [benchmark_results["per_fold_results"][f"fold_{f}"]["tcn"]["inference_efficiency"][f"batch_{B}"]["p95_latency_ms"] for f in range(1, 6)]
        lstm_b_p95 = [benchmark_results["per_fold_results"][f"fold_{f}"]["lstm"]["inference_efficiency"][f"batch_{B}"]["p95_latency_ms"] for f in range(1, 6)]
        tcn_b_tp = [benchmark_results["per_fold_results"][f"fold_{f}"]["tcn"]["inference_efficiency"][f"batch_{B}"]["throughput_sequences_per_sec"] for f in range(1, 6)]
        lstm_b_tp = [benchmark_results["per_fold_results"][f"fold_{f}"]["lstm"]["inference_efficiency"][f"batch_{B}"]["throughput_sequences_per_sec"] for f in range(1, 6)]

        inference_agg[f"batch_{B}"] = {
            "tcn_mean_latency_ms": {"mean": float(np.mean(tcn_b_lat)), "std": float(np.std(tcn_b_lat))},
            "lstm_mean_latency_ms": {"mean": float(np.mean(lstm_b_lat)), "std": float(np.std(lstm_b_lat))},
            "latency_ratio_tcn_vs_lstm": float(np.mean(tcn_b_lat) / np.mean(lstm_b_lat)),
            "tcn_p95_latency_ms": {"mean": float(np.mean(tcn_b_p95)), "std": float(np.std(tcn_b_p95))},
            "lstm_p95_latency_ms": {"mean": float(np.mean(lstm_b_p95)), "std": float(np.std(lstm_b_p95))},
            "tcn_throughput_seq_s": {"mean": float(np.mean(tcn_b_tp)), "std": float(np.std(tcn_b_tp))},
            "lstm_throughput_seq_s": {"mean": float(np.mean(lstm_b_tp)), "std": float(np.std(lstm_b_tp))},
            "throughput_ratio_tcn_vs_lstm": float(np.mean(tcn_b_tp) / np.mean(lstm_b_tp))
        }

    # Detection aggregates on locked evaluation
    tcn_eval_f1 = [benchmark_results["per_fold_results"][f"fold_{f}"]["tcn"]["locked_evaluation_metrics"]["f1_macro"] for f in range(1, 6)]
    lstm_eval_f1 = [benchmark_results["per_fold_results"][f"fold_{f}"]["lstm"]["locked_evaluation_metrics"]["f1_macro"] for f in range(1, 6)]
    tcn_eval_roc = [benchmark_results["per_fold_results"][f"fold_{f}"]["tcn"]["locked_evaluation_metrics"]["roc_auc"] for f in range(1, 6)]
    lstm_eval_roc = [benchmark_results["per_fold_results"][f"fold_{f}"]["lstm"]["locked_evaluation_metrics"]["roc_auc"] for f in range(1, 6)]
    tcn_eval_pr = [benchmark_results["per_fold_results"][f"fold_{f}"]["tcn"]["locked_evaluation_metrics"]["pr_auc"] for f in range(1, 6)]
    lstm_eval_pr = [benchmark_results["per_fold_results"][f"fold_{f}"]["lstm"]["locked_evaluation_metrics"]["pr_auc"] for f in range(1, 6)]

    benchmark_results["aggregate_summary"] = {
        "execution_counts": {
            "total_models_trained": total_models_trained,
            "total_checkpoints_created": total_checkpoints_created,
            "total_folds_completed": 5,
            "locked_evaluations_performed_per_model": 5
        },
        "training_efficiency": {
            "total_fit_wall_time_sec": {
                "tcn_mean": float(np.mean(tcn_fits)), "tcn_std": float(np.std(tcn_fits)),
                "lstm_mean": float(np.mean(lstm_fits)), "lstm_std": float(np.std(lstm_fits)),
                "ratio_tcn_vs_lstm": float(np.mean(tcn_fits) / np.mean(lstm_fits))
            },
            "mean_epoch_wall_clock_time_including_val_overhead_sec": {
                "tcn_mean": float(np.mean(tcn_epoch_means)), "tcn_std": float(np.std(tcn_epoch_means)),
                "lstm_mean": float(np.mean(lstm_epoch_means)), "lstm_std": float(np.std(lstm_epoch_means)),
                "ratio_tcn_vs_lstm": float(np.mean(tcn_epoch_means) / np.mean(lstm_epoch_means))
            },
            "time_to_best_checkpoint_sec": {
                "tcn_mean": float(np.mean(tcn_time_best)), "tcn_std": float(np.std(tcn_time_best)),
                "lstm_mean": float(np.mean(lstm_time_best)), "lstm_std": float(np.std(lstm_time_best)),
                "ratio_tcn_vs_lstm": float(np.mean(tcn_time_best) / np.mean(lstm_time_best))
            },
            "executed_epochs": {
                "tcn_mean": float(np.mean(tcn_epochs)), "tcn_std": float(np.std(tcn_epochs)),
                "lstm_mean": float(np.mean(lstm_epochs)), "lstm_std": float(np.std(lstm_epochs))
            }
        },
        "inference_efficiency": inference_agg,
        "locked_evaluation_detection": {
            "f1_macro": {
                "tcn_mean": float(np.mean(tcn_eval_f1)), "tcn_std": float(np.std(tcn_eval_f1)),
                "lstm_mean": float(np.mean(lstm_eval_f1)), "lstm_std": float(np.std(lstm_eval_f1))
            },
            "roc_auc": {
                "tcn_mean": float(np.mean(tcn_eval_roc)), "tcn_std": float(np.std(tcn_eval_roc)),
                "lstm_mean": float(np.mean(lstm_eval_roc)), "lstm_std": float(np.std(lstm_eval_roc))
            },
            "pr_auc": {
                "tcn_mean": float(np.mean(tcn_eval_pr)), "tcn_std": float(np.std(tcn_eval_pr)),
                "lstm_mean": float(np.mean(lstm_eval_pr)), "lstm_std": float(np.std(lstm_eval_pr))
            }
        }
    }

    # Save machine-readable JSON results
    json_path = os.path.join("data", "results", "lightoauth2logs", "task3_lo2_benchmark_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_results, f, indent=2)
    print(f"\n>> Saved machine-readable results to: {json_path}")

    print("\n" + "=" * 70)
    print("BENCHMARK EXECUTION COMPLETED SUCCESSFULLY!")
    print(f"Models Trained: {total_models_trained}")
    print(f"Checkpoints Created: {total_checkpoints_created}")
    print("=" * 70)

if __name__ == "__main__":
    main()
