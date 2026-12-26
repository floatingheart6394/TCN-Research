import json
import os
import numpy as np
from scipy import stats

with open('data/results/lightoauth2logs/task3_lo2_benchmark_results.json', 'r') as f:
    data = json.load(f)

print("=== 5. MEMORY AND MODEL SIZE AUDIT ===")
t_train_rss = []
l_train_rss = []
t_inf_rss = []
l_inf_rss = []
t_sizes = []
l_sizes = []

for f in range(1, 6):
    k = f"fold_{f}"
    t_tr = data['per_fold_results'][k]['tcn']['training_efficiency']
    l_tr = data['per_fold_results'][k]['lstm']['training_efficiency']
    t_inf_mem = data['per_fold_results'][k]['tcn']['inference_peak_rss_mb']
    l_inf_mem = data['per_fold_results'][k]['lstm']['inference_peak_rss_mb']

    t_ckpt = f"data/results/lightoauth2logs/checkpoints/tcn_fold_{f}.keras"
    l_ckpt = f"data/results/lightoauth2logs/checkpoints/lstm_fold_{f}.keras"
    t_actual_size = os.path.getsize(t_ckpt) / 1024.0
    l_actual_size = os.path.getsize(l_ckpt) / 1024.0

    t_train_rss.append(t_tr['peak_training_rss_mb'])
    l_train_rss.append(l_tr['peak_training_rss_mb'])
    t_inf_rss.append(t_inf_mem)
    l_inf_rss.append(l_inf_mem)
    t_sizes.append(t_actual_size)
    l_sizes.append(l_actual_size)

    print(f"Fold {f}:")
    print(f"  TCN  : Train RSS={t_tr['peak_training_rss_mb']:.2f} MB, Inf RSS={t_inf_mem:.2f} MB, JSON Disk={t_tr['serialized_model_size_kb']:.2f} KB, Actual Disk={t_actual_size:.2f} KB")
    print(f"  LSTM : Train RSS={l_tr['peak_training_rss_mb']:.2f} MB, Inf RSS={l_inf_mem:.2f} MB, JSON Disk={l_tr['serialized_model_size_kb']:.2f} KB, Actual Disk={l_actual_size:.2f} KB")

print("\nAggregate Memory Summary:")
print(f"TCN Train RSS: mean={np.mean(t_train_rss):.2f} MB, max={np.max(t_train_rss):.2f} MB, min={np.min(t_train_rss):.2f} MB")
print(f"LSTM Train RSS: mean={np.mean(l_train_rss):.2f} MB, max={np.max(l_train_rss):.2f} MB, min={np.min(l_train_rss):.2f} MB")
print(f"TCN Inf RSS: mean={np.mean(t_inf_rss):.2f} MB, max={np.max(t_inf_rss):.2f} MB, min={np.min(t_inf_rss):.2f} MB")
print(f"LSTM Inf RSS: mean={np.mean(l_inf_rss):.2f} MB, max={np.max(l_inf_rss):.2f} MB, min={np.min(l_inf_rss):.2f} MB")
print(f"TCN Disk: {np.mean(t_sizes):.2f} KB ({os.path.getsize('data/results/lightoauth2logs/checkpoints/tcn_fold_1.keras')} bytes)")
print(f"LSTM Disk: {np.mean(l_sizes):.2f} KB ({os.path.getsize('data/results/lightoauth2logs/checkpoints/lstm_fold_1.keras')} bytes)")

print("\n=== 6. PROTOCOL COMPLIANCE & CHECKPOINT AUDIT ===")
# Check parameter count directly from checkpoints
import tensorflow as tf
import keras

for f in range(1, 6):
    t_model = keras.models.load_model(f"data/results/lightoauth2logs/checkpoints/tcn_fold_{f}.keras")
    l_model = keras.models.load_model(f"data/results/lightoauth2logs/checkpoints/lstm_fold_{f}.keras")

    t_params = t_model.count_params()
    l_params = l_model.count_params()

    print(f"Fold {f} Checkpoint Parameters: TCN={t_params:,}, LSTM={l_params:,}, Delta={abs(t_params - l_params)}")
    if t_params != 141373:
        print(f"  ERROR: Fold {f} TCN parameter count mismatch!")
    if l_params != 141348:
        print(f"  ERROR: Fold {f} LSTM parameter count mismatch!")
