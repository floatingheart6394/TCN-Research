import json

with open('data/results/lightoauth2logs/task3_lo2_benchmark_results.json', 'r') as f:
    res = json.load(f)

print('=== PER FOLD TRAINING EFFICIENCY ===')
for f in range(1, 6):
    k = f'fold_{f}'
    t_tr = res['per_fold_results'][k]['tcn']['training_efficiency']
    l_tr = res['per_fold_results'][k]['lstm']['training_efficiency']
    print(f"Fold {f}:")
    print(f"  TCN : fit={t_tr['total_fit_wall_time_sec']:.2f}s, mean_ep={t_tr['mean_epoch_wall_clock_time_including_val_overhead_sec']:.2f}s, med_ep={t_tr['median_epoch_wall_clock_time_including_val_overhead_sec']:.2f}s, epochs={t_tr['executed_epochs']}, best_ep={t_tr['best_epoch']}, time_best={t_tr['time_to_best_checkpoint_sec']:.2f}s")
    print(f"  LSTM: fit={l_tr['total_fit_wall_time_sec']:.2f}s, mean_ep={l_tr['mean_epoch_wall_clock_time_including_val_overhead_sec']:.2f}s, med_ep={l_tr['median_epoch_wall_clock_time_including_val_overhead_sec']:.2f}s, epochs={l_tr['executed_epochs']}, best_ep={l_tr['best_epoch']}, time_best={l_tr['time_to_best_checkpoint_sec']:.2f}s")

print('\n=== PER FOLD INFERENCE PROFILING ===')
for f in range(1, 6):
    k = f'fold_{f}'
    t_inf = res['per_fold_results'][k]['tcn']['inference_efficiency']
    l_inf = res['per_fold_results'][k]['lstm']['inference_efficiency']
    print(f"Fold {f}:")
    for B in [1, 16, 64]:
        tb = t_inf[f'batch_{B}']
        lb = l_inf[f'batch_{B}']
        print(f"  B={B:2d} | TCN lat={tb['mean_latency_ms']:.3f}ms (p95={tb['p95_latency_ms']:.3f}ms), tp={tb['throughput_sequences_per_sec']:.1f} seq/s || LSTM lat={lb['mean_latency_ms']:.3f}ms (p95={lb['p95_latency_ms']:.3f}ms), tp={lb['throughput_sequences_per_sec']:.1f} seq/s")

print('\n=== PER FOLD DETECTION METRICS (LOCKED EVALUATION) ===')
for f in range(1, 6):
    k = f'fold_{f}'
    t_ev = res['per_fold_results'][k]['tcn']['locked_evaluation_metrics']
    l_ev = res['per_fold_results'][k]['lstm']['locked_evaluation_metrics']
    print(f"Fold {f}:")
    print(f"  TCN : th={t_ev['threshold']:.4f}, macro_f1={t_ev['f1_macro']:.4f}, norm_f1={t_ev['normal_f1']:.4f}, ano_f1={t_ev['anomaly_f1']:.4f}, bal_acc={t_ev['balanced_accuracy']:.4f}, roc_auc={t_ev['roc_auc']:.4f}, pr_auc={t_ev['pr_auc']:.4f}")
    print(f"  LSTM: th={l_ev['threshold']:.4f}, macro_f1={l_ev['f1_macro']:.4f}, norm_f1={l_ev['normal_f1']:.4f}, ano_f1={l_ev['anomaly_f1']:.4f}, bal_acc={l_ev['balanced_accuracy']:.4f}, roc_auc={l_ev['roc_auc']:.4f}, pr_auc={l_ev['pr_auc']:.4f}")

print('\n=== MEMORY & SERIALIZATION ===')
for f in range(1, 6):
    k = f'fold_{f}'
    t_tr = res['per_fold_results'][k]['tcn']['training_efficiency']
    l_tr = res['per_fold_results'][k]['lstm']['training_efficiency']
    t_inf_mem = res['per_fold_results'][k]['tcn']['inference_peak_rss_mb']
    l_inf_mem = res['per_fold_results'][k]['lstm']['inference_peak_rss_mb']
    print(f"Fold {f}:")
    print(f"  TCN : Train RSS={t_tr['peak_training_rss_mb']:.1f} MB, Inf RSS={t_inf_mem:.1f} MB, Disk Size={t_tr['serialized_model_size_kb']:.1f} KB")
    print(f"  LSTM: Train RSS={l_tr['peak_training_rss_mb']:.1f} MB, Inf RSS={l_inf_mem:.1f} MB, Disk Size={l_tr['serialized_model_size_kb']:.1f} KB")

print('\n=== AGGREGATE SUMMARY ===')
print(json.dumps(res['aggregate_summary'], indent=2))
