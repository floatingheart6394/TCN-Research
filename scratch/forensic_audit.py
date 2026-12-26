import json
import numpy as np

with open('data/results/lightoauth2logs/task3_lo2_benchmark_results.json', 'r') as f:
    data = json.load(f)

print("=== 1. PER-EPOCH ARRAY RECONCILIATION ===")
for f in range(1, 6):
    k = f"fold_{f}"
    t_tr = data['per_fold_results'][k]['tcn']['training_efficiency']
    l_tr = data['per_fold_results'][k]['lstm']['training_efficiency']

    t_arr = t_tr['epoch_wall_clock_times_including_val_overhead_sec']
    l_arr = l_tr['epoch_wall_clock_times_including_val_overhead_sec']

    t_mean = float(np.mean(t_arr))
    t_med = float(np.median(t_arr))
    l_mean = float(np.mean(l_arr))
    l_med = float(np.median(l_arr))

    print(f"Fold {f}:")
    print(f"  TCN  : len={len(t_arr)}, rec_epochs={t_tr['executed_epochs']}, calc_mean={t_mean:.6f}, rec_mean={t_tr['mean_epoch_wall_clock_time_including_val_overhead_sec']:.6f}, calc_med={t_med:.6f}, rec_med={t_tr['median_epoch_wall_clock_time_including_val_overhead_sec']:.6f}")
    print(f"  LSTM : len={len(l_arr)}, rec_epochs={l_tr['executed_epochs']}, calc_mean={l_mean:.6f}, rec_mean={l_tr['mean_epoch_wall_clock_time_including_val_overhead_sec']:.6f}, calc_med={l_med:.6f}, rec_med={l_tr['median_epoch_wall_clock_time_including_val_overhead_sec']:.6f}")

    # Check best epoch and cumulative time to best checkpoint
    t_best_ep = t_tr['best_epoch']
    l_best_ep = l_tr['best_epoch']
    t_calc_time_best = float(sum(t_arr[:t_best_ep]))
    l_calc_time_best = float(sum(l_arr[:l_best_ep]))
    print(f"  TCN  : best_ep={t_best_ep}, calc_time_best={t_calc_time_best:.6f}, rec_time_best={t_tr['time_to_best_checkpoint_sec']:.6f}")
    print(f"  LSTM : best_ep={l_best_ep}, calc_time_best={l_calc_time_best:.6f}, rec_time_best={l_tr['time_to_best_checkpoint_sec']:.6f}")

print("\n=== 2. AGGREGATE VALUES RECOMPUTATION ===")
# Collect across folds
t_fits = [data['per_fold_results'][f"fold_{f}"]['tcn']['training_efficiency']['total_fit_wall_time_sec'] for f in range(1, 6)]
l_fits = [data['per_fold_results'][f"fold_{f}"]['lstm']['training_efficiency']['total_fit_wall_time_sec'] for f in range(1, 6)]

t_ep_means = [data['per_fold_results'][f"fold_{f}"]['tcn']['training_efficiency']['mean_epoch_wall_clock_time_including_val_overhead_sec'] for f in range(1, 6)]
l_ep_means = [data['per_fold_results'][f"fold_{f}"]['lstm']['training_efficiency']['mean_epoch_wall_clock_time_including_val_overhead_sec'] for f in range(1, 6)]

t_time_bests = [data['per_fold_results'][f"fold_{f}"]['tcn']['training_efficiency']['time_to_best_checkpoint_sec'] for f in range(1, 6)]
l_time_bests = [data['per_fold_results'][f"fold_{f}"]['lstm']['training_efficiency']['time_to_best_checkpoint_sec'] for f in range(1, 6)]

t_exec_eps = [data['per_fold_results'][f"fold_{f}"]['tcn']['training_efficiency']['executed_epochs'] for f in range(1, 6)]
l_exec_eps = [data['per_fold_results'][f"fold_{f}"]['lstm']['training_efficiency']['executed_epochs'] for f in range(1, 6)]

print(f"Total Fit TCN: calc_mean={np.mean(t_fits):.6f}, calc_std_pop={np.std(t_fits):.6f}, calc_std_sample={np.std(t_fits, ddof=1):.6f}, JSON_mean={data['aggregate_summary']['training_efficiency']['total_fit_wall_time_sec']['tcn_mean']:.6f}, JSON_std={data['aggregate_summary']['training_efficiency']['total_fit_wall_time_sec']['tcn_std']:.6f}")
print(f"Total Fit LSTM: calc_mean={np.mean(l_fits):.6f}, calc_std_pop={np.std(l_fits):.6f}, calc_std_sample={np.std(l_fits, ddof=1):.6f}, JSON_mean={data['aggregate_summary']['training_efficiency']['total_fit_wall_time_sec']['lstm_mean']:.6f}, JSON_std={data['aggregate_summary']['training_efficiency']['total_fit_wall_time_sec']['lstm_std']:.6f}")

print(f"Epoch Mean TCN: calc_mean={np.mean(t_ep_means):.6f}, calc_std_pop={np.std(t_ep_means):.6f}, calc_std_sample={np.std(t_ep_means, ddof=1):.6f}, JSON_mean={data['aggregate_summary']['training_efficiency']['mean_epoch_wall_clock_time_including_val_overhead_sec']['tcn_mean']:.6f}, JSON_std={data['aggregate_summary']['training_efficiency']['mean_epoch_wall_clock_time_including_val_overhead_sec']['tcn_std']:.6f}")
print(f"Epoch Mean LSTM: calc_mean={np.mean(l_ep_means):.6f}, calc_std_pop={np.std(l_ep_means):.6f}, calc_std_sample={np.std(l_ep_means, ddof=1):.6f}, JSON_mean={data['aggregate_summary']['training_efficiency']['mean_epoch_wall_clock_time_including_val_overhead_sec']['lstm_mean']:.6f}, JSON_std={data['aggregate_summary']['training_efficiency']['mean_epoch_wall_clock_time_including_val_overhead_sec']['lstm_std']:.6f}")

print(f"Time to Best TCN: calc_mean={np.mean(t_time_bests):.6f}, calc_std_pop={np.std(t_time_bests):.6f}, calc_std_sample={np.std(t_time_bests, ddof=1):.6f}, JSON_mean={data['aggregate_summary']['training_efficiency']['time_to_best_checkpoint_sec']['tcn_mean']:.6f}, JSON_std={data['aggregate_summary']['training_efficiency']['time_to_best_checkpoint_sec']['tcn_std']:.6f}")
print(f"Time to Best LSTM: calc_mean={np.mean(l_time_bests):.6f}, calc_std_pop={np.std(l_time_bests):.6f}, calc_std_sample={np.std(l_time_bests, ddof=1):.6f}, JSON_mean={data['aggregate_summary']['training_efficiency']['time_to_best_checkpoint_sec']['lstm_mean']:.6f}, JSON_std={data['aggregate_summary']['training_efficiency']['time_to_best_checkpoint_sec']['lstm_std']:.6f}")

print(f"Executed Epochs TCN: calc_mean={np.mean(t_exec_eps):.6f}, calc_std_pop={np.std(t_exec_eps):.6f}, calc_std_sample={np.std(t_exec_eps, ddof=1):.6f}")
print(f"Executed Epochs LSTM: calc_mean={np.mean(l_exec_eps):.6f}, calc_std_pop={np.std(l_exec_eps):.6f}, calc_std_sample={np.std(l_exec_eps, ddof=1):.6f}")

print("\n=== 3. INFERENCE METRICS RECONCILIATION ===")
for B in [1, 16, 64]:
    t_lats = [data['per_fold_results'][f"fold_{f}"]['tcn']['inference_efficiency'][f"batch_{B}"]['mean_latency_ms'] for f in range(1, 6)]
    l_lats = [data['per_fold_results'][f"fold_{f}"]['lstm']['inference_efficiency'][f"batch_{B}"]['mean_latency_ms'] for f in range(1, 6)]
    t_tps = [data['per_fold_results'][f"fold_{f}"]['tcn']['inference_efficiency'][f"batch_{B}"]['throughput_sequences_per_sec'] for f in range(1, 6)]
    l_tps = [data['per_fold_results'][f"fold_{f}"]['lstm']['inference_efficiency'][f"batch_{B}"]['throughput_sequences_per_sec'] for f in range(1, 6)]

    print(f"Batch {B}:")
    print(f"  TCN  Lat: calc_mean={np.mean(t_lats):.6f}, calc_std_pop={np.std(t_lats):.6f}, calc_std_samp={np.std(t_lats, ddof=1):.6f}, JSON_mean={data['aggregate_summary']['inference_efficiency'][f'batch_{B}']['tcn_mean_latency_ms']['mean']:.6f}")
    print(f"  LSTM Lat: calc_mean={np.mean(l_lats):.6f}, calc_std_pop={np.std(l_lats):.6f}, calc_std_samp={np.std(l_lats, ddof=1):.6f}, JSON_mean={data['aggregate_summary']['inference_efficiency'][f'batch_{B}']['lstm_mean_latency_ms']['mean']:.6f}")
    print(f"  TCN  TP : calc_mean={np.mean(t_tps):.6f}, calc_std_pop={np.std(t_tps):.6f}, calc_std_samp={np.std(t_tps, ddof=1):.6f}, JSON_mean={data['aggregate_summary']['inference_efficiency'][f'batch_{B}']['tcn_throughput_seq_s']['mean']:.6f}")
    print(f"  LSTM TP : calc_mean={np.mean(l_tps):.6f}, calc_std_pop={np.std(l_tps):.6f}, calc_std_samp={np.std(l_tps, ddof=1):.6f}, JSON_mean={data['aggregate_summary']['inference_efficiency'][f'batch_{B}']['lstm_throughput_seq_s']['mean']:.6f}")

    # Check formula: is throughput = B / (latency_ms / 1000)?
    for f in range(1, 6):
        t_b = data['per_fold_results'][f"fold_{f}"]['tcn']['inference_efficiency'][f"batch_{B}"]
        expected_tp = B / (t_b['mean_latency_ms'] / 1000.0)
        diff = abs(t_b['throughput_sequences_per_sec'] - expected_tp)
        if diff > 1e-4:
            print(f"  DISCREPANCY in TCN Fold {f} B={B} TP: recorded={t_b['throughput_sequences_per_sec']}, expected={expected_tp}, diff={diff}")

print("\n=== 4. DETECTION METRICS RECONCILIATION ===")
t_f1s = [data['per_fold_results'][f"fold_{f}"]['tcn']['locked_evaluation_metrics']['f1_macro'] for f in range(1, 6)]
l_f1s = [data['per_fold_results'][f"fold_{f}"]['lstm']['locked_evaluation_metrics']['f1_macro'] for f in range(1, 6)]
t_rocs = [data['per_fold_results'][f"fold_{f}"]['tcn']['locked_evaluation_metrics']['roc_auc'] for f in range(1, 6)]
l_rocs = [data['per_fold_results'][f"fold_{f}"]['lstm']['locked_evaluation_metrics']['roc_auc'] for f in range(1, 6)]
t_prs = [data['per_fold_results'][f"fold_{f}"]['tcn']['locked_evaluation_metrics']['pr_auc'] for f in range(1, 6)]
l_prs = [data['per_fold_results'][f"fold_{f}"]['lstm']['locked_evaluation_metrics']['pr_auc'] for f in range(1, 6)]

print(f"TCN Macro-F1: calc_mean={np.mean(t_f1s):.6f}, calc_std_pop={np.std(t_f1s):.6f}, calc_std_samp={np.std(t_f1s, ddof=1):.6f}, JSON_mean={data['aggregate_summary']['locked_evaluation_detection']['f1_macro']['tcn_mean']:.6f}")
print(f"LSTM Macro-F1: calc_mean={np.mean(l_f1s):.6f}, calc_std_pop={np.std(l_f1s):.6f}, calc_std_samp={np.std(l_f1s, ddof=1):.6f}, JSON_mean={data['aggregate_summary']['locked_evaluation_detection']['f1_macro']['lstm_mean']:.6f}")
print(f"TCN ROC-AUC: calc_mean={np.mean(t_rocs):.6f}, calc_std_pop={np.std(t_rocs):.6f}, calc_std_samp={np.std(t_rocs, ddof=1):.6f}, JSON_mean={data['aggregate_summary']['locked_evaluation_detection']['roc_auc']['tcn_mean']:.6f}")
print(f"LSTM ROC-AUC: calc_mean={np.mean(l_rocs):.6f}, calc_std_pop={np.std(l_rocs):.6f}, calc_std_samp={np.std(l_rocs, ddof=1):.6f}, JSON_mean={data['aggregate_summary']['locked_evaluation_detection']['roc_auc']['lstm_mean']:.6f}")
print(f"TCN PR-AUC: calc_mean={np.mean(t_prs):.6f}, calc_std_pop={np.std(t_prs):.6f}, calc_std_samp={np.std(t_prs, ddof=1):.6f}, JSON_mean={data['aggregate_summary']['locked_evaluation_detection']['pr_auc']['tcn_mean']:.6f}")
print(f"LSTM PR-AUC: calc_mean={np.mean(l_prs):.6f}, calc_std_pop={np.std(l_prs):.6f}, calc_std_samp={np.std(l_prs, ddof=1):.6f}, JSON_mean={data['aggregate_summary']['locked_evaluation_detection']['pr_auc']['lstm_mean']:.6f}")

# Verify confusion matrix sums and unweighted mean of F1
for f in range(1, 6):
    k = f"fold_{f}"
    for m in ['tcn', 'lstm']:
        ev = data['per_fold_results'][k][m]['locked_evaluation_metrics']
        cm = ev['confusion_matrix']
        total_eval = cm['true_negatives'] + cm['false_positives'] + cm['false_negatives'] + cm['true_positives']
        norm_total = cm['true_negatives'] + cm['false_positives']
        ano_total = cm['false_negatives'] + cm['true_positives']

        # Check macro F1 definition: unweighted mean of normal_f1 and anomaly_f1
        calc_macro = 0.5 * (ev['normal_f1'] + ev['anomaly_f1'])
        diff_macro = abs(calc_macro - ev['f1_macro'])
        if total_eval != 252136:
            print(f"DISCREPANCY in Fold {f} {m} eval total: {total_eval} != 252,136")
        if norm_total != 4720:
            print(f"DISCREPANCY in Fold {f} {m} normal total: {norm_total} != 4,720")
        if ano_total != 247416:
            print(f"DISCREPANCY in Fold {f} {m} anomaly total: {ano_total} != 247,416")
        if diff_macro > 1e-6:
            print(f"DISCREPANCY in Fold {f} {m} macro F1: calc={calc_macro}, rec={ev['f1_macro']}")
print("Confusion matrix totals and Macro-F1 unweighted mean verified!")
