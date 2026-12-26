import json
import numpy as np

with open('data/results/lightoauth2logs/task3_lo2_benchmark_results.json', 'r') as f:
    data = json.load(f)

print("=== 4. CONFUSION MATRICES & DETECTION METRICS AUDIT ===")
for f in range(1, 6):
    k = f"fold_{f}"
    t_ev = data['per_fold_results'][k]['tcn']['locked_evaluation_metrics']
    l_ev = data['per_fold_results'][k]['lstm']['locked_evaluation_metrics']

    t_cm = t_ev['confusion_matrix']
    l_cm = l_ev['confusion_matrix']

    tn_t, fp_t, fn_t, tp_t = t_cm['true_negatives'], t_cm['false_positives'], t_cm['false_negatives'], t_cm['true_positives']
    tn_l, fp_l, fn_l, tp_l = l_cm['true_negatives'], l_cm['false_positives'], l_cm['false_negatives'], l_cm['true_positives']

    print(f"Fold {f} TCN : th={t_ev['threshold']:.4f} | TN={tn_t:4d}, FP={fp_t:5d}, FN={fn_t:5d}, TP={tp_t:6d} | Normal_F1={t_ev['normal_f1']:.4f}, Anomaly_F1={t_ev['anomaly_f1']:.4f}, Macro_F1={t_ev['f1_macro']:.4f}, BalAcc={t_ev['balanced_accuracy']:.4f}, ROC_AUC={t_ev['roc_auc']:.4f}, PR_AUC={t_ev['pr_auc']:.4f}")
    print(f"Fold {f} LSTM: th={l_ev['threshold']:.4f} | TN={tn_l:4d}, FP={fp_l:5d}, FN={fn_l:5d}, TP={tp_l:6d} | Normal_F1={l_ev['normal_f1']:.4f}, Anomaly_F1={l_ev['anomaly_f1']:.4f}, Macro_F1={l_ev['f1_macro']:.4f}, BalAcc={l_ev['balanced_accuracy']:.4f}, ROC_AUC={l_ev['roc_auc']:.4f}, PR_AUC={l_ev['pr_auc']:.4f}")

    # Check sensitivity (recall on anomaly) and specificity (recall on normal)
    spec_t = tn_t / (tn_t + fp_t)
    sens_t = tp_t / (tp_t + fn_t)
    bal_acc_t = 0.5 * (spec_t + sens_t)

    spec_l = tn_l / (tn_l + fp_l)
    sens_l = tp_l / (tp_l + fn_l)
    bal_acc_l = 0.5 * (spec_l + sens_l)

    # Check normal F1: 2 * TN / (2 * TN + FP + FN) where normal is class 0!
    # Note: For normal class (0): True Positive is TN, False Positive is FN, False Negative is FP!
    # precision_norm = TN / (TN + FN)
    # recall_norm = TN / (TN + FP)
    # F1_norm = 2 * TN / (2 * TN + FN + FP)
    calc_norm_f1_t = (2.0 * tn_t) / (2.0 * tn_t + fn_t + fp_t) if (2 * tn_t + fn_t + fp_t) > 0 else 0.0
    calc_ano_f1_t = (2.0 * tp_t) / (2.0 * tp_t + fp_t + fn_t) if (2 * tp_t + fp_t + fn_t) > 0 else 0.0

    calc_norm_f1_l = (2.0 * tn_l) / (2.0 * tn_l + fn_l + fp_l) if (2 * tn_l + fn_l + fp_l) > 0 else 0.0
    calc_ano_f1_l = (2.0 * tp_l) / (2.0 * tp_l + fp_l + fn_l) if (2 * tp_l + fp_l + fn_l) > 0 else 0.0

    print(f"  Fold {f} TCN BalAcc check: calc={bal_acc_t:.6f}, rec={t_ev['balanced_accuracy']:.6f} | Norm F1 check: calc={calc_norm_f1_t:.6f}, rec={t_ev['normal_f1']:.6f} | Ano F1 check: calc={calc_ano_f1_t:.6f}, rec={t_ev['anomaly_f1']:.6f}")
    print(f"  Fold {f} LSTM BalAcc check: calc={bal_acc_l:.6f}, rec={l_ev['balanced_accuracy']:.6f} | Norm F1 check: calc={calc_norm_f1_l:.6f}, rec={l_ev['normal_f1']:.6f} | Ano F1 check: calc={calc_ano_f1_l:.6f}, rec={l_ev['anomaly_f1']:.6f}")
