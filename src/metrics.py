import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, mean_absolute_error

def compute_metrics(y_true, y_pred):
    """Compute standard CMU-MOSI / CMU-MOSEI evaluation metrics (Has0, Non0, MAE, Corr)."""
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)

    true_has0 = (y_true >= 0).astype(int)
    pred_has0 = (y_pred >= 0).astype(int)
    has0_acc  = accuracy_score(true_has0, pred_has0) * 100
    has0_f1   = f1_score(true_has0, pred_has0, average="binary", zero_division=0) * 100
    has0_prec = precision_score(true_has0, pred_has0, average="binary", zero_division=0) * 100
    has0_rec  = recall_score(true_has0, pred_has0, average="binary", zero_division=0) * 100

    mask = y_true != 0
    true_non0 = (y_true[mask] > 0).astype(int)
    pred_non0 = (y_pred[mask] > 0).astype(int)
    non0_acc  = accuracy_score(true_non0, pred_non0) * 100
    non0_f1   = f1_score(true_non0, pred_non0, average="binary", zero_division=0) * 100
    non0_prec = precision_score(true_non0, pred_non0, average="binary", zero_division=0) * 100
    non0_rec  = recall_score(true_non0, pred_non0, average="binary", zero_division=0) * 100

    mae  = mean_absolute_error(y_true, y_pred)
    corr = pearsonr(y_true, y_pred)[0] if (np.std(y_true) > 0 and np.std(y_pred) > 0) else np.nan

    return {
        "Has0_Acc2": has0_acc,
        "Has0_F1": has0_f1,
        "Has0_Prec": has0_prec,
        "Has0_Rec": has0_rec,
        "Non0_Acc2": non0_acc,
        "Non0_F1": non0_f1,
        "Non0_Prec": non0_prec,
        "Non0_Rec": non0_rec,
        "MAE": mae,
        "Corr": corr,
    }
