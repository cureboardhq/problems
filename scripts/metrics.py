"""The metrics of every problem, chosen by the "task" field of its problem.json.

Prediction formats (what predict() returns, one row per test sample):
  regression   (n,)    the predicted value
  binary       (n,)    a score, higher = more likely positive (a probability is fine)
  multilabel   (n, k)  one score per label; labels left empty (NaN) in the truth are skipped
  multiclass   (n, k)  one score per class; the highest is the predicted class
  survival     (n,)    a risk score, higher = shorter survival (truth: time, event)
"""
import numpy as np
from sklearn import metrics as skm


def _check(pred, y, task, k):
    n = y.shape[0]
    want = (n, k) if task in ("multilabel", "multiclass") else (n,)
    if pred.ndim == 2 and pred.shape[1] == 1 and len(want) == 1:
        pred = pred[:, 0]
    if pred.shape != want:
        raise ValueError(f"predict() must return an array of shape {want}, got {pred.shape}")
    return pred


def c_index(time, event, risk):
    """Harrell's concordance: among comparable pairs, how often the higher risk dies first."""
    order = np.argsort(time, kind="stable")
    time, event, risk = time[order], event[order], risk[order]
    good = ties = pairs = 0.0
    for i in np.flatnonzero(event):
        later = time > time[i]
        pairs += later.sum()
        good += (risk[later] < risk[i]).sum()
        ties += (risk[later] == risk[i]).sum()
    return (good + 0.5 * ties) / pairs


def compute(meta, pred, y):
    """All the numbers for one submission: {name: value}. meta is problem.json."""
    task = meta["task"]
    k = len(meta.get("classes", []))
    pred = _check(np.asarray(pred, dtype=np.float64), y, task, k)
    out = {}
    if task == "regression":
        err = pred - y
        out["MAE"] = np.abs(err).mean()
        out["RMSE"] = np.sqrt((err ** 2).mean())
        out["r"] = np.corrcoef(pred, y)[0, 1]
    elif task == "binary":
        out["AUROC"] = skm.roc_auc_score(y, pred)
        out["AUPRC"] = skm.average_precision_score(y, pred)
    elif task == "multilabel":
        aucs, aps = [], []
        for j in range(k):
            seen = ~np.isnan(y[:, j])
            aucs.append(skm.roc_auc_score(y[seen, j], pred[seen, j]))
            aps.append(skm.average_precision_score(y[seen, j], pred[seen, j]))
        out["macro AUROC"] = np.mean(aucs)
        out["macro AUPRC"] = np.mean(aps)
    elif task == "multiclass":
        label = pred.argmax(axis=1)
        truth = y.astype(int)
        out["accuracy"] = skm.accuracy_score(truth, label)
        out["macro F1"] = skm.f1_score(truth, label, average="macro", labels=range(k))
        scored = meta["metric"].get("classes_scored")
        if scored:
            out["F1 " + "/".join(meta["classes"][i] for i in scored)] = skm.f1_score(truth, label, average="macro", labels=scored)
        out["kappa"] = skm.cohen_kappa_score(truth, label, weights="quadratic" if meta.get("ordinal") else None)
    elif task == "survival":
        out["C-index"] = c_index(y[:, 0], y[:, 1].astype(bool), pred)
    else:
        raise ValueError(f"unknown task {task}")
    if meta["metric"]["name"] not in out:
        raise ValueError(f"metric {meta['metric']['name']} is not computed for task {task}")
    return {name: round(float(value), 4) for name, value in out.items()}
