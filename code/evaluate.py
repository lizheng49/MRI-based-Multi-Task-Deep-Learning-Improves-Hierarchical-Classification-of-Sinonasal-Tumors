"""Stratified bootstrap evaluation, calibration, and paired Holm-adjusted model comparisons."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from model import CLASS_NAMES, TASK_NAMES


def patient_weights(y, reps, rng):
    """Generate class-stratified bootstrap sample weights (row 0 is the observed sample)."""
    weights = np.ones((reps + 1, len(y)), dtype=np.int32)
    for kind in np.unique(y):
        ids = np.flatnonzero(y == kind)
        weights[1:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1.0 / len(ids)), size=reps)
    return weights


def auc_samples(is_positive, score, weights):
    order = np.argsort(score, kind="stable")
    positive = is_positive[order]
    ordered = score[order]
    groups = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
    result = []
    for start in range(0, len(weights), 256):
        ordered_weights = weights[start:start + 256, order]
        tp = np.add.reduceat(ordered_weights * positive, groups, axis=1, dtype=np.int64)
        tn = np.add.reduceat(ordered_weights * ~positive, groups, axis=1, dtype=np.int64)
        negatives_below = tn.cumsum(axis=1) - 0.5 * tn
        result.extend(np.sum(tp * negatives_below, axis=1) / (tp.sum(axis=1) * tn.sum(axis=1)))
    return np.asarray(result)


def _ratio(numer, denom):
    return np.divide(numer, denom, out=np.zeros_like(numer, dtype=float), where=denom != 0)


def metrics_samples(y, probs, weights):
    k = probs.shape[1]
    onehot = np.eye(k, dtype=bool)[y]
    pred = probs.argmax(axis=1)
    counts = np.eye(k * k, dtype=np.float32)[y * k + pred]
    confusion = (weights.astype(np.float32) @ counts).reshape(-1, k, k)
    tp = confusion.diagonal(axis1=1, axis2=2)
    true = confusion.sum(axis=2)
    predicted = confusion.sum(axis=1)
    metrics = {
        "accuracy": tp.sum(axis=1) / len(y),
        "macro_f1": _ratio(2 * tp, true + predicted).mean(axis=1),
        "macro_precision": _ratio(tp, predicted).mean(axis=1),
        "macro_recall": _ratio(tp, true).mean(axis=1),
    }
    if len(np.unique(y)) == k:
        scores = [auc_samples(onehot[:, i], probs[:, i], weights) for i in range(k)]
        metrics["macro_auc"] = scores[1] if k == 2 else np.mean(scores, axis=0)
        metrics["micro_auc"] = auc_samples(onehot.ravel(), probs.ravel(), np.repeat(weights, k, axis=1))
    if k == 2:
        metrics.update(
            sensitivity=_ratio(tp[:, 1], true[:, 1]),
            specificity=_ratio(tp[:, 0], true[:, 0]),
            ppv=_ratio(tp[:, 1], predicted[:, 1]),
            npv=_ratio(tp[:, 0], predicted[:, 0]),
            brier=weights @ ((probs[:, 1] - y) ** 2) / len(y),
        )
    return metrics, confusion[0].astype(int).tolist()


def expected_calibration_error(y, prob_pos, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (prob_pos >= bins[i]) & (prob_pos <= bins[i + 1] if i == n_bins - 1 else prob_pos < bins[i + 1])
        if mask.any():
            ece += (mask.sum() / len(y)) * abs(y[mask].mean() - prob_pos[mask].mean())
    return float(ece)


def calibration_slope_intercept(y, probability):
    logits = logit(np.clip(probability.astype(float), 1e-6, 1 - 1e-6))
    if not (len(np.unique(y)) == 2 and np.std(logits) > 1e-7):
        return None, None

    def objective(param):
        score = param[0] + param[1] * logits
        error = expit(score) - y
        loss = np.mean(np.logaddexp(0, score) - y * score)
        return loss, np.array([error.mean(), np.mean(error * logits)])

    res = minimize(objective, [0.0, 1.0], jac=True, method="BFGS")
    return tuple(float(x) for x in res.x) if res.success else (None, None)


def interval(samples):
    lo, hi = np.quantile(samples[1:], [0.025, 0.975])
    return float(samples[0]), float(lo), float(hi)


def holm_adjust(p_values):
    adjusted = [None] * len(p_values)
    present = sorted((p, i) for i, p in enumerate(p_values) if p is not None)
    running_max = 0.0
    for rank, (p, i) in enumerate(present):
        running_max = max(running_max, min(1.0, (len(present) - rank) * p))
        adjusted[i] = running_max
    return adjusted


def evaluate_predictions(pred_npz, out_dir, bootstrap_replicates=3000, seed=42):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(pred_npz, allow_pickle=False) as data:
        labels = data["labels"]
        results = []
        paired = []
        auc_pvals = []

        for task, names in enumerate(CLASS_NAMES):
            used = labels[:, task] >= 0
            y = labels[used, task]
            weights = patient_weights(y, bootstrap_replicates, np.random.default_rng(seed + task))
            auc_by_model = {}
            for model_name in ("hierarchical", f"single_task{task + 1}"):
                key = f"{model_name}_{task + 1}"
                if key not in data:
                    continue
                probs = data[key][used]
                estimates, confusion = metrics_samples(y, probs, weights)
                row = {
                    "task_id": task + 1,
                    "task": TASK_NAMES[task],
                    "model": model_name,
                    "n": int(len(y)),
                    "confusion": json.dumps(confusion),
                }
                for m_name, samples in estimates.items():
                    row[m_name], row[f"{m_name}_lo"], row[f"{m_name}_hi"] = interval(samples)
                if task == 0:
                    row["ece"] = expected_calibration_error(y, probs[:, 1])
                    row["cal_intercept"], row["cal_slope"] = calibration_slope_intercept(y, probs[:, 1])
                auc_by_model[model_name] = estimates["macro_auc"]
                results.append(row)

            if len(auc_by_model) == 2:
                diff = auc_by_model["hierarchical"] - auc_by_model[f"single_task{task + 1}"]
                delta, lo, hi = interval(diff)
                p = (1 + int(np.count_nonzero(np.abs(diff[1:] - delta) >= abs(delta)))) / (bootstrap_replicates + 1)
                auc_pvals.append(p)
                paired.append({
                    "task_id": task + 1,
                    "delta_macro_auc": delta,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "p_boot": p,
                })

        if paired:
            for row, p_adj in zip(paired, holm_adjust(auc_pvals)):
                row["p_holm"] = p_adj

    for fname, rows in [("metrics.csv", results), ("paired_comparison.csv", paired)]:
        if rows:
            fields = list(dict.fromkeys(k for r in rows for k in r))
            with (out_dir / fname).open("w", encoding="utf-8-sig", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description="Bootstrap evaluation for saved MRI prediction arrays.")
    p.add_argument("--predictions", required=True, help="Path to saved .npz predictions file.")
    p.add_argument("--output-dir", default="outputs/eval")
    p.add_argument("--replicates", type=int, default=3000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    evaluate_predictions(args.predictions, args.output_dir, args.replicates, args.seed)


if __name__ == "__main__":
    main()
