"""Stratified bootstrap evaluation, calibration, and paired Holm-adjusted model comparisons."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from scipy.stats import binomtest
import torch

from dataset import evaluation_records
from model import CLASS_NAMES, TASK_NAMES
from study_models import DEFAULT_MODELS, MODEL_NAMES, load_checkpoint
from train import predict


def stratified_weights(y, reps, rng):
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
    return metrics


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


def ensemble(checkpoints, name, records, batch_size, device, tta=True):
    folder = Path(checkpoints)
    files = sorted(folder.glob(f"{name}_fold*.pt"))
    if not (folder / "COMPLETE").is_file() or not files:
        raise ValueError(f"Missing or incomplete fit for {name}.")
    result = {}
    for path in files:
        model = load_checkpoint(path, device)
        predictions = predict(model, records, np.arange(len(records)), batch_size, device, tta)
        for task, p in predictions.items():
            result[task] = result.get(task, 0.0) + p.astype(float) / len(files)
        del model
    return result


def mcnemar(y, a, b):
    correct_a, correct_b = a.argmax(1) == y, b.argmax(1) == y
    gain = int(np.sum(correct_a & ~correct_b))
    loss = int(np.sum(correct_b & ~correct_a))
    return float(binomtest(gain, gain + loss).pvalue) if gain + loss else 1.0


def paired_comparison(task, y, left, right, estimates, predictions):
    first, second = estimates[left], estimates[right]
    row = {"task": task + 1, "joint": left, "comparator": right}
    for key in ("accuracy", "macro_auc"):
        if key not in first or key not in second:
            continue
        change = first[key] - second[key]
        delta, low, high = interval(change)
        row["delta_" + key] = delta
        row[key + "_lo"], row[key + "_hi"] = low, high
        if key == "macro_auc":
            extreme = np.abs(change[1:] - delta) >= abs(delta)
            p = (1 + int(np.count_nonzero(extreme))) / len(change)
        else:
            p = mcnemar(y, predictions[left], predictions[right])
        row[key + "_p"] = p
    return row


def summarize(labels, predictions, replicates=3000, seed=42):
    if replicates < 1:
        raise ValueError("Choose positive bootstrap replication settings.")
    metrics, paired = [], []
    for task, names in enumerate(CLASS_NAMES):
        used = labels[:, task] >= 0
        if task == 2:
            used &= labels[:, 0] == 1
        y = labels[used, task]
        if not y.size:
            continue
        weights = stratified_weights(y, replicates, np.random.default_rng(seed + task))
        estimates, selected = {}, {}
        for name, outputs in predictions.items():
            if task not in outputs:
                continue
            p = outputs[task][used]
            if (p.shape != (len(y), len(names)) or not np.isfinite(p).all() or
                    (p < 0).any() or not np.allclose(p.sum(1), 1.0, atol=1e-5)):
                raise ValueError("Invalid class probabilities.")
            selected[name] = p
            values = metrics_samples(y, p, weights)
            estimates[name] = values
            row = {"task": task + 1, "name": TASK_NAMES[task], "model": name}
            for metric, samples in values.items():
                row[metric], row[metric + "_lo"], row[metric + "_hi"] = interval(samples)
            if task == 0:
                row["ece"] = expected_calibration_error(y, p[:, 1])
                row["intercept"], row["slope"] = calibration_slope_intercept(y, p[:, 1])
            metrics.append(row)
        for left in ("hierarchical", "parallel", "base_joint", "residual"):
            prefix = "base_task" if left in ("base_joint", "residual") else "single_task"
            right = prefix + str(task + 1)
            if left in estimates and right in estimates:
                paired.append(paired_comparison(task, y, left, right, estimates, selected))
    for left in sorted({r["joint"] for r in paired}):
        rows = [r for r in paired if r["joint"] == left]
        for key in ("macro_auc", "accuracy"):
            adjusted = holm_adjust([r.get(key + "_p") for r in rows])
            for row, value in zip(rows, adjusted):
                row[key + "_holm"] = value
    if not metrics:
        raise ValueError("No evaluable labels for the selected models.")
    return metrics, paired


def write_summary(folder, metrics, paired):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, rows in (("metrics.csv", metrics), ("paired_comparison.csv", paired)):
        if not rows:
            continue
        keys = list(dict.fromkeys(key for row in rows for key in row))
        with (folder / name).open("x", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)


def run(args):
    if args.batch_size < 1:
        raise ValueError("Choose a positive batch size.")
    records = evaluation_records(args.reference, args.manifest)
    device = torch.device(args.device)
    labels = np.asarray([r.labels for r in records])
    predictions = {
        name: ensemble(args.checkpoints, name, records, args.batch_size, device, not args.no_tta)
        for name in args.models
    }
    write_summary(args.output, *summarize(labels, predictions, args.replicates, args.seed))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", required=True, help="Original fit manifest for partition checks")
    p.add_argument("--manifest", required=True, help="Independent evaluation manifest")
    p.add_argument("--checkpoints", required=True)
    p.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=DEFAULT_MODELS)
    p.add_argument("--output", required=True)
    p.add_argument("--replicates", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--no-tta", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(p.parse_args())
