"""Fit MRI classifiers using grouped folds or a full-data refit."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch.nn import functional as F

from dataset import gpu_augment, images, make_fit_weights, read_manifest, verify_disjoint
from model import CLASS_NAMES
from study_models import DEFAULT_MODELS, MODEL_NAMES, ResidualHierarchicalMRI, SharedMRI, build_model


def batches(indices, size):
    for start in range(0, len(indices), size):
        yield indices[start:start + size]


def partitions(y, groups, folds, seed):
    indices = np.arange(len(y))
    if folds == 1:
        yield indices, np.array([], dtype=int)
        return
    if len(np.unique(groups)) < folds:
        raise ValueError("Too few independent groups for this fold setting.")
    joint = [tuple(row) for row in y]
    freq = Counter(joint)
    strata = np.asarray([str(key) if freq[key] >= folds else str(key[0]) for key in joint])
    if min(Counter(strata).values()) < folds:
        strata = y[:, 0]
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    yield from cv.split(indices, strata, groups)


def rank_loss(score, truth, sample_weight):
    # Work on continuous log probabilities for an OvR ordering loss.
    eligible = truth >= 0
    positive = F.one_hot(truth.clamp_min(0), score.shape[1]).bool() & eligible[:, None]
    negative = ~positive & eligible[:, None]
    prob = score.log_softmax(dim=1)
    difference = prob[None, :, :] - prob[:, None, :]
    pair_weight = (positive[:, None, :] & negative[None, :, :]) * (sample_weight[:, None, None] * sample_weight[None, :, None])
    total = pair_weight.sum(dim=(0, 1))
    by_class = (F.softplus(difference) * pair_weight).sum(dim=(0, 1)) / total.clamp_min(1e-6)
    return by_class.sum() / (total > 0).sum().clamp_min(1)


def optimize(model, opt, scaler, loss):
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite loss.")
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not scaler.is_enabled())
    previous_scale = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    return scaler.get_scale() >= previous_scale


def optimizer(model):
    if isinstance(model, ResidualHierarchicalMRI):
        return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=7e-4, weight_decay=0.02)
    base = isinstance(model, SharedMRI)
    block = list(model.encoder.layer4.parameters())
    ids = {id(p) for p in block}
    other = [p for p in model.parameters() if p.requires_grad and id(p) not in ids]
    return torch.optim.AdamW([{"params": block, "lr": 1e-4},
                              {"params": other, "lr": 3e-4 if base else 6e-4}],
                             weight_decay=0.01 if base else 0.02)


def pretrain(model, records, fit, opt_epochs, size, device, seed):
    if not hasattr(model, "masked_loss"):
        return
    if isinstance(model, ResidualHierarchicalMRI):
        model.eval()
        model.fit_scaling(images(records, b, device) for b in batches(fit, size))
    rounds = opt_epochs if opt_epochs is not None else (6 if isinstance(model, SharedMRI) else 8)
    if not rounds:
        return
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    amp = device.type == "cuda"
    opt = optimizer(model)
    scaler = torch.amp.GradScaler(device.type, enabled=amp, init_scale=512.0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rounds)
    for _ in range(rounds):
        model.train()
        updated = False
        for rows in batches(rng.permutation(fit), size):
            opt.zero_grad(set_to_none=True)
            x = images(records, rows, device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                loss = model.masked_loss(x)
            updated |= optimize(model, opt, scaler, loss)
        if not updated:
            raise FloatingPointError("No finite pretraining update. Check inputs or run on CPU.")
        if isinstance(model, SharedMRI):
            schedule.step()


def objective(outputs, target, weights, residual=False, base=False):
    losses = []
    for task, logits in outputs.items():
        y, w = target[:, task], weights[:, task]
        if not (y >= 0).any():
            continue
        smoothing = 0.035 if residual else (0.0 if base else 0.05)
        ce = F.cross_entropy(logits, y, ignore_index=-1, reduction="none", label_smoothing=smoothing)
        loss = (ce * w).sum() / w.sum().clamp_min(1e-8)
        if residual:
            loss = loss + 0.15 * rank_loss(logits, y, w)
        losses.append(loss)
    if not losses:
        raise ValueError("The batch has no usable task labels.")
    return sum(losses) / (len(outputs) if residual or base else 1)


@torch.inference_mode()
def predict(model, records, indices, batch_size, device, tta=True):
    model.eval()
    chunks = {t: [] for t in model.tasks}
    for rows in batches(indices, batch_size):
        x = images(records, rows, device)
        views = (x, x.flip(-1), x.flip(-2), x.flip((-1, -2))) if tta else (x,)
        probs = {t: 0.0 for t in model.tasks}
        for view in views:
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                output = model(view)
            for t, logits in output.items():
                probs[t] = probs[t] + logits.softmax(dim=1) / len(views)
        for t, p in probs.items():
            if not torch.isfinite(p).all():
                raise FloatingPointError("Non-finite probabilities.")
            chunks[t].append(p.cpu().numpy())
    return {t: np.concatenate(seq) for t, seq in chunks.items()}


def validation_score(model, records, val, labels, size, device):
    estimates = predict(model, records, val, size, device, tta=False)
    scores = []
    for task, p in estimates.items():
        y = labels[val, task]
        known = y >= 0
        y, p = y[known], p[known]
        aucs = [roc_auc_score(y == c, p[:, c]) for c in np.unique(y) if (y != c).any()]
        if aucs:
            scores.append(float(np.mean(aucs)))
    if not scores:
        raise ValueError("No evaluable validation AUC. Revise the fold setting or use --folds 1.")
    return float(np.mean(scores))


def fit_model(name, records, labels, groups, fit, val, args, seed, path, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(name, args.weights, not args.no_pretrained).to(device)
    residual = isinstance(model, ResidualHierarchicalMRI)
    base = isinstance(model, SharedMRI)
    weights = make_fit_weights(labels, groups, fit, power=0.35 if residual else 0.5)
    if any(not (weights[fit, t] > 0).any() for t in model.tasks):
        raise ValueError("A task has no usable labels in a fitting partition.")
    eligible = fit[(weights[np.ix_(fit, model.tasks)] > 0).any(axis=1)]
    size = args.batch_size
    pretrain(model, records, fit, args.pretrain_epochs, size, device, seed)
    opt = optimizer(model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp, init_scale=512.0)
    best = -float("inf")
    for epoch in range(args.epochs):
        model.train()
        updated = False
        for rows in batches(rng.permutation(eligible), size):
            x = images(records, rows, device)
            if not (base or residual):
                x = gpu_augment(x)
            y = torch.as_tensor(labels[rows], device=device)
            w = torch.as_tensor(weights[rows], device=device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                output = model(x)
            loss = objective(output, y, w, residual=residual, base=base)
            updated |= optimize(model, opt, scaler, loss)
        if not updated:
            raise FloatingPointError("No finite supervised update. Check inputs or run on CPU.")
        scheduler.step()
        if not len(val) and epoch + 1 != args.epochs:
            continue
        score = validation_score(model, records, val, labels, size, device) if len(val) else 0.0
        if score > best:
            best = score
            temp = path.with_suffix(".tmp")
            torch.save({"name": name, "state_dict": model.state_dict()}, temp)
            temp.replace(path)


def run(args):
    if min(args.folds, args.epochs, args.batch_size) < 1 or (args.pretrain_epochs or 0) < 0:
        raise ValueError("Invalid fold, epoch or batch setting.")
    if len(set(args.models)) != len(args.models):
        raise ValueError("Use distinct model names.")
    records = read_manifest(args.manifest)
    labels = np.array([r.labels for r in records], dtype=np.int64)
    groups = np.array([r.group for r in records])
    splits = list(partitions(labels, groups, args.folds, args.seed))
    device = torch.device(args.device)
    dest = Path(args.output)
    if dest.exists() and any(dest.iterdir()):
        raise ValueError("Choose a new or empty output folder for each run.")
    dest.mkdir(parents=True, exist_ok=True)
    for fold, (fit, val) in enumerate(splits):
        verify_disjoint([records[i] for i in fit], [records[i] for i in val])
        for name in args.models:
            print(f"Fitting {name}, split {fold + 1}", flush=True)
            path = dest / f"{name}_fold{fold + 1}.pt"
            fit_model(name, records, labels, groups, fit, val, args, args.seed + fold, path, device)
    (dest / "COMPLETE").write_text("Ready for evaluation.\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=DEFAULT_MODELS)
    p.add_argument("--folds", type=int, default=4)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--pretrain-epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--weights", help="Local ImageNet ResNet-101 state dictionary")
    p.add_argument("--no-pretrained", action="store_true", help="Use random initialization for testing")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(p.parse_args())
