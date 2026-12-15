"""End-to-end training pipeline for hierarchical multi-task and single-task MRI models."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
import time

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch import nn
from torch.nn import functional as F

from dataset import (
    gpu_augment,
    load_manifest,
    load_triplet_tensors,
    make_fit_weights,
    verify_patient_disjoint,
)
from model import CLASS_NAMES, MODEL_SPECS, MultiTaskClassifier


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_macro_auc(y, probs, num_classes):
    if num_classes == 2:
        return float(roc_auc_score(y, probs[:, 1]))
    aucs = []
    for c in range(num_classes):
        if (y == c).sum() > 0 and (y != c).sum() > 0:
            aucs.append(roc_auc_score((y == c).astype(int), probs[:, c]))
    return float(np.mean(aucs))


def predict_eval(model, imgs_dev, idx, tasks, tta=True, return_feat=False, batch_size=64):
    model.eval()
    preds = {t: [] for t in tasks}
    feats = []
    dev_type = imgs_dev.device.type
    with torch.inference_mode():
        for start in range(0, len(idx), batch_size):
            b = idx[start:start + batch_size]
            x0 = imgs_dev[b].float()
            views = [x0, x0.flip(-1), x0.flip(-2), x0.flip(-1).flip(-2)] if tta else [x0]
            probs_sum = {t: 0.0 for t in tasks}
            for vi, xv in enumerate(views):
                with torch.amp.autocast(dev_type, dtype=torch.float16, enabled=(dev_type == "cuda")):
                    res = model(xv, return_feat=(return_feat and vi == 0))
                if return_feat and vi == 0:
                    out, feat0 = res
                    feats.append(feat0.cpu().numpy())
                else:
                    out = res[0] if isinstance(res, tuple) else res
                for t in tasks:
                    probs_sum[t] = probs_sum[t] + F.softmax(out[t], dim=1)
            for t in tasks:
                preds[t].append((probs_sum[t] / len(views)).cpu().numpy())
    out_p = {t: np.concatenate(preds[t]) for t in tasks}
    if return_feat:
        return out_p, np.concatenate(feats)
    return out_p


def train_one_model(
    imgs_dev,
    labels_np,
    patients_np,
    train_idx,
    val_idx,
    tasks,
    hier,
    weights_path=None,
    pretrained=True,
    epochs=12,
    batch_size=32,
    seed=42,
    loss_weights=(1.0, 1.0, 1.0),
    ckpt_path=None,
):
    set_seed(seed)
    device = imgs_dev.device
    fit_w = make_fit_weights(labels_np, patients_np, train_idx)
    eligible = train_idx[(labels_np[np.ix_(train_idx, tasks)] >= 0).any(axis=1)]
    labels_dev = torch.from_numpy(labels_np).to(device)
    weights_dev = torch.from_numpy(fit_w).to(device)

    model = MultiTaskClassifier(
        weights_path=weights_path,
        pretrained=pretrained,
        tasks=tasks,
        hier=hier,
    ).to(device)
    if device.type == "cuda":
        model.encoder = model.encoder.to(memory_format=torch.channels_last)

    bb_params = list(model.encoder.layer4.parameters())
    bb_set = set(bb_params) | set(model.encoder.stem.parameters())
    head_params = [p for p in model.parameters() if p not in bb_set]
    optimizer = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": 1.0e-4},
            {"params": head_params, "lr": 6.0e-4},
        ],
        weight_decay=2.0e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = -1.0
    best_state = None
    best_ep = 0
    rng = np.random.default_rng(seed)
    t0 = time.monotonic()

    for ep in range(1, epochs + 1):
        model.train()
        model.encoder.stem.eval()
        perm = rng.permutation(eligible)
        for start in range(0, len(perm), batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            x = gpu_augment(imgs_dev[idx].float())
            y = labels_dev[idx]
            w = weights_dev[idx]
            denoms = w.sum(dim=0)
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                out = model(x)
            loss = torch.zeros((), device=device)
            for t, z in out.items():
                if denoms[t] > 0:
                    m = y[:, t] >= 0
                    if m.any():
                        ce = F.cross_entropy(z[m], y[m, t], reduction="none", label_smoothing=0.05)
                        loss = loss + loss_weights[t] * (ce * w[m, t]).sum() / (denoms[t] + 1e-6)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        preds = predict_eval(model, imgs_dev, val_idx, tasks, tta=False)
        yv = labels_np[val_idx]
        aucs = []
        for t in tasks:
            m = yv[:, t] >= 0
            if m.any():
                aucs.append(compute_macro_auc(yv[m, t], preds[t][m], len(CLASS_NAMES[t])))
        score = float(np.mean(aucs))
        if score > best_score:
            best_score = score
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    if ckpt_path is not None:
        Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": best_state, "best_ep": best_ep, "best_val_auc": best_score}, ckpt_path)
    print(f"    finished in {time.monotonic() - t0:.1f}s (best_ep={best_ep}, val_auc={best_score:.4f})")
    return model, best_ep, best_score


def run_training(
    manifest_csv,
    image_root,
    output_dir,
    models_to_run=("hierarchical", "single_task1", "single_task2", "single_task3"),
    n_splits=5,
    epochs=12,
    batch_size=32,
    seed=42,
    weights_path=None,
    pretrained=True,
):
    out_dir = Path(output_dir)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cases = load_manifest(manifest_csv, image_root=image_root)
    dev_cases = [c for c in cases if c.cohort in ("train", "dev", "development")]
    eval_cohorts = sorted({c.cohort for c in cases if c.cohort not in ("train", "dev", "development")})
    eval_cases_by_cohort = {coh: [c for c in cases if c.cohort == coh] for coh in eval_cohorts}

    for coh, ec in eval_cases_by_cohort.items():
        verify_patient_disjoint(dev_cases, ec)

    dev_imgs = torch.from_numpy(load_triplet_tensors(dev_cases, pad_square=True)).to(device)
    dev_labels = np.array([c.labels for c in dev_cases], dtype=np.int64)
    dev_patients = np.array([c.patient_id for c in dev_cases])

    strat_key = np.array([f"{l[0]}_{l[1]}_{l[2]}" for l in dev_labels])
    cnt = Counter(strat_key)
    strat_y = np.array([k if cnt[k] >= n_splits else f"{l[0]}" for k, l in zip(strat_key, dev_labels)])
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(sgkf.split(np.zeros(len(dev_cases)), strat_y, dev_patients))

    oof_data = {"case_ids": np.array([c.case_id for c in dev_cases]), "labels": dev_labels}
    eval_tensors = {
        coh: torch.from_numpy(load_triplet_tensors(ec, pad_square=True)).to(device)
        for coh, ec in eval_cases_by_cohort.items()
    }
    eval_outputs = {
        coh: {
            "case_ids": np.array([c.case_id for c in ec]),
            "labels": np.array([c.labels for c in ec], dtype=np.int64),
        }
        for coh, ec in eval_cases_by_cohort.items()
    }

    cv_summary = []
    for name in models_to_run:
        spec = MODEL_SPECS[name]
        tasks, hier = spec["tasks"], spec["hier"]
        oof_probs = {t: np.zeros((len(dev_cases), len(CLASS_NAMES[t])), dtype=np.float32) for t in tasks}
        coh_probs = {coh: {t: [] for t in tasks} for coh in eval_cohorts}

        print(f"\n=== Training {n_splits}-fold {name} ===")
        for fi, (tr_idx, va_idx) in enumerate(folds):
            ckpt_path = ckpt_dir / f"{name}_fold{fi}.pt"
            model, best_ep, best_val = train_one_model(
                dev_imgs,
                dev_labels,
                dev_patients,
                tr_idx,
                va_idx,
                tasks=tasks,
                hier=hier,
                weights_path=weights_path,
                pretrained=pretrained,
                epochs=epochs,
                batch_size=batch_size,
                seed=seed + fi,
                ckpt_path=ckpt_path,
            )
            va_p = predict_eval(model, dev_imgs, va_idx, tasks, tta=True)
            for t in tasks:
                oof_probs[t][va_idx] = va_p[t]

            for coh in eval_cohorts:
                ep = predict_eval(model, eval_tensors[coh], np.arange(len(eval_cases_by_cohort[coh])), tasks, tta=True)
                for t in tasks:
                    coh_probs[coh][t].append(ep[t])

            cv_summary.append({"model": name, "fold": fi, "best_ep": best_ep, "best_val_auc": best_val})

        for t in tasks:
            oof_data[f"{name}_{t + 1}"] = oof_probs[t]
            for coh in eval_cohorts:
                eval_outputs[coh][f"{name}_{t + 1}"] = np.mean(coh_probs[coh][t], axis=0)

    np.savez_compressed(out_dir / "oof_predictions.npz", **oof_data)
    for coh, payload in eval_outputs.items():
        np.savez_compressed(out_dir / f"{coh}_predictions.npz", **payload)
    (out_dir / "cv_summary.json").write_text(json.dumps(cv_summary, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description="Train hierarchical multi-task and single-task MRI models.")
    p.add_argument("--manifest", default="data/manifest.csv", help="Path to cohort manifest CSV.")
    p.add_argument("--image-root", default=None, help="Root folder for relative image paths in manifest.")
    p.add_argument("--output-dir", default="outputs", help="Directory for checkpoints and predictions.")
    p.add_argument(
        "--models",
        nargs="+",
        default=["hierarchical", "single_task1", "single_task2", "single_task3"],
        choices=list(MODEL_SPECS.keys()),
    )
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--weights", default=None, help="Optional local ResNet-101 checkpoint path.")
    p.add_argument("--no-pretrained", action="store_true")
    args = p.parse_args()

    run_training(
        manifest_csv=args.manifest,
        image_root=args.image_root,
        output_dir=args.output_dir,
        models_to_run=tuple(args.models),
        n_splits=args.folds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        weights_path=args.weights,
        pretrained=not args.no_pretrained,
    )


if __name__ == "__main__":
    main()
