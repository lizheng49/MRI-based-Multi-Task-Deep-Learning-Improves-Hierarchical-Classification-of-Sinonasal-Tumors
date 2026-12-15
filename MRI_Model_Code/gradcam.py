"""Compare two individual checkpoints by stage-4 Grad-CAM and spatial deletion."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
import torch
from torch.nn import functional as F

from dataset import evaluation_records, images
from study_models import load_checkpoint


FRACTIONS = (0.10, 0.20, 0.30, 0.50)


def compute_cam_and_deletion(model, image, target_class):
    """Attribute Task 1 to the full triplet and occlude matching locations across sequences."""
    if image.ndim != 4 or tuple(image.shape[:2]) != (1, 3):
        raise ValueError("Expected a single MRI triplet.")
    model.eval()
    activation = []
    encoder = getattr(model, "encoder", model)
    handle = encoder.layer4[-1].register_forward_hook(lambda module, inputs, output: activation.append(output))
    try:
        with torch.enable_grad():
            x = image.detach().requires_grad_(True)
            logits = model(x)[0]
            scores = logits.softmax(dim=1)
            baseline = float(scores[0, target_class].detach())
            feature = activation[0]
            gradients, = torch.autograd.grad(logits[0, target_class], feature)
    finally:
        handle.remove()
    weights = gradients.mean(dim=(-1, -2), keepdim=True)
    maps = F.relu((weights * feature.detach()).sum(1, keepdim=True))
    cam = F.interpolate(maps, size=image.shape[-2:], mode="bilinear", align_corners=False).mean((0, 1))
    if not torch.isfinite(cam).all():
        raise FloatingPointError("Non-finite saliency.")
    cam = cam / cam.max().clamp_min(1e-8)
    h, w = cam.shape
    central = cam[h // 4:3 * h // 4, w // 4:3 * w // 4]
    core = float(central.sum() / cam.sum().clamp_min(1e-8))
    order = torch.argsort(cam.flatten(), descending=True, stable=True)
    result = {"core_energy_fraction": core}
    with torch.inference_mode():
        for fraction in FRACTIONS:
            mask = torch.ones_like(cam).flatten()
            mask[order[:int(fraction * mask.numel())]] = 0
            masked = image * mask.reshape(1, 1, h, w)
            probability = float(model(masked)[0].softmax(dim=1)[0, target_class])
            result[f"drop_{int(fraction * 100)}pct"] = baseline - probability
    return cam.cpu().numpy(), result


def paired_rows(first, second):
    for metric in first[0]:
        u, v = (np.array([item[metric] for item in data]) for data in (first, second))
        p = 1.0 if np.allclose(u, v, rtol=0, atol=0) else (
            float(wilcoxon(u, v).pvalue) if len(u) > 1 else None
        )
        yield [metric, u.mean(), u.std(), v.mean(), v.std(), p]


def run(args):
    device = torch.device(args.device)
    records = evaluation_records(args.reference, args.manifest)
    joint = load_checkpoint(args.joint, device)
    single = load_checkpoint(args.single, device)
    if tuple(joint.tasks) != (0, 1, 2) or tuple(single.tasks) != (0,):
        raise ValueError("Provide one multi-task checkpoint and one binary single-task checkpoint.")
    left, right = [], []
    for i, record in enumerate(records):
        if record.labels[0] < 0:
            continue
        image = images(records, [i], device)
        for model, target in ((joint, left), (single, right)):
            _, values = compute_cam_and_deletion(model, image, record.labels[0])
            target.append(values)
    if not left:
        raise ValueError("Task 1 labels are required.")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "joint_mean", "joint_sd", "single_mean", "single_sd", "paired_p"])
        writer.writerows(paired_rows(left, right))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--joint", required=True)
    p.add_argument("--single", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(p.parse_args())
