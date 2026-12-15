"""Grad-CAM visualization and quantitative pixel-deletion faithfulness testing."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
import torch
from torch.nn import functional as F

from dataset import load_manifest, load_triplet_tensors
from model import MultiTaskClassifier


def compute_cam_and_deletion(model, task_id, img_tensor, target_class, fracs=(0.10, 0.20, 0.30, 0.50)):
    """Compute stage-4 Grad-CAM overlay, central 50% core energy fraction, and pixel-deletion probability drops."""
    acts, grads = [], []
    target_layer = model.encoder.layer4[-1]
    h1 = target_layer.register_forward_hook(lambda m, inp, out: acts.append(out))
    h2 = target_layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))

    x = img_tensor.clone().detach().requires_grad_(True)
    out = model(x)
    score = out[task_id][0, target_class]
    model.zero_grad(set_to_none=True)
    score.backward()
    h1.remove()
    h2.remove()

    A = acts[0].detach()
    G = grads[0].detach()
    weights = G.mean(dim=(-1, -2), keepdim=True)
    cam = F.relu((weights * A).sum(dim=1, keepdim=True))
    cam_up = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False).squeeze(1)
    cam_avg = cam_up.mean(dim=0)
    if cam_avg.max() > 0:
        cam_avg = cam_avg / cam_avg.max()

    total_e = float(cam_avg.sum()) + 1e-8
    core_e = float(cam_avg[56:168, 56:168].sum()) / total_e

    with torch.inference_mode():
        p_orig = float(F.softmax(model(img_tensor)[task_id], dim=1)[0, target_class])
        flat = cam_avg.flatten()
        order = torch.argsort(flat, descending=True)
        drops = {}
        for frac in fracs:
            k = int(frac * flat.numel())
            mask = torch.ones_like(flat)
            mask[order[:k]] = 0.0
            x_del = img_tensor * mask.view(1, 1, 224, 224)
            p_del = float(F.softmax(model(x_del)[task_id], dim=1)[0, target_class])
            drops[frac] = p_orig - p_del

    return cam_avg.cpu().numpy(), core_e, p_orig, drops


def run_deletion_study(manifest_csv, image_root, cohort, ckpt_mt, ckpt_st, output_csv, weights_path=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cases = [c for c in load_manifest(manifest_csv, image_root=image_root) if c.cohort == cohort.lower()]
    imgs = torch.from_numpy(load_triplet_tensors(cases, pad_square=True)).to(device)
    labels = np.array([c.labels for c in cases], dtype=np.int64)

    mt_model = MultiTaskClassifier(weights_path=weights_path, pretrained=False, tasks=(0, 1, 2), hier=True).to(device)
    mt_model.load_state_dict(torch.load(ckpt_mt, map_location="cpu", weights_only=True)["state_dict"])
    mt_model.eval()

    st_model = MultiTaskClassifier(weights_path=weights_path, pretrained=False, tasks=(0,), hier=False).to(device)
    st_model.load_state_dict(torch.load(ckpt_st, map_location="cpu", weights_only=True)["state_dict"])
    st_model.eval()

    fracs = (0.10, 0.20, 0.30, 0.50)
    mt_cores, st_cores = [], []
    mt_drops = {f: [] for f in fracs}
    st_drops = {f: [] for f in fracs}

    for i in range(len(cases)):
        y = int(labels[i, 0])
        if y < 0:
            continue
        x = imgs[i:i + 1].float()
        _, mc, _, md = compute_cam_and_deletion(mt_model, 0, x, y, fracs=fracs)
        _, sc, _, sd = compute_cam_and_deletion(st_model, 0, x, y, fracs=fracs)
        mt_cores.append(mc)
        st_cores.append(sc)
        for f in fracs:
            mt_drops[f].append(md[f])
            st_drops[f].append(sd[f])

    _, p_core = wilcoxon(mt_cores, st_cores)
    rows = [{
        "metric": "core_activation_energy_fraction",
        "multi_task_mean": float(np.mean(mt_cores)),
        "multi_task_sd": float(np.std(mt_cores)),
        "single_task_mean": float(np.mean(st_cores)),
        "single_task_sd": float(np.std(st_cores)),
        "wilcoxon_p": float(p_core),
    }]
    for f in fracs:
        _, pv = wilcoxon(mt_drops[f], st_drops[f])
        rows.append({
            "metric": f"deletion_prob_drop_{int(f * 100)}pct",
            "multi_task_mean": float(np.mean(mt_drops[f])),
            "multi_task_sd": float(np.std(mt_drops[f])),
            "single_task_mean": float(np.mean(st_drops[f])),
            "single_task_sd": float(np.std(st_drops[f])),
            "wilcoxon_p": float(pv),
        })

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description="Quantitative Grad-CAM and pixel-deletion evaluation.")
    p.add_argument("--manifest", default="data/manifest.csv")
    p.add_argument("--image-root", default=None)
    p.add_argument("--cohort", default="test")
    p.add_argument("--ckpt-mt", required=True, help="Multi-task checkpoint path.")
    p.add_argument("--ckpt-st", required=True, help="Single-task Task-1 checkpoint path.")
    p.add_argument("--output-csv", default="outputs/gradcam_quant.csv")
    p.add_argument("--weights", default=None)
    args = p.parse_args()
    run_deletion_study(args.manifest, args.image_root, args.cohort, args.ckpt_mt, args.ckpt_st, args.output_csv, args.weights)


if __name__ == "__main__":
    main()
