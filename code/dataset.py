"""Generic dataset loading, 224x224 MRI preprocessing, augmentation, and sample weighting."""

from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from model import CLASS_NAMES

LABEL_TO_INDEX = [{name: i for i, name in enumerate(names)} for names in CLASS_NAMES]


@dataclass(frozen=True)
class CaseRecord:
    case_id: str
    patient_id: str
    cohort: str
    labels: tuple[int, int, int]
    paths: tuple[Path, Path, Path]
    pixel_hashes: tuple[str, str, str]


def _file_sha256(path):
    with Path(path).open("rb") as fh:
        return sha256(fh.read()).hexdigest()


def _parse_label(raw, task_idx):
    val = (raw or "").strip()
    if not val or val.upper() == "NA":
        return -1
    if val.isdigit():
        idx = int(val)
        if 0 <= idx < len(CLASS_NAMES[task_idx]):
            return idx
    if val in LABEL_TO_INDEX[task_idx]:
        return LABEL_TO_INDEX[task_idx][val]
    raise ValueError(f"Unrecognized label {val!r} for Task {task_idx + 1}.")


def load_manifest(manifest_csv, image_root=None):
    """Read a CSV manifest with columns:
    case_id, patient_id, cohort, t1_path, t2_path, ce_path, label_task1, label_task2, label_task3.
    """
    manifest_path = Path(manifest_csv)
    root = Path(image_root) if image_root is not None else manifest_path.parent
    cases = []
    seen_ids = set()

    with manifest_path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"case_id", "patient_id", "cohort", "t1_path", "t2_path", "ce_path", "label_task1", "label_task2", "label_task3"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest missing required columns: {sorted(missing)}")

        for row in reader:
            cid = row["case_id"].strip()
            pid = row["patient_id"].strip()
            cohort = row["cohort"].strip().lower()
            if not cid or cid in seen_ids:
                raise ValueError(f"Blank or duplicate case_id: {cid!r}")
            seen_ids.add(cid)

            paths = []
            hashes = []
            for col in ("t1_path", "t2_path", "ce_path"):
                p = Path(row[col].strip())
                if not p.is_absolute():
                    p = root / p
                if not p.is_file():
                    raise FileNotFoundError(f"Image file not found: {p}")
                paths.append(p)
                hashes.append(_file_sha256(p))

            labels = (
                _parse_label(row["label_task1"], 0),
                _parse_label(row["label_task2"], 1),
                _parse_label(row["label_task3"], 2),
            )
            cases.append(CaseRecord(cid, pid, cohort, labels, tuple(paths), tuple(hashes)))
    return cases


def verify_patient_disjoint(train_cases, eval_cases):
    """Ensure strict patient-level and pixel-level separation between training and evaluation sets."""
    train_pts = {c.patient_id for c in train_cases}
    eval_pts = {c.patient_id for c in eval_cases}
    overlap_pts = train_pts & eval_pts
    if overlap_pts:
        raise ValueError(f"Patient leakage detected across splits ({len(overlap_pts)} shared patients).")

    train_pix = {h for c in train_cases for h in c.pixel_hashes}
    eval_pix = {h for c in eval_cases for h in c.pixel_hashes}
    overlap_pix = train_pix & eval_pix
    if overlap_pix:
        raise ValueError(f"Image hash overlap detected across splits ({len(overlap_pix)} images).")


def load_triplet_tensors(cases, pad_square=True, size=224):
    """Load T1WI/T2WI/CET1WI triplets with aspect-preserving square padding and per-sequence z-score normalization."""
    arr = np.empty((len(cases), 3, size, size), dtype=np.float16)
    for i, case in enumerate(cases):
        for m, path in enumerate(case.paths):
            with Image.open(path) as im:
                im_f = im.convert("F")
                if pad_square:
                    w, h = im_f.size
                    s = max(w, h)
                    bg = float(np.asarray(im_f).min())
                    canvas = Image.new("F", (s, s), bg)
                    canvas.paste(im_f, ((s - w) // 2, (s - h) // 2))
                    im_f = canvas
                img = np.asarray(im_f.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32)
            mu = float(img.mean())
            sd = max(float(img.std()), 1e-6)
            arr[i, m] = ((img - mu) / sd).astype(np.float16)
    return arr


def gpu_augment(x):
    """Synchronous three-sequence spatial and intensity data augmentation."""
    batch_size = x.shape[0]
    dev = x.device
    if torch.rand(1, device=dev).item() < 0.5:
        x = x.flip(-1)
    if torch.rand(1, device=dev).item() < 0.5:
        x = x.flip(-2)

    angle = (torch.rand(batch_size, device=dev) - 0.5) * (30.0 * np.pi / 180.0)
    scale = 1.0 + (torch.rand(batch_size, device=dev) - 0.5) * 0.20
    tx = (torch.rand(batch_size, device=dev) - 0.5) * 0.12
    ty = (torch.rand(batch_size, device=dev) - 0.5) * 0.12

    cos_a = torch.cos(angle) / scale
    sin_a = torch.sin(angle) / scale
    theta = torch.stack(
        [
            torch.stack([cos_a, -sin_a, tx], dim=-1),
            torch.stack([sin_a, cos_a, ty], dim=-1),
        ],
        dim=1,
    )
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

    gain = 1.0 + (torch.rand(batch_size, 3, 1, 1, device=dev) - 0.5) * 0.25
    bias = (torch.rand(batch_size, 3, 1, 1, device=dev) - 0.5) * 0.20
    return x * gain + bias + torch.randn_like(x) * 0.03


def make_fit_weights(labels_np, patients_np, train_idx):
    """Weight each examination by inverse patient count and inverse square root of class frequency."""
    fit_w = np.zeros_like(labels_np, dtype=np.float32)
    for t, names in enumerate(CLASS_NAMES):
        idx = train_idx[labels_np[train_idx, t] >= 0]
        if len(idx) == 0:
            continue
        y = labels_np[idx, t]
        rep = Counter(patients_np[idx])
        sw = np.array([1.0 / rep[p] for p in patients_np[idx]], dtype=np.float32)
        tot = np.bincount(y, weights=sw, minlength=len(names))
        cw = np.sqrt(1.0 / np.maximum(tot, 1e-6))
        if tot.sum() > 0:
            cw /= np.average(cw, weights=tot)
        fit_w[idx, t] = sw * cw[y]
    return fit_w
