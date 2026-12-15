"""Load co-registered MRI patches and enforce group-disjoint partitions."""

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


@dataclass(frozen=True)
class Record:
    group: str
    paths: tuple[Path, ...]
    labels: tuple[int, ...]
    hashes: tuple[str, ...]


def parse_label(raw, task):
    value = (raw or "").strip().casefold()
    if value in {"", "na", "n/a", "-1"}:
        return -1
    for index, name in enumerate(CLASS_NAMES[task]):
        if value in {str(index), name.casefold()}:
            return index
    raise ValueError(f"Invalid Task {task + 1} label.")


def fingerprint(path):
    with Image.open(path) as image:
        raw = np.asarray(image.convert("F"), dtype="<f4")
    if not np.isfinite(raw).all() or raw.min() == raw.max():
        raise ValueError("Unreadable or constant image. Check the input triplet.")
    return sha256(str(raw.shape).encode() + raw.tobytes()).hexdigest()


def read_manifest(manifest):
    source = Path(manifest)
    records = []
    owners = {}
    with source.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = ("group", "t1", "t2", "ce", "y1", "y2", "y3")
        if not set(fields).issubset(reader.fieldnames or ()):
            raise ValueError("Required columns: " + ", ".join(fields))
        for row in reader:
            group = (row["group"] or "").strip()
            if not group:
                raise ValueError("Missing group key.")
            paths = tuple(source.parent / (row[c] or "").strip() for c in ("t1", "t2", "ce"))
            if not all(path.is_file() for path in paths):
                raise ValueError("An image path is missing or invalid.")
            labels = tuple(parse_label(row[f"y{i+1}"], i) for i in range(3))
            if labels[2] >= 0 and labels[0] != 1:
                raise ValueError("Task 3 requires a confirmed malignant label in Task 1.")
            hashes = tuple(map(fingerprint, paths))
            if len(set(hashes)) != 3:
                raise ValueError("A sequence is duplicated in a triplet.")
            for key in hashes:
                if owners.setdefault(key, group) != group:
                    raise ValueError("Identical images are assigned to different groups.")
            records.append(Record(group, paths, labels, hashes))
    if not records:
        raise ValueError("Empty manifest.")
    return records


def verify_disjoint(left, right):
    if {r.group for r in left}.intersection(r.group for r in right):
        raise ValueError("Group overlap across partitions.")
    if {h for r in left for h in r.hashes}.intersection(h for r in right for h in r.hashes):
        raise ValueError("Image overlap across partitions.")


def evaluation_records(reference, evaluation):
    records = read_manifest(evaluation)
    verify_disjoint(read_manifest(reference), records)
    if len({r.group for r in records}) != len(records):
        raise ValueError("For paired evaluation use one prespecified exam per group.")
    return records


def patch(path, size=224):
    with Image.open(path) as image:
        plane = image.convert("F")
        w, h = plane.size
        if w != h:
            side = max(w, h)
            square = Image.new("F", (side, side), plane.getextrema()[0])
            square.paste(plane, ((side - w) // 2, (side - h) // 2))
            plane = square
        data = np.asarray(plane.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32)
    return (data - data.mean()) / max(float(data.std()), 1e-6)


def images(records, indices, device):
    batch = np.stack([[patch(p) for p in records[i].paths] for i in indices])
    return torch.from_numpy(batch).to(device)


def gpu_augment(x):
    """Synchronous three-sequence spatial and intensity data augmentation."""
    batch_size = x.shape[0]
    dev = x.device
    for axis in (-1, -2):
        flip = torch.rand(batch_size, 1, 1, 1, device=dev) < 0.5
        x = torch.where(flip, x.flip(axis), x)

    angle = (torch.rand(batch_size, device=dev) - 0.5) * (30.0 * np.pi / 180.0)
    scale = 1.0 + (torch.rand(batch_size, device=dev) - 0.5) * 0.20
    tx = (torch.rand(batch_size, device=dev) - 0.5) * 0.24
    ty = (torch.rand(batch_size, device=dev) - 0.5) * 0.24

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


def make_fit_weights(labels, groups, indices, power=0.5):
    """Balance repeated exams and class frequencies within the fitting partition."""
    output = np.zeros_like(labels, dtype=np.float32)
    for task, names in enumerate(CLASS_NAMES):
        rows = indices[labels[indices, task] >= 0]
        if not len(rows):
            continue
        y = labels[rows, task]
        repeated = Counter(groups[rows])
        w = np.array([1.0 / repeated[g] for g in groups[rows]])
        totals = np.bincount(y, weights=w, minlength=len(names))
        balance = np.maximum(totals, 1e-10) ** (-power)
        balance /= np.average(balance, weights=totals)
        output[rows, task] = w * balance[y]
    return output
