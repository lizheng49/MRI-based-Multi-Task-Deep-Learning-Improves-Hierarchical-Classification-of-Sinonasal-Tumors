"""Offline tests using synthetic tensors only."""

import gc
import numpy as np
from sklearn.metrics import roc_auc_score
import torch

from evaluate import holm_adjust, summarize
from model import CLASS_NAMES
from segmentation import UNet2D, segmentation_metrics
from study_models import MODEL_NAMES, build_model


def check_models():
    torch.manual_seed(7)
    with torch.inference_mode():
        x = torch.randn(1, 3, 224, 224)
        for name in MODEL_NAMES:
            model = build_model(name, pretrained=False).eval()
            outputs = model(x)
            assert tuple(outputs) == tuple(model.tasks)
            for task, scores in outputs.items():
                assert scores.shape == (len(x), len(CLASS_NAMES[task]))
                assert torch.isfinite(scores).all()
            del model, outputs
            gc.collect()
        plane = torch.randn(1, 1, 64, 64)
        mask = UNet2D(base_channels=4).eval()(plane)
        assert mask.shape == plane.shape
        assert np.isfinite(segmentation_metrics(mask, plane > 0)).all()


def check_metrics():
    truth = np.array([0, 1, 0, 1])
    score = np.array([0.1, 0.6, 0.6, 0.8])
    p = np.column_stack((1 - score, score))
    labels = np.column_stack((truth, -np.ones_like(truth), -np.ones_like(truth)))
    estimates, pairs = summarize(labels, {"hierarchical": {0: p}, "single_task1": {0: p}}, replicates=32)
    assert np.isclose(estimates[0]["macro_auc"], roc_auc_score(truth, score))
    assert pairs[0]["delta_macro_auc"] == 0
    assert pairs[0]["accuracy_holm"] == 1
    assert np.allclose(holm_adjust([0.03, 0.01, 0.2]), [0.06, 0.03, 0.2])


if __name__ == "__main__":
    torch.set_num_threads(min(4, torch.get_num_threads()))
    check_metrics()
    check_models()
    print("Offline checks passed.")
