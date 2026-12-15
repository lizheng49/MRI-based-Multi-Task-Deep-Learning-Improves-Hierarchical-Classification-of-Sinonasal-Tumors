# Multiparametric MRI classification of sinonasal tumors

This source package contains image-only reference implementations. It covers the model families and evaluation methods below. It does not reproduce the full study ensemble or certify the numerical results of the manuscript. Use it for research.

## What is included

| File | Purpose |
| --- | --- |
| `model.py` | ResNet-101, sequence fusion, task adapters, sigmoid conditioning and independent heads |
| `study_models.py` | Shared-head and residual models, masked-sequence pretraining and checkpoint loading |
| `dataset.py` | Input validation, image preprocessing, synchronized augmentation and partition checks |
| `train.py` | Grouped cross-validation, supervised fitting, optional pretraining and full-data refitting |
| `evaluate.py` | Fold averaging, discrimination, calibration, confidence intervals and paired comparisons |
| `gradcam.py` | Task 1 activation maps and paired deletion tests for individual checkpoints |
| `segmentation.py` | Standalone two-dimensional U-Net and Dice and IoU calculations |
| `check.py` | Offline checks with generated tensors |

## Setup

Use Python 3.10 or later. Install a compatible PyTorch and TorchVision pair for your CPU or GPU. From this directory, run

```bash
python -m pip install -r requirements.txt
python -B check.py
```

The offline check uses random initialization. For fitting, the default backbone uses TorchVision ImageNet-1K V2 weights. To work offline, pass `--weights` with a local ResNet-101 state dictionary. The option `--no-pretrained` is for software tests.

## Input contract

Supply your own CSV manifests. Each row describes an aligned triplet of tumor-centered, single-channel T1-weighted, T2-weighted and contrast-enhanced T1-weighted patches. Registration and cropping precede classification. The U-Net module can be used separately.

```csv
group,t1,t2,ce,y1,y2,y3
```

Use an opaque grouping key that remains stable across repeated examinations. Use local paths relative to the manifest or absolute paths. Each patch is square-padded, resized to 224 × 224 and standardized separately. Duplicate images across groups and constant inputs are rejected.

| Field | Meaning |
| --- | --- |
| `y1` | Benign (0) or malignant (1) |
| `y2` | Histopathologic category, including the residual category |
| `y3` | Malignant subtype, restricted to confirmed malignant tumors |

Labels may be zero-based indices or class names from `CLASS_NAMES` in `model.py`. Leave an unavailable target blank or use `NA`. The supervised objective masks missing labels. Use one prespecified examination per independent group for evaluation.

## Model options

The default set comprises `hierarchical` and `single_task1`, `single_task2`, `single_task3`. These share the same sequence encoder design. Each single-task network is fitted independently. Add `parallel` for a joint model without cross-task conditioning.

The alternative shared-head family comprises `base_joint` and `base_task1`, `base_task2`, `base_task3`. Its encoder supports masked-sequence reconstruction. The `residual` model uses a frozen visual backbone, sequence attention, bounded additive projections of detached upstream probabilities and an auxiliary ranking loss. The latter model can be compared with the independent `base_task` models. This comparison evaluates complete configurations.

## Run

Use a new output directory for each fit. The following paths are placeholders for local inputs and outputs.

```bash
python -B train.py --manifest inputs/fit.csv --output work/models --folds 4
python -B evaluate.py --reference inputs/fit.csv --manifest inputs/eval.csv --checkpoints work/models --output work/metrics
python -B gradcam.py --reference inputs/fit.csv --manifest inputs/eval.csv --joint work/models/hierarchical_fold1.pt --single work/models/single_task1_fold1.pt --output work/deletion.csv
```

For an alternative fit with masked-sequence pretraining, use matching model names for fitting and evaluation.

```bash
python -B train.py --manifest inputs/fit.csv --output work/alternative --models base_joint residual base_task1 base_task2 base_task3 --folds 4
python -B evaluate.py --reference inputs/fit.csv --manifest inputs/eval.csv --checkpoints work/alternative --output work/alternative_metrics --models base_joint residual base_task1 base_task2 base_task3
```

Use `--folds 1` for a fixed-epoch refit with no validation-based selection. Otherwise, the validation score averages the available one-vs-rest AUCs within each task and then across tasks. All requested models share the same grouped folds. Set `--batch-size` to suit available memory. Each command supports `--help`.

## Evaluation

Always supply the original fitting manifest as `--reference` for overlap checks. Evaluation and attribution are separate from fitting. The evaluator averages probabilities across saved folds and four flip views. Use `--no-tta` to disable flip averaging.

- `metrics.csv` reports aggregate classification metrics with class-stratified bootstrap intervals and binary calibration statistics. Full macro- and micro-AUCs are omitted when a reference class is absent.
- `paired_comparison.csv` is written when a joint model and its comparator are available. It reports paired differences, centered bootstrap tests for macro-AUC and two-sided exact McNemar tests for accuracy. Holm adjustment is applied separately by outcome and joint model.
- The Grad-CAM command compares one pair of checkpoints. It ranks locations by sequence-averaged activation and masks the same locations on all sequences. The core is the central half of each image dimension. The command exports aggregate measures only. The Python function `compute_cam_and_deletion` also returns the normalized activation map in memory.

Manifests, images, fitted weights and prediction files are not distributed. Keep generated checkpoints and local inputs separate from the source package.
