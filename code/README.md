# MRI-based Hierarchical Multi-Task Deep Learning for Sinonasal Tumors

Reference PyTorch implementation for **MRI-based Hierarchical Multi-Task Deep Learning Improves Classification of Sinonasal Tumors in Adults**.

## Overview

The framework takes co-registered multiparametric MRI slices (**T1WI**, **T2WI**, and **CET1WI**) and performs automated tumor segmentation followed by end-to-end hierarchical classification across three diagnostic tasks defined according to the 5th edition (2022) WHO Classification of Nasal, Paranasal, and Skull Base Tumors:

1. **Task 1**: Benign vs. malignant differentiation (`2` classes)
2. **Task 2**: Histopathologic categorization (`5` major categories + `Other`)
3. **Task 3**: Malignant subtyping (`5` major malignant subtypes + `Other malignant subtypes`)

### Model Architecture (`model.py`)
- **Shared Backbone**: ImageNet-pretrained ResNet-101 per MRI sequence (stages 1–3 frozen, stage 4 fine-tuned; 2,048-d representation).
- **Cross-Sequence Transformer Fusion**: Linear projection to 256 dimensions, learned modality embeddings, and a 2-layer, 8-head Transformer encoder.
- **Task Adapters & Cross-Task Conditioning**: Task-specific 128-d residual adapters with differentiable residual sigmoid gates (`gate2`, `gate3`) propagating upstream Task 1/2 probabilities into downstream tasks (`hier=True`).
- **Matched Single-Task Comparators**: Identical three-sequence ResNet-101 + Transformer architecture trained independently per task (`hier=False`) without cross-task sharing or gating.

## Repository Structure

```text
.
├── model.py          # ResNet-101 + Transformer fusion & hierarchical multi-task / single-task heads
├── dataset.py        # Manifest loader, patient-disjoint guard, 224x224 preprocessing, augmentation, weighting
├── train.py          # Patient-grouped cross-validation training (1:1:1 CE loss, label smoothing, 4-view TTA)
├── evaluate.py       # Stratified bootstrap CIs, calibration (ECE, slope/intercept), Holm-adjusted comparisons
├── gradcam.py        # Stage-4 Grad-CAM visualization & progressive pixel-deletion faithfulness testing
├── segmentation.py   # 2D U-Net tumor segmentation model & Dice / mIoU metrics
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Input Data Format

Prepare a CSV manifest (no patient identifiers or clinical data are included in this repository) with the following columns:

```csv
case_id,patient_id,cohort,t1_path,t2_path,ce_path,label_task1,label_task2,label_task3
CASE_001,PT_001,train,t1/CASE_001.png,t2/CASE_001.png,ce/CASE_001.png,Malignant,Carcinomas,Squamous cell carcinoma
```

- `cohort`: `train` (development set) or evaluation cohort tag (e.g., `internal`, `external`, `prospective`).
- Missing downstream task labels (e.g., `label_task3` for benign lesions) should be left blank or marked `NA`.

## Usage

### 1. Train Hierarchical Multi-Task & Matched Single-Task Models
```bash
python train.py --manifest data/manifest.csv --image-root data/images --output-dir outputs
```

### 2. Evaluate Predictions & Paired Comparisons
```bash
python evaluate.py --predictions outputs/test_predictions.npz --output-dir outputs/eval
```

### 3. Quantitative Grad-CAM & Pixel-Deletion Analysis
```bash
python gradcam.py \
  --manifest data/manifest.csv \
  --image-root data/images \
  --cohort test \
  --ckpt-mt outputs/checkpoints/hierarchical_fold0.pt \
  --ckpt-st outputs/checkpoints/single_task1_fold0.pt \
  --output-csv outputs/gradcam_quant.csv
```

## Data Availability

De-identified clinical imaging data cannot be publicly distributed due to institutional ethical restrictions and patient privacy regulations, and may be requested from the corresponding author upon reasonable request with institutional approval.
