"""Hierarchical multi-task and single-task MRI classification models.

Architecture:
    - Shared ImageNet-pretrained ResNet-101 backbone (stages 1-3 frozen, stage 4 fine-tuned)
    - Sequence projection (2048 -> 256) with learned modality embeddings
    - 2-layer, 8-head Transformer encoder for cross-sequence fusion
    - Task-specific adapters with residual sigmoid cross-task conditioning
"""

from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet101_Weights, resnet101

TASK_NAMES = (
    "Benign vs. malignant tumors",
    "Histopathologic categories",
    "Malignant subtypes",
)

CLASS_NAMES = (
    ("Benign", "Malignant"),
    (
        "Carcinomas",
        "Sinonasal papillomas",
        "Salivary gland tumours",
        "Haematolymphoid proliferations and neoplasia",
        "Soft tissue tumours",
        "Other",
    ),
    (
        "Squamous cell carcinoma",
        "Adenoid cystic carcinoma",
        "Mucosal melanoma",
        "Extranodal NK/T-cell lymphoma",
        "Olfactory neuroblastoma",
        "Other malignant subtypes",
    ),
)

MODEL_SPECS = {
    "hierarchical": {"tasks": (0, 1, 2), "hier": True},
    "parallel": {"tasks": (0, 1, 2), "hier": False},
    "single_task1": {"tasks": (0,), "hier": False},
    "single_task2": {"tasks": (1,), "hier": False},
    "single_task3": {"tasks": (2,), "hier": False},
}


def load_resnet101_backbone(weights_path=None, pretrained=True):
    """Load ResNet-101 from local checkpoint or torchvision ImageNet-1K V2 weights."""
    if weights_path is not None:
        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError("Local backbone weights were not found.")
        backbone = resnet101(weights=None)
        backbone.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return backbone
    weights = ResNet101_Weights.IMAGENET1K_V2 if pretrained else None
    return resnet101(weights=weights)


class MultiSequenceTransformerEncoder(nn.Module):
    """Shared ResNet-101 sequence encoder + Transformer cross-sequence fusion."""

    def __init__(self, weights_path=None, pretrained=True, d_model=256, nhead=8, num_layers=2, dropout=0.2):
        super().__init__()
        bb = load_resnet101_backbone(weights_path=weights_path, pretrained=pretrained)
        # Freeze conv1 through stage 3; fine-tune stage 4 (layer4)
        self.stem = nn.Sequential(bb.conv1, bb.bn1, bb.relu, bb.maxpool, bb.layer1, bb.layer2, bb.layer3)
        self.stem.requires_grad_(False)
        self.stem.eval()
        self.layer4 = bb.layer4

        self.proj = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, d_model), nn.GELU())
        self.mod_emb = nn.Parameter(torch.randn(1, 3, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fusion = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )

    def train(self, mode=True):
        super().train(mode)
        self.stem.eval()
        return self

    def forward(self, x):
        """Encode [B, 3, 224, 224] (T1WI, T2WI, CET1WI) into fused [B, d_model] features."""
        batch_size = x.shape[0]
        seq = x.reshape(batch_size * 3, 1, 224, 224).expand(-1, 3, -1, -1)
        if seq.device.type == "cuda":
            seq = seq.contiguous(memory_format=torch.channels_last)
        with torch.no_grad():
            s = self.stem(seq)
        f = self.layer4(s)
        feat = f.mean(dim=(-1, -2)).reshape(batch_size, 3, 2048)
        tokens = self.proj(feat) + self.mod_emb
        return self.fusion(tokens).mean(dim=1)


class MultiTaskClassifier(nn.Module):
    """Unified classifier supporting hierarchical, parallel multi-task, and single-task variants."""

    def __init__(
        self,
        weights_path=None,
        pretrained=True,
        tasks=(0, 1, 2),
        hier=True,
        d_model=256,
        d_task=128,
        dropout=0.35,
    ):
        super().__init__()
        self.encoder = MultiSequenceTransformerEncoder(
            weights_path=weights_path,
            pretrained=pretrained,
            d_model=d_model,
        )
        self.tasks = tuple(tasks)
        self.hier = bool(hier)
        self.adapters = nn.ModuleDict({
            str(t): nn.Sequential(
                nn.Linear(d_model, d_task),
                nn.LayerNorm(d_task),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            for t in self.tasks
        })
        self.heads = nn.ModuleDict({str(t): nn.Linear(d_task, len(CLASS_NAMES[t])) for t in self.tasks})
        if len(self.tasks) == 3 and self.hier:
            self.gate2 = nn.Linear(d_task + len(CLASS_NAMES[0]), d_task)
            self.gate3 = nn.Linear(d_task + len(CLASS_NAMES[1]), d_task)

    def forward(self, x, return_feat=False):
        f = self.encoder(x)
        if len(self.tasks) == 1:
            t = self.tasks[0]
            out = {t: self.heads[str(t)](self.adapters[str(t)](f)).float()}
            return (out, f.float()) if return_feat else out

        h0 = self.adapters["0"](f)
        z0 = self.heads["0"](h0).float()
        h1_base = self.adapters["1"](f)
        h2_base = self.adapters["2"](f)

        if not self.hier:
            out = {
                0: z0,
                1: self.heads["1"](h1_base).float(),
                2: self.heads["2"](h2_base).float(),
            }
            return (out, f.float()) if return_feat else out

        p0 = F.softmax(z0, dim=1)
        h1 = h1_base * (1.0 + torch.sigmoid(self.gate2(torch.cat([h1_base, p0], dim=1))))
        z1 = self.heads["1"](h1).float()

        p1 = F.softmax(z1, dim=1)
        h2 = h2_base * (1.0 + torch.sigmoid(self.gate3(torch.cat([h2_base, p1], dim=1))))
        z2 = self.heads["2"](h2).float()

        out = {0: z0, 1: z1, 2: z2}
        return (out, f.float()) if return_feat else out
