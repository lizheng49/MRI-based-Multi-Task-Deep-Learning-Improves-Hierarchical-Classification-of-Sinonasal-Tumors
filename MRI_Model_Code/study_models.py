"""Image-based research models with masked-sequence pretraining."""

import torch
from torch import nn
from torch.nn import functional as F

from model import CLASS_NAMES, MODEL_SPECS, MultiTaskClassifier, load_resnet101_backbone


FEATURE_WIDTH = 160
TASK_WIDTH = 96
VISUAL_DIMS = 4096
TASKS = range(len(CLASS_NAMES))
BASE_TASKS = {"base_joint": (0, 1, 2), **{f"base_task{i + 1}": (i,) for i in TASKS}}
MODEL_NAMES = (*MODEL_SPECS, *BASE_TASKS, "residual")
DEFAULT_MODELS = ("hierarchical", "single_task1", "single_task2", "single_task3")


def frozen_stem(backbone):
    return nn.Sequential(
        backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
        backbone.layer1, backbone.layer2, backbone.layer3
    ).requires_grad_(False).eval()


def stage3_maps(stem, images):
    seq = images.flatten(0, 1).unsqueeze(1).expand(-1, 3, -1, -1)
    return stem(seq).unflatten(0, (len(images), 3))


class MRIEncoder(nn.Module):
    def __init__(self, layer4, dropout):
        super().__init__()
        self.layer4 = layer4.to(memory_format=torch.channels_last)
        self.projection = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, 256))
        self.modality = nn.Parameter(torch.empty(1, 3, 256))
        nn.init.normal_(self.modality, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model=256, nhead=8, dim_feedforward=512, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.fusion = nn.TransformerEncoder(layer, 3, norm=nn.LayerNorm(256), enable_nested_tensor=False)

    def forward(self, images, masked=None):
        x = images.flatten(0, 1).contiguous(memory_format=torch.channels_last)
        features = self.layer4(x).mean(dim=(-1, -2)).reshape(len(images), 3, 2048)
        tokens = self.projection(features)
        if masked is not None:
            tokens = tokens.masked_fill(F.one_hot(masked, num_classes=3).bool().unsqueeze(-1), 0)
        return self.fusion(tokens + self.modality).mean(dim=1)


class MRIClassifier(nn.Module):
    def __init__(self, encoder, tasks, dropout):
        super().__init__()
        self.encoder = encoder
        self.tasks = tasks
        self.shared = nn.Sequential(nn.Linear(256, 32), nn.LayerNorm(32), nn.GELU(), nn.Dropout(dropout))
        self.heads = nn.ModuleDict({str(task): nn.Linear(32, len(CLASS_NAMES[task])) for task in tasks})
        if len(tasks) == 3:
            self.category_gate = nn.Linear(32 + len(CLASS_NAMES[0]), 32)
            self.subtype_gate = nn.Linear(32 + len(CLASS_NAMES[1]), 32)

    def forward(self, images):
        h = self.shared(self.encoder(images))
        if len(self.tasks) == 1:
            task = self.tasks[0]
            return {task: self.heads[str(task)](h).float()}
        binary = self.heads["0"](h).float()
        h_category = h * torch.sigmoid(self.category_gate(torch.cat((h, binary.softmax(dim=1)), dim=1)))
        category = self.heads["1"](h_category).float()
        h_subtype = h * torch.sigmoid(self.subtype_gate(torch.cat((h, category.softmax(dim=1)), dim=1)))
        return {0: binary, 1: category, 2: self.heads["2"](h_subtype).float()}


class SharedMRI(MRIClassifier):
    """Run the shared-head model directly on MRI patches."""

    def __init__(self, backbone, tasks, dropout=0.5):
        super().__init__(MRIEncoder(backbone.layer4, dropout), tasks, dropout)
        self.stem = frozen_stem(backbone)
        self.reconstruction = nn.Linear(256, 1024)

    def train(self, mode=True):
        super().train(mode)
        self.stem.eval()
        self.encoder.layer4.eval()
        return self

    def masked_loss(self, images):
        x = stage3_maps(self.stem, images)
        hidden = torch.randint(3, (len(x),), device=x.device)
        target = x[torch.arange(len(x), device=x.device), hidden].float().mean(dim=(-1, -2))
        pred = self.reconstruction(self.encoder(x, hidden)).float()
        return (1 - F.cosine_similarity(pred, target.detach())).mean()

    def forward(self, images):
        return super().forward(stage3_maps(self.stem, images))


class ResidualHierarchicalMRI(nn.Module):
    def __init__(self, backbone, dropout=0.25):
        super().__init__()
        self.visual = nn.Sequential(nn.Dropout(0.1), nn.Linear(VISUAL_DIMS, FEATURE_WIDTH),
                                    nn.GELU(), nn.LayerNorm(FEATURE_WIDTH))
        self.stem = frozen_stem(backbone)
        self.layer4 = backbone.layer4.requires_grad_(False).eval()
        self.register_buffer("center", torch.zeros(3, VISUAL_DIMS))
        self.register_buffer("scale", torch.ones(3, VISUAL_DIMS))
        self.tasks = tuple(TASKS)
        self.modality = nn.Parameter(torch.empty(1, 3, FEATURE_WIDTH))
        self.query = nn.Parameter(torch.empty(len(CLASS_NAMES), FEATURE_WIDTH))
        nn.init.normal_(self.modality, std=0.02)
        nn.init.normal_(self.query, std=0.10)
        layer = nn.TransformerEncoderLayer(FEATURE_WIDTH, nhead=8, dim_feedforward=320, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.fusion = nn.TransformerEncoder(layer, 2, norm=nn.LayerNorm(FEATURE_WIDTH), enable_nested_tensor=False)
        self.adapters = nn.ModuleList(nn.Sequential(nn.Linear(2 * FEATURE_WIDTH, TASK_WIDTH), nn.GELU(),
                                                    nn.LayerNorm(TASK_WIDTH), nn.Dropout(dropout)) for _ in TASKS)
        self.readouts = nn.ModuleList(nn.Linear(TASK_WIDTH, len(names)) for names in CLASS_NAMES)
        self.category_context = nn.Linear(2, TASK_WIDTH)
        self.subtype_context = nn.Linear(6, TASK_WIDTH)
        self.reconstruction = nn.Linear(FEATURE_WIDTH, 1024)

    def train(self, mode=True):
        super().train(mode)
        self.stem.eval()
        self.layer4.eval()
        return self

    def visual_maps(self, images):
        x = stage3_maps(self.stem, images)
        # Keeping this path differentiable during attribution also supports a frozen backbone.
        y = self.layer4(x.flatten(0, 1)).reshape(len(x), 3, 2048, -1)
        return torch.cat((x.mean((-2, -1)), x.std((-2, -1), unbiased=False), y.mean(-1)), dim=-1)

    @torch.no_grad()
    def fit_scaling(self, batches):
        """Fit per-modality scaling only on the current fitting partition."""
        total = torch.zeros_like(self.center, dtype=torch.float64)
        squares = torch.zeros_like(total)
        size = 0
        for images in batches:
            z = self.visual_maps(images).double()
            total += z.sum(0)
            squares += z.square().sum(0)
            size += len(z)
        if not size:
            raise ValueError("Cannot fit scaling on empty input.")
        mean = total / size
        self.center.copy_(mean)
        self.scale.copy_((squares / size - mean.square()).clamp_min(0).sqrt().clamp_min(1e-5))

    def standardized(self, x):
        return ((self.visual_maps(x).float() - self.center) / self.scale).clamp(-6, 6)

    def encode(self, visual, available, hidden=None):
        tokens = self.visual(visual)
        excluded = ~available if hidden is None else (~available | F.one_hot(hidden, 3).bool())
        tokens = tokens.masked_fill(excluded.unsqueeze(-1), 0)
        return self.fusion(tokens + self.modality, src_key_padding_mask=~available)

    def masked_loss(self, images):
        z = self.standardized(images)
        available = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device)
        hidden = torch.randint(3, (len(z),), device=z.device)
        pick = torch.arange(len(z), device=z.device)
        encoded = self.encode(z, available, hidden)
        prediction = self.reconstruction(encoded[pick, hidden]).float()
        target = z[pick, hidden, :1024].detach()
        return F.smooth_l1_loss(prediction, target) + 0.2 * (1 - F.cosine_similarity(prediction, target).mean())

    def forward(self, images):
        visual = self.standardized(images)
        available = torch.ones(visual.shape[:2], dtype=torch.bool, device=visual.device)
        if self.training:
            hide = torch.randint(3, (len(visual),), device=visual.device)
            drop = torch.rand(len(visual), device=visual.device) < 0.12
            available &= ~(F.one_hot(hide, 3).bool() & drop[:, None])
        x = self.encode(visual, available)
        core = (x * available.unsqueeze(-1)).sum(dim=1) / available.sum(dim=1, keepdim=True)
        coefficients = torch.einsum("bmd,td->btm", x, self.query) / FEATURE_WIDTH ** 0.5
        coefficients = coefficients.masked_fill(~available.unsqueeze(1), float("-inf")).softmax(dim=-1)
        task_pool = torch.einsum("btm,bmd->btd", coefficients, x)
        embeddings = [self.adapters[i](torch.cat((core, task_pool[:, i]), dim=1)) for i in TASKS]
        binary = self.readouts[0](embeddings[0]).float()
        category_residual = 0.5 * torch.tanh(self.category_context(binary.detach().softmax(dim=1)))
        category = self.readouts[1](embeddings[1] + category_residual).float()
        subtype_residual = 0.5 * torch.tanh(self.subtype_context(category.detach().softmax(dim=1)))
        subtype = self.readouts[2](embeddings[2] + subtype_residual).float()
        return {0: binary, 1: category, 2: subtype}


def build_model(name, weights=None, pretrained=True):
    if name in MODEL_SPECS:
        return MultiTaskClassifier(weights_path=weights, pretrained=pretrained, **MODEL_SPECS[name])
    if name not in MODEL_NAMES:
        raise ValueError("Unknown model.")
    backbone = load_resnet101_backbone(weights, pretrained)
    if name == "residual":
        return ResidualHierarchicalMRI(backbone)
    return SharedMRI(backbone, BASE_TASKS[name])


def load_checkpoint(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(saved["name"], pretrained=False)
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.to(device).eval()
