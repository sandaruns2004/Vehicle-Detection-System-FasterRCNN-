"""Portable CPU/CUDA loading for saved Faster R-CNN ResNet-50 FPN checkpoints."""

from pathlib import Path
import torch
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.ops.misc import FrozenBatchNorm2d


def resolve_device(preferred: str | None = None) -> torch.device:
    """Resolve torch.device safely, falling back to CPU when CUDA is unavailable."""
    if preferred in {"cpu", "cuda"}:
        if preferred == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_detector(checkpoint_path: str | Path, device: str | torch.device | None = None) -> tuple[FasterRCNN, torch.device, int]:
    """Load a saved Faster R-CNN checkpoint offline without downloading pretrained weights.

    Returns (model, device, num_classes).
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    target_device = device if isinstance(device, torch.device) else resolve_device(device)
    state_dict = torch.load(path, map_location="cpu", weights_only=True)

    cls_key = "roi_heads.box_predictor.cls_score.weight"
    if cls_key not in state_dict:
        raise KeyError(f"Unexpected checkpoint format (missing {cls_key}): {path}")

    num_classes = int(state_dict[cls_key].shape[0])
    backbone = resnet_fpn_backbone(
        backbone_name="resnet50",
        weights=None,
        norm_layer=FrozenBatchNorm2d,
        trainable_layers=3,
    )
    model = FasterRCNN(backbone, num_classes=num_classes)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    model.to(target_device)
    for param in model.parameters():
        param.requires_grad_(False)

    return model, target_device, num_classes
