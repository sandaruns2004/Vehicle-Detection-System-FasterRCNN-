"""Authoritative class mapping and project path discovery."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Matches dataset/*/_annotations.coco.json categories (0..12) plus the historical
# 14th output slot (index 13) present in the saved Faster R-CNN checkpoints.
CLASS_NAMES: dict[int, str] = {
    0: "background",
    1: "big bus",
    2: "big truck",
    3: "bus-l-",
    4: "bus-s-",
    5: "car",
    6: "mid truck",
    7: "small bus",
    8: "small truck",
    9: "truck-l-",
    10: "truck-m-",
    11: "truck-s-",
    12: "truck-xl-",
    13: "extra_unused_13",
}

VEHICLE_CLASS_IDS: tuple[int, ...] = tuple(range(1, 13))

CLASS_COLORS: dict[int, str] = {
    1: "#E63946",
    2: "#F4A261",
    3: "#E76F51",
    4: "#2A9D8F",
    5: "#1D4ED8",
    6: "#7C3AED",
    7: "#0D9488",
    8: "#D97706",
    9: "#DC2626",
    10: "#9333EA",
    11: "#0284C7",
    12: "#B91C1C",
    13: "#6B7280",
}

DEFAULT_CHECKPOINT_ORDER: tuple[str, ...] = (
    "fasterrcnn_resnet50_fpn_v6.pth",
    "fasterrcnn_resnet50_fpn_v5.pth",
    "fasterrcnn_resnet50_fpn_v4.pth",
    "fasterrcnn_resnet50_fpn_v3.pth",
    "fasterrcnn_resnet50_fpn_v2.pth",
    "fasterrcnn_resnet50_fpn.pth",
)


def discover_checkpoints(root: Path = PROJECT_ROOT) -> list[Path]:
    """Return available .pth checkpoints in root or models/, newest version first."""
    candidates: list[Path] = []
    for search_dir in (root, root / "models"):
        if search_dir.is_dir():
            candidates.extend(sorted(search_dir.glob("*.pth")))

    order_index = {name: idx for idx, name in enumerate(DEFAULT_CHECKPOINT_ORDER)}
    unique = {p.resolve(): p for p in candidates}
    return sorted(
        unique.values(),
        key=lambda p: (order_index.get(p.name, len(order_index)), p.name),
    )


def discover_sample_images(root: Path = PROJECT_ROOT) -> list[Path]:
    """Return sample images from root or examples/ for quick testing."""
    samples: list[Path] = []
    for search_dir in (root, root / "examples"):
        if search_dir.is_dir():
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
                samples.extend(sorted(search_dir.glob(ext)))
    unique = {p.resolve(): p for p in samples}
    return sorted(unique.values(), key=lambda p: p.name)
