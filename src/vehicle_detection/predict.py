"""Single-image inference, bounding-box annotation, and CLI entry point."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from PIL import Image, ImageDraw, ImageFont
import torch
from torchvision.models.detection import FasterRCNN
from torchvision.transforms.functional import to_tensor

from .config import CLASS_COLORS, CLASS_NAMES, discover_checkpoints
from .model import load_detector


@dataclass(frozen=True)
class Detection:
    label_id: int
    label_name: str
    score: float
    bbox_xyxy: list[float]


@dataclass
class PredictionResult:
    detections: list[Detection]
    counts: dict[str, int]
    inference_ms: float
    image_size: tuple[int, int]
    device: str

    def to_dict(self) -> dict:
        return {
            "image_size": {"width": self.image_size[0], "height": self.image_size[1]},
            "device": self.device,
            "inference_ms": round(self.inference_ms, 2),
            "total_detections": len(self.detections),
            "counts_by_class": self.counts,
            "detections": [asdict(d) for d in self.detections],
        }


def predict_image(
    model: FasterRCNN,
    image: Image.Image,
    device: torch.device,
    score_threshold: float = 0.5,
    allowed_labels: set[int] | None = None,
) -> PredictionResult:
    """Run Faster R-CNN inference on a PIL image and filter detections."""
    rgb = image.convert("RGB")
    tensor = to_tensor(rgb).to(device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.inference_mode():
        output = model([tensor])[0]

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    boxes = output["boxes"].detach().cpu().tolist()
    labels = output["labels"].detach().cpu().tolist()
    scores = output["scores"].detach().cpu().tolist()

    detections: list[Detection] = []
    counts: Counter[str] = Counter()

    for box, label_id, score in zip(boxes, labels, scores):
        if score < score_threshold:
            continue
        if allowed_labels is not None and label_id not in allowed_labels:
            continue
        name = CLASS_NAMES.get(label_id, f"class_{label_id}")
        detections.append(
            Detection(
                label_id=int(label_id),
                label_name=name,
                score=round(float(score), 4),
                bbox_xyxy=[round(float(v), 1) for v in box],
            )
        )
        counts[name] += 1

    detections.sort(key=lambda d: d.score, reverse=True)
    return PredictionResult(
        detections=detections,
        counts=dict(sorted(counts.items())),
        inference_ms=elapsed_ms,
        image_size=rgb.size,
        device=str(device),
    )


def annotate_image(image: Image.Image, detections: list[Detection]) -> Image.Image:
    """Draw bounding boxes and confidence labels onto a copy of the image."""
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()
    line_width = max(2, min(annotated.size) // 250)

    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        color = CLASS_COLORS.get(det.label_id, "#10B981")
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)

        caption = f"{det.label_name} {det.score:.2f}"
        text_bbox = draw.textbbox((x1, y1), caption, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]
        pad = 3
        label_top = max(0.0, y1 - text_h - pad * 2)
        draw.rectangle(
            [x1, label_top, x1 + text_w + pad * 2, label_top + text_h + pad * 2],
            fill=color,
        )
        draw.text((x1 + pad, label_top + pad), caption, fill="#FFFFFF", font=font)

    return annotated


def main() -> None:
    parser = argparse.ArgumentParser(description="Run vehicle detection on a single image.")
    parser.add_argument("image", type=Path, help="Path to input image")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to .pth checkpoint")
    parser.add_argument("--threshold", type=float, default=0.5, help="Confidence threshold (0-1)")
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None, help="Preferred device")
    parser.add_argument("--output", type=Path, default=None, help="Optional path for annotated image")
    args = parser.parse_args()

    ckpt = args.checkpoint
    if ckpt is None:
        found = discover_checkpoints()
        if not found:
            raise FileNotFoundError("No .pth checkpoints found in repo root or models/.")
        ckpt = found[0]

    model, device, _ = load_detector(ckpt, device=args.device)
    with Image.open(args.image) as img:
        result = predict_image(model, img, device, score_threshold=args.threshold)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            annotate_image(img, result.detections).save(args.output)

    print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
