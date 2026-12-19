"""Read-only checkpoint comparison. Outputs are confined to reports/phase3."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
import torchvision
from PIL import Image
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.ops.misc import FrozenBatchNorm2d
from torchvision.transforms.functional import to_tensor
from metrics import coco_metrics, operating_point

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = {"min_size": 800, "max_size": 1333, "box_score_thresh": 0.001,
            "box_nms_thresh": 0.5, "box_detections_per_img": 100,
            "batch_size": 1, "precision": "float32",
            "frozen_batch_norm_eps": 1e-5,
            "selection": "validation COCO AP50:95; ties AP50 then filename",
            "operating_point_iou": 0.5,
            "confidence_grid": [round(x / 20, 2) for x in range(1, 20)]}

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)

def read_image(path, metadata):
    with Image.open(path) as image:
        if image.size != (metadata["width"], metadata["height"]):
            raise ValueError(f"Image size mismatch: {path}")
        return to_tensor(image.convert("RGB"))

def dataset_for(split):
    ann = ROOT / "dataset" / split / "_annotations.coco.json"
    data = json.loads(ann.read_text(encoding="utf-8"))
    data["images"].sort(key=lambda x: x["id"])
    fingerprint = hashlib.sha256()
    for image in data["images"]:
        fingerprint.update(image["file_name"].encode("utf-8"))
        fingerprint.update(digest(ann.parent / image["file_name"]).encode("ascii"))
    return data, {"annotations_sha256": digest(ann),
                  "images_sha256": fingerprint.hexdigest()}

def build_model(checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    classes = state["roi_heads.box_predictor.cls_score.weight"].shape[0]
    if classes != 14:
        raise ValueError(f"Expected historical 14-output head, found {classes}")
    # Matches weights=None + pretrained-backbone notebook reload architecture,
    # without network access. FrozenBatchNorm has no num_batches_tracked keys.
    backbone = resnet_fpn_backbone(backbone_name="resnet50", weights=None,
                                  norm_layer=FrozenBatchNorm2d, trainable_layers=3)
    model = FasterRCNN(backbone, num_classes=classes,
                      min_size=SETTINGS["min_size"], max_size=SETTINGS["max_size"],
                      box_score_thresh=SETTINGS["box_score_thresh"],
                      box_nms_thresh=SETTINGS["box_nms_thresh"],
                      box_detections_per_img=SETTINGS["box_detections_per_img"])
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model

def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()

def infer(checkpoint, data, split, device):
    model = build_model(checkpoint, device)
    first = data["images"][0]
    warm = read_image(ROOT / "dataset" / split / first["file_name"], first).to(device)
    with torch.inference_mode():
        for _ in range(3):
            model([warm])
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    predictions, timings = [], []
    start = time.perf_counter()
    with torch.inference_mode():
        for index, im in enumerate(data["images"], 1):
            tensor = read_image(ROOT / "dataset" / split / im["file_name"], im).to(device)
            sync(device)
            tick = time.perf_counter()
            output = model([tensor])[0]
            sync(device)
            timings.append(time.perf_counter() - tick)
            boxes = output["boxes"].cpu().numpy()
            scores = output["scores"].cpu().numpy()
            labels = output["labels"].cpu().numpy()
            if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
                raise ValueError("Non-finite prediction")
            for box, score, label in zip(boxes, scores, labels):
                x1, y1, x2, y2 = map(float, box)
                predictions.append({"image_id": im["id"], "category_id": int(label),
                                    "bbox": [x1, y1, x2-x1, y2-y1], "score": float(score)})
            if index % 50 == 0 or index == len(data["images"]):
                print(f"{checkpoint.stem} {split}: {index}/{len(data['images'])} "
                      f"elapsed={time.perf_counter()-start:.1f}s", flush=True)
    latency = {"mean_ms": float(np.mean(timings)*1000),
               "median_ms": float(np.median(timings)*1000),
               "p95_ms": float(np.percentile(timings,95)*1000),
               "total_inference_loop_seconds": time.perf_counter()-start,
               "peak_cuda_allocated_mb": torch.cuda.max_memory_allocated()/1024**2
                   if device.type == "cuda" else None}
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return predictions, latency


def evaluate_one(checkpoint, split, data, fingerprints, device, outdir):
    signature = {"checkpoint_sha256": digest(checkpoint), "split": split,
                 "inputs": fingerprints, "settings": SETTINGS,
                 "torch": torch.__version__, "torchvision": torchvision.__version__,
                 "device": str(device), "image_count": len(data["images"]),
                 "code": {p: digest(ROOT / "evaluation" / p)
                          for p in ("metrics.py", "run_evaluation.py")}}
    prefix = outdir / f"{checkpoint.stem}_{split}"
    metrics_path = prefix.with_suffix(".metrics.json")
    prediction_path = prefix.with_suffix(".predictions.json")
    if metrics_path.exists() and prediction_path.exists():
        cached = json.loads(metrics_path.read_text())
        if cached["signature"] == signature and cached["predictions_sha256"] == digest(prediction_path):
            print(f"Reusing verified cache: {prefix.name}", flush=True)
            return cached, json.loads(prediction_path.read_text())
    predictions, latency = infer(checkpoint, data, split, device)
    print(f"Computing COCO metrics: {prefix.name}", flush=True)
    result = {"checkpoint": checkpoint.name, "split": split, "signature": signature,
              **coco_metrics(data, predictions),
              "at_0_5": operating_point(data, predictions),
              "latency": latency}
    known = {c["id"] for c in data["categories"] if c["id"] > 0}
    unsupported = [p for p in predictions if p["category_id"] not in known]
    result["unsupported_predictions"] = {
        "at_inference_floor": len(unsupported),
        "at_confidence_0_5": sum(p["score"] >= 0.5 for p in unsupported),
        "max_score": max((p["score"] for p in unsupported), default=None)}
    save_json(prediction_path, predictions)
    result["predictions_sha256"] = digest(prediction_path)
    save_json(metrics_path, result)
    print(f"{checkpoint.name}: AP={result['coco']['map']:.6f}, "
          f"AP50={result['coco']['map_50']:.6f}", flush=True)
    return result, predictions

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    parser.add_argument("--output", default="reports/phase3")
    parser.add_argument("--smoke", type=int, default=0)
    args = parser.parse_args()
    outdir = (ROOT / args.output).resolve()
    if not outdir.is_relative_to(ROOT / "reports"):
        raise ValueError("Outputs must remain inside repository reports/")
    outdir.mkdir(parents=True, exist_ok=True)
    protected = list(ROOT.glob("*.ipynb")) + list(ROOT.glob("*.pth"))
    protected += list((ROOT / "dataset").glob("*/_annotations.coco.json"))
    baseline = {str(p.relative_to(ROOT)): digest(p) for p in protected}
    save_json(outdir / "original_file_hashes.json", baseline)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    environment = {"python": platform.python_version(), "platform": platform.platform(),
                   "torch": torch.__version__, "torchvision": torchvision.__version__,
                   "cuda_runtime": torch.version.cuda,
                   "device": torch.cuda.get_device_name(0) if device.type=="cuda" else "CPU",
                   "packages": {p: importlib.metadata.version(p)
                                for p in ("numpy","Pillow","pycocotools")},
                   "started_utc": datetime.now(timezone.utc).isoformat()}
    save_json(outdir / "environment.json", environment)
    save_json(outdir / "protocol.json", SETTINGS)
    try:
        checkpoints = sorted(ROOT.glob("fasterrcnn_resnet50_fpn*.pth"))
        if len(checkpoints) != 6:
            raise ValueError("Expected six checkpoints")
        validation, fingerprints = dataset_for("valid")
        if args.smoke:
            validation["images"] = validation["images"][:args.smoke]
            ids = {im["id"] for im in validation["images"]}
            validation["annotations"] = [a for a in validation["annotations"] if a["image_id"] in ids]
            result, _ = evaluate_one(checkpoints[0], "valid", validation, fingerprints, device, outdir)
            save_json(outdir / "smoke_result.json", result)
            return
        results = []
        for checkpoint in checkpoints:
            result, _ = evaluate_one(checkpoint, "valid", validation, fingerprints, device, outdir)
            results.append(result)
        ranked = sorted(results, key=lambda r: (-r["coco"]["map"], -r["coco"]["map_50"], r["checkpoint"]))
        winner = ranked[0]
        pred_path = outdir / f"{Path(winner['checkpoint']).stem}_valid.predictions.json"
        val_predictions = json.loads(pred_path.read_text())
        sweep = [operating_point(validation, val_predictions, t)
                 for t in SETTINGS["confidence_grid"]]
        best = sorted(sweep, key=lambda r: (-(r["f1"] or 0), -r["confidence_threshold"]))[0]
        selection = {"checkpoint": winner["checkpoint"],
                     "checkpoint_sha256": winner["signature"]["checkpoint_sha256"],
                     "validation_map": winner["coco"]["map"],
                     "confidence_threshold": best["confidence_threshold"],
                     "threshold_objective": "validation micro F1 at IoU 0.5; ties higher threshold",
                     "selected_utc": datetime.now(timezone.utc).isoformat(),
                     "ranking": [{"checkpoint":r["checkpoint"], **r["coco"]} for r in ranked],
                     "threshold_sweep": sweep}
        save_json(outdir / "selection.json", selection)
        print(f"Selected {selection['checkpoint']} at threshold {best['confidence_threshold']}", flush=True)
        test, test_fingerprints = dataset_for("test")
        test_result, test_predictions = evaluate_one(ROOT / winner["checkpoint"], "test", test,
                                                     test_fingerprints, device, outdir)
        test_result["at_selected_threshold"] = operating_point(test, test_predictions, best["confidence_threshold"])
        save_json(outdir / "comparison.json", {"environment":environment, "settings":SETTINGS,
                                             "validation":ranked, "selection":selection,
                                             "test":test_result})
    finally:
        changed = [str(p.relative_to(ROOT)) for p in protected
                   if digest(p) != baseline[str(p.relative_to(ROOT))]]
        save_json(outdir / "integrity.json", {"unchanged":not changed, "changed":changed,
                                            "protected_files":len(protected)})
        if changed:
            raise RuntimeError(f"Original input files changed: {changed}")
        print("Integrity verified: notebooks, weights, annotations unchanged.", flush=True)

if __name__ == "__main__":
    main()

