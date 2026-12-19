"""COCO bbox metrics and explicit, class-aware operating-point metrics."""
import contextlib
import copy
import io
from collections import Counter, defaultdict
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

METRIC_NAMES = ["map", "map_50", "map_75", "map_small", "map_medium",
                "map_large", "mar_1", "mar_10", "mar_100",
                "mar_small", "mar_medium", "mar_large"]

def coco_metrics(dataset, predictions):
    """Evaluate all images; omit unsupported/absent classes from AP as COCO does."""
    category_ids = sorted(c["id"] for c in dataset["categories"] if c["id"] > 0)
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = copy.deepcopy(dataset)
        gt.dataset.setdefault("info", {})
        gt.createIndex()
        if predictions:
            dt = gt.loadRes(copy.deepcopy(predictions))
        else:
            dt = COCO()
            dt.dataset = {"images": copy.deepcopy(dataset["images"]),
                          "categories": copy.deepcopy(dataset["categories"]),
                          "annotations": []}
            dt.createIndex()
        evaluator = COCOeval(gt, dt, "bbox")
        evaluator.params.imgIds = sorted(im["id"] for im in dataset["images"])
        evaluator.params.catIds = category_ids
        evaluator.params.maxDets = [1, 10, 100]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    def mean_valid(a):
        a = a[a > -1]
        return float(a.mean()) if a.size else None
    stats = {k: (float(v) if v >= 0 else None)
             for k, v in zip(METRIC_NAMES, evaluator.stats)}
    support = Counter(a["category_id"] for a in dataset["annotations"]
                      if not a.get("iscrowd", 0))
    precision = evaluator.eval["precision"]  # IoU, recall, class, area, maxDets
    per_class = []
    names = {c["id"]: c["name"] for c in dataset["categories"]}
    for i, cid in enumerate(category_ids):
        per_class.append({"id": cid, "name": names[cid], "support": support[cid],
                          "map": mean_valid(precision[:, :, i, 0, 2]),
                          "map_50": mean_valid(precision[0, :, i, 0, 2])})
    return {"coco": stats, "per_class": per_class}

def box_iou_xywh(box, targets):
    if not targets:
        return np.zeros(0, dtype=np.float64)
    a = np.asarray(box, dtype=np.float64)
    b = np.asarray(targets, dtype=np.float64)
    lo = np.maximum(a[:2], b[:, :2])
    hi = np.minimum(a[:2] + a[2:], b[:, :2] + b[:, 2:])
    intersection = np.maximum(hi - lo, 0).prod(axis=1)
    return intersection / np.maximum(a[2] * a[3] + b[:, 2] * b[:, 3] - intersection, 1e-12)

def operating_point(dataset, predictions, threshold=0.5, iou=0.5):
    """Greedy score-ordered one-to-one same-class matching; unknown labels are FP.

    Intended for this non-crowd dataset. No per-class top-100 cap is added here;
    predictions already have the detector's global per-image cap.
    """
    if any(a.get("iscrowd", 0) for a in dataset["annotations"]):
        raise ValueError("Operating-point helper requires non-crowd annotations")
    truth = defaultdict(list)
    by_image = defaultdict(list)
    image_ids = {im["id"] for im in dataset["images"]}
    support = Counter()
    for a in dataset["annotations"]:
        truth[(a["image_id"], a["category_id"])].append(a["bbox"])
        support[a["category_id"]] += 1
    for p in predictions:
        if p["image_id"] not in image_ids:
            raise ValueError("Prediction references unknown image")
        if p["score"] >= threshold:
            by_image[p["image_id"]].append(p)
    tp, fp = Counter(), Counter()
    for image_id in sorted(image_ids):
        used = defaultdict(set)
        for p in sorted(by_image[image_id], key=lambda x: -x["score"]):
            cid = p["category_id"]
            boxes = truth[(image_id, cid)]
            overlaps = box_iou_xywh(p["bbox"], boxes)
            if used[cid]:
                overlaps[list(used[cid])] = -1
            best = int(overlaps.argmax()) if len(overlaps) else None
            if best is not None and overlaps[best] >= iou:
                used[cid].add(best)
                tp[cid] += 1
            else:
                fp[cid] += 1
    def counts(t, f, n):
        missed = n - t
        return {"tp": t, "fp": f, "fn": missed,
                "precision": t / (t + f) if t + f else None,
                "recall": t / n if n else None,
                "f1": 2 * t / (2 * t + f + missed) if 2 * t + f + missed else None}
    ids = sorted(set(support) | set(tp) | set(fp))
    return {"confidence_threshold": threshold, "iou_threshold": iou,
            **counts(sum(tp.values()), sum(fp.values()), sum(support.values())),
            "per_class": {str(cid): counts(tp[cid], fp[cid], support[cid]) for cid in ids}}
