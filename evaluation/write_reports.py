"""Generate Markdown reports from completed evaluation artifacts."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "phase3"
DOCS = ROOT / "docs"

def pct(value):
    return "N/A" if value is None else f"{100*value:.2f}%"

def write(name, content):
    (DOCS / name).write_text(content.rstrip()+"\n", encoding="utf-8")

def main():
    run = json.loads((OUT / "comparison.json").read_text())
    integrity = json.loads((OUT / "integrity.json").read_text())
    if not integrity["unchanged"]:
        raise RuntimeError("Input integrity failed")
    ranked, selection, test = run["validation"], run["selection"], run["test"]
    best = ranked[0]
    threshold = selection["confidence_threshold"]
    op = test["at_selected_threshold"]
    env = run["environment"]
    table = ["| Rank | Checkpoint | AP50:95 | AP50 | AP75 | AR100 |",
             "|---:|---|---:|---:|---:|---:|"]
    for rank, r in enumerate(ranked,1):
        m=r["coco"]
        table.append(f"| {rank} | {r['checkpoint']} | {pct(m['map'])} | {pct(m['map_50'])} | {pct(m['map_75'])} | {pct(m['mar_100'])} |")
    per_class = ["| Class | Validation objects | Winner validation AP | Test objects | Test AP | Test AP50 |",
                 "|---|---:|---:|---:|---:|---:|"]
    for v,t in zip(best["per_class"],test["per_class"]):
        if v["id"] != t["id"]:
            raise ValueError("Category order mismatch")
        per_class.append(f"| {v['name']} | {v['support']} | {pct(v['map'])} | {t['support']} | {pct(t['map'])} | {pct(t['map_50'])} |")
    latency = ["| Checkpoint / split | Mean forward ms | Median ms | P95 ms | Peak allocated CUDA MiB |",
               "|---|---:|---:|---:|---:|"]
    for r in ranked+[test]:
        x=r["latency"]
        latency.append(f"| {r['checkpoint']} / {r['split']} | {x['mean_ms']:.1f} | {x['median_ms']:.1f} | {x['p95_ms']:.1f} | {x['peak_cuda_allocated_mb']:.1f} |")
    unknown = ["| Checkpoint / split | Unsupported detections at score floor | At confidence 0.5 |",
               "|---|---:|---:|"]
    for r in ranked+[test]:
        u=r["unsupported_predictions"]
        unknown.append(f"| {r['checkpoint']} / {r['split']} | {u['at_inference_floor']} | {u['at_confidence_0_5']} |")
    gap = best["coco"]["map"]-ranked[1]["coco"]["map"]
    write("RESULTS.md", f"""# Phase 3: checkpoint evaluation results

## Selected checkpoint

**{selection['checkpoint']}** ranks first by validation COCO AP50:95: **{pct(best['coco']['map'])}**. It exceeds the next checkpoint by **{gap*100:.3f} percentage points**. This is the best observed score under this protocol, not evidence of statistical significance or universal superiority.

The checkpoint was selected on all **966 validation images / 13,450 objects**. Only the selected checkpoint was then evaluated on all **458 test images / 6,222 objects**. No training was performed. The existing test set has previously been examined and shares source videos with training.

## Validation comparison

{chr(10).join(table)}

Primary ranking is AP averaged over IoU 0.50:0.95 (step 0.05), then AP50 and filename for exact ties. AP is reported as a percentage for readability; it is not ordinary classification accuracy. Full precision is stored in JSON.

## Selected model: test results

| Metric | Result |
|---|---:|
| COCO AP50:95 | {pct(test['coco']['map'])} |
| COCO AP50 | {pct(test['coco']['map_50'])} |
| COCO AP75 | {pct(test['coco']['map_75'])} |
| COCO AR100 | {pct(test['coco']['mar_100'])} |
| AP small | {pct(test['coco']['map_small'])} |
| AP medium | {pct(test['coco']['map_medium'])} |
| AP large | {pct(test['coco']['map_large'])} |

## Operating threshold

After checkpoint selection, a validation-only search over confidence thresholds 0.05, 0.10, ..., 0.95 selected **{threshold:.2f}**, maximizing micro F1 at IoU 0.5 (ties choose the higher threshold). This threshold is an observed operating point, not a calibrated probability guarantee. Micro F1 gives common classes more weight; checkpoint selection instead uses COCO mean AP across supported classes.

At that fixed threshold on test: **precision {pct(op['precision'])}, recall {pct(op['recall'])}, F1 {pct(op['f1'])}**; TP={op['tp']}, FP={op['fp']}, FN={op['fn']}. Matching is score-ordered, class-aware and one-to-one. Predictions on empty images and unsupported classes count as false positives.

At confidence 0.5, test precision is {pct(test['at_0_5']['precision'])}, recall {pct(test['at_0_5']['recall'])}, F1 {pct(test['at_0_5']['f1'])}. AP itself uses the score-ranked detections, not the selected display threshold.

## Per-class results for the selected checkpoint

{chr(10).join(per_class)}

N/A means no measurable ground-truth support. Test AP averages the 11 supported vehicle classes; validation AP averages all 12. Therefore validation and test mAP have different supported-class compositions. bus-l- has zero test examples and only eight validation objects.

## Inference timing

Hardware: {env['device']}. Batch size 1, FP32, three warm-up forward passes. Times surround synchronized model forward calls after input transfer; they exclude decoding, transfer, plotting, COCO evaluation and startup. They are descriptive measurements, not a controlled serving benchmark.

{chr(10).join(latency)}

## Extra output class

The original 14-output head is retained. COCO categories are explicitly IDs 1–12; category 0 is a grouping/background entry with no ground truth. Unsupported predictions are retained in raw predictions, reported below, and counted as false positives in operating-point metrics. Standard COCO AP ignores categories outside the declared evaluation set.

{chr(10).join(unknown)}

## Protocol and validation

- All six files load with strict state-dictionary matching; no weights were changed.
- FrozenBatchNorm2d with epsilon 1e-5 matches the later notebook reload construction. The original pretrained constructor used epsilon 0; epsilon is not in the checkpoint, so this common reload setting is explicitly fixed for comparison.
- Input RGB tensors; model resize min=800/max=1333; score floor=0.001; NMS IoU=0.5; detector cap=100 total detections/image. COCO maxDets=[1,10,100].
- Same sorted images, batch size, FP32, seeded runtime, disabled TF32, and deterministic CuDNN settings for every checkpoint. Cross-platform bitwise determinism is not guaranteed.
- Seven synthetic evaluator tests passed; an eight-image smoke run preceded the full run.
- Every validation/test image was decoded and checked against declared dimensions during inference.
- SHA-256 checks verified {integrity['protected_files']} protected notebook, checkpoint and annotation files unchanged. Input image hashes, code hashes, checkpoint hashes, environment, settings and raw predictions are recorded.

## Interpretation and limitations

These results replace the old custom matching ratios as the reproducible benchmark for this setup. They should not numerically be presented as an improvement over the historical “accuracy”: definitions, thresholds and runtime settings differ.

All five apparent source-video groups cross the dataset splits, including consecutive-number frames. Test was repeatedly used historically. Rare-class coverage is weak and cars dominate object counts. No confidence intervals or independent-camera evaluation were performed. These scores support checkpoint selection within this dataset, not a claim of reliable performance in arbitrary traffic scenes.

## Artifacts and sources

- [Machine-readable comparison](../reports/phase3/comparison.json)
- [Selection recorded before test evaluation](../reports/phase3/selection.json)
- [Input integrity check](../reports/phase3/integrity.json)
- [Environment](../reports/phase3/environment.json)
- [Reproduction instructions](REPRODUCIBILITY.md)
- [Model card](MODEL_CARD.md)
- [Historical metric audit](EVALUATION_AUDIT.md)
- [COCO evaluator implementation](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)
- [Torchvision model implementation](https://github.com/pytorch/vision/blob/v0.20.1/torchvision/models/detection/faster_rcnn.py)
""")


    write("MODEL_CARD.md", f"""# Model card: vehicle detector

## Selected artifact

- File: **{selection['checkpoint']}** (original file, unchanged).
- SHA-256: `{selection['checkpoint_sha256']}`.
- Architecture: torchvision Faster R-CNN, ResNet-50 + FPN, FrozenBatchNorm2d, 14-output head.
- Selection: best validation COCO AP50:95 among six local checkpoints; no retraining.
- Phase-3 evaluation began at {env['started_utc']}.

## Intended use

Research and demonstrations of vehicle bounding boxes in still traffic images similar to the local dataset. The code does not implement tracking, unique counts across frames, speed measurement, or safety-critical traffic decisions.

## Labels and output

IDs 1–12: big bus, big truck, bus-l-, bus-s-, car, mid truck, small bus, small truck, truck-l-, truck-m-, truck-s-, truck-xl-. ID 0 is background. ID 13 has no dataset label; it must not be presented as a named vehicle class. Retain the historical output head for checkpoint compatibility and handle unsupported predictions explicitly.

Outputs are bounding boxes, category IDs and scores. Scores are not calibrated certainty.

## Measured performance

| Split | Images | AP50:95 | AP50 |
|---|---:|---:|---:|
| Validation | 966 | {pct(best['coco']['map'])} | {pct(best['coco']['map_50'])} |
| Existing test | 458 | {pct(test['coco']['map'])} | {pct(test['coco']['map_50'])} |

Suggested initial display threshold: **{threshold:.2f}**, selected by validation micro F1 at IoU 0.5. Test precision/recall at this threshold: {pct(op['precision'])} / {pct(op['recall'])}. Choose an application-specific threshold using appropriate validation data when false positives and missed vehicles have different costs.

See [results](RESULTS.md) for per-class scores, exact protocol, timing, unsupported labels and artifact links.

## Data and limitations

Training: 2,634 images / 31,905 objects. Validation: 966 / 13,450. Test: 458 / 6,222. The export has five apparent video groups present in every split; it is not an independent-video benchmark. The existing test was examined during historical experiments.

Cars dominate annotations. bus-l- has no test examples; some other classes have very low support. Cross-camera, weather, geographic and domain generalization have not been established. No statistical significance claim is made for checkpoint ranking.

## Provenance and licensing status

Notebook load/save paths establish a likely fine-tuning lineage, but weights do not store a complete historical training configuration. Dataset metadata records a CC BY 4.0 entry; the original source URL and contributor are incomplete. This card does not grant a license for code, data or weights. Resolve provenance and licensing before redistribution.

## Loading and maintenance

Use [the evaluation loader](../evaluation/run_evaluation.py) and [reproduction instructions](REPRODUCIBILITY.md). Loading uses weights_only=True, CPU deserialization, strict key/shape matching, then explicit device transfer. No external pretrained weights are downloaded.

The model is a research prototype with a reproducible benchmark. Deployment testing and independent-source evaluation remain necessary.
""")
    packages = env["packages"]
    write("REPRODUCIBILITY.md", f"""# Reproduce phase-3 evaluation

## Tested environment

| Component | Version / value |
|---|---|
| Python | {env['python']} |
| PyTorch | {env['torch']} |
| torchvision | {env['torchvision']} |
| CUDA runtime bundled with PyTorch | {env['cuda_runtime']} |
| GPU | {env['device']} |
| NumPy | {packages['numpy']} |
| Pillow | {packages['Pillow']} |
| pycocotools | {packages['pycocotools']} |
| Operating system | {env['platform']} |

The existing local Python 3.10 installation was used; this work did not install or upgrade packages. evaluation/requirements.txt pins the tested direct dependencies, not every transitive dependency. CPU execution is supported by the runner but was not benchmarked in this evaluation.

## Set up a separate environment if needed

From the repository root in PowerShell, with Python 3.10 installed:

```powershell
py -3.10 -m venv .venv-evaluation
.\.venv-evaluation\Scripts\python.exe -m pip install torch=={env['torch']} torchvision=={env['torchvision']} --index-url https://download.pytorch.org/whl/cu121
.\.venv-evaluation\Scripts\python.exe -m pip install numpy=={packages['numpy']} Pillow=={packages['Pillow']} pycocotools=={packages['pycocotools']}
```

Use that environment's Python for the commands below. The CUDA wheel build requires a compatible NVIDIA driver. For a CPU-only system, use the appropriate matched CPU PyTorch/torchvision build and record that environment separately.

## Run checks and evaluation

```powershell
python -B -m unittest discover -s evaluation -p test_metrics.py -v
python -B -u evaluation/run_evaluation.py --smoke 8 --output reports/phase3_smoke
python -B -u evaluation/run_evaluation.py --device cuda --output reports/phase3
python -B evaluation/write_reports.py
```

The full runner compares six checkpoints on validation, records selection and threshold before test inference, then evaluates only the winner on test. --device cpu is available if CUDA is unavailable. The report generator reads the default reports/phase3 directory.

The smoke run is a compatibility check, not a benchmark used to select the model.

## Fixed inference and evaluation choices

- Architecture: resnet_fpn_backbone(resnet50, weights=None, norm_layer=FrozenBatchNorm2d), then FasterRCNN with 14 classes; strict checkpoint loading.
- FrozenBatchNorm epsilon 1e-5 reproduces later notebook reload defaults. It differs from the original pretrained constructor's epsilon 0; this non-parameter setting is not stored in a state dictionary.
- RGB tensor conversion; internal resize 800 minimum / 1333 maximum.
- Score floor 0.001, NMS IoU 0.5, maximum 100 detections per image across all output labels.
- Batch size {run['settings']['batch_size']}, FP32, four CPU threads; seeds 0; TF32 off; deterministic CuDNN, benchmark off.
- COCO bbox evaluator: IoU thresholds 0.50–0.95, maxDets 1/10/100, standard area ranges, category IDs 1–12, all split image IDs including empty images.
- Class 13 predictions are retained and counted separately. They are outside COCO's category list but count as false positives in supplemental precision/recall.
- Ranking: validation AP50:95, tie-break AP50 then filename.
- Operating threshold: validation micro F1 at IoU 0.5 over 0.05–0.95 in steps of 0.05; higher threshold wins ties.
- No test-set tuning, data mutation or weight updates occur in this pipeline.

## Artifacts and restart behavior

reports/phase3 contains protocol.json, environment.json, original_file_hashes.json, integrity.json, per-checkpoint prediction and metric JSON files, selection.json and comparison.json. Raw predictions preserve image IDs, COCO xywh boxes, scores and labels.

A completed checkpoint/split result is reused only if its input, checkpoint, code, package/settings signature and prediction-file digest match. Interrupted partial inference is rerun for that checkpoint. Outputs use temporary files followed by replacement; they never overwrite original .pth or .ipynb files.

Original notebook, checkpoint and annotation digests are checked before and after the run. Image-content digests are recorded per split, and decoding checks declared dimensions during inference. Check integrity.json before trusting completion.

## Evaluation tests

Seven tests cover perfect predictions and absent classes, duplicate detections, empty-ground-truth images, class-aware matching, wrong/unsupported labels, missing detections, and threshold/box geometry. Tests use synthetic fixtures and do not alter the dataset.

## Remaining scope

This pipeline corrects measurement and selects a checkpoint within the existing data. It does not repair historical training bugs, create an unseen-source dataset, establish all-class test coverage, or deploy a web app.
""")
    requirements = [f"torch=={env['torch']}", f"torchvision=={env['torchvision']}"]
    requirements += [f"{name}=={version}" for name,version in packages.items()]
    (ROOT / "evaluation" / "requirements.txt").write_text(
        "# Install CUDA torch/torchvision from the cu121 index; see docs/REPRODUCIBILITY.md\n"+
        "\n".join(requirements)+"\n", encoding="utf-8")
    index = DOCS / "README.md"
    text = index.read_text(encoding="utf-8")
    if "## Phase 3 results" not in text:
        index.write_text(text+"\n## Phase 3 results\n\n"
            "The phase-1/2 reports above preserve the historical audit. Phase 3 now provides "
            "a reproducible comparison of all six checkpoints:\n\n"
            "- [Measured results and selected checkpoint](RESULTS.md)\n"
            "- [Selected model card](MODEL_CARD.md)\n"
            "- [Evaluation setup and reproduction](REPRODUCIBILITY.md)\n",
            encoding="utf-8")
    print("Wrote RESULTS.md, MODEL_CARD.md, REPRODUCIBILITY.md and direct dependency pins.")

if __name__ == "__main__":
    main()

