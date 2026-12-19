# Evaluation audit and historical results

## Main conclusion

The saved notebooks demonstrate evaluation attempts and prediction visualizations, but **they do not establish standard object-detection accuracy or mAP**. All results below are historical notebook outputs. No metric was rerun against a checkpoint in this audit.

## Historical metric ledger

“Custom ratio” means the notebook's printed IoU-based Accuracy: matched predictions divided by counted predictions. These rows use confidence >0.5 and IoU >0.5. Training-stage identities follow source order and remain subject to notebook/checkpoint provenance limitations.

| Notebook, cell | Model stage | Split | Matched / counted predictions | Custom ratio |
|---|---|---|---|---:|
| testing.ipynb, 8 | Original | Test | 4,396 / 7,512 | 58.52% |
| version_2.ipynb, 8 | Loaded original | Test | 4,395 / 7,509 | 58.53% |
| version_2.ipynb, 14 | v2 first block | Test | 4,356 / 7,135 | 61.05% |
| version_2.ipynb, 17 | v2 second block | Test | 4,523 / 7,286 | 62.08% |
| version_2.ipynb, 22 | v3 | Validation | 9,651 / 14,214 | 67.90% |
| version_3.ipynb, 8 | Loaded v3 | Test | 4,383 / 6,755 | 64.89% |
| version_3.ipynb, 14 | v4 | Validation | 9,415 / 13,810 | 68.18% |
| version_5.ipynb, 8 | Loaded v4 | Validation | 9,415 / 13,813 | 68.16% |
| version_5.ipynb, 16 | v5 second block | Validation | 9,645 / 13,893 | 69.42% |
| version_6.ipynb, 8 | Loaded v6 | Test | 4,315 / 6,367 | 67.77% |

The later precision/recall functions count predictions and targets before skipping empty cases, but retain the flawed matching logic:

| Notebook, cell | Stage / split | IoU threshold | Confidence threshold | Matched | Predictions | Ground truth | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| version_5.ipynb, 17 | v5 / validation | >=0.5 | >0.5 | 9,645 | 13,911 | 13,450 | 69.33% | 71.71% |
| version_5.ipynb, 20 | v6 / validation | >=0.5 | >0.5 | 9,624 | 13,887 | 13,450 | 69.30% | 71.55% |
| version_6.ipynb, 9 | v6 / test | >=0.7 | >0.5 | 3,503 | 6,425 | 6,222 | 54.52% | 56.30% |

Do not directly compare validation scores to test scores or results at different IoU thresholds. Small differences between historical outputs may reflect run/source/state differences; their cause has not been established.

## Confirmed problems in the metric code

### 1. Ground-truth objects can be counted more than once

Each prediction chooses the ground-truth box with maximum IoU. The code does not mark that ground-truth box as already matched. Multiple predictions can therefore increase the “correct” count for one vehicle.

A standard matching procedure must enforce appropriate one-to-one matches per image and class, ordered by confidence. Duplicate detections should not all count as true positives.

### 2. Class matching happens after an unrestricted IoU maximum

The code finds the best-overlap box among every ground-truth class, then tests whether its label matches. A prediction can be rejected because the highest-overlap box has a different label even when another same-class box would be eligible. Evaluation should use class-aware matching.

The combined defects can distort results in different directions; simply subtracting a guessed amount from the saved percentages will not repair them.

### 3. The legacy “accuracy” denominator excludes empty-ground-truth images

The custom-ratio cells continue immediately if predictions or targets are empty, before adding prediction counts. Predictions on an image with no annotations are therefore excluded from the denominator instead of becoming false positives. The dataset contains three such validation images and four test images.

The legacy ratio also does not measure missed ground-truth objects, so it is not recall or overall detection accuracy. Later precision/recall functions improve the counting order but do not fix one-to-one matching.

### 4. Comments labelled mAP do not implement AP

The precision/recall functions calculate one operating point at a fixed confidence and IoU threshold. They do not compute a per-class precision-recall integral or average precision across classes/IoU thresholds.

version_6.ipynb cell 9 is headed “mAP@0.5” while its function default is IoU 0.7. The output correctly prints IoU0.7; the heading is misleading.

### 5. Evaluation protocol does not establish unseen-source generalization

The test set is evaluated repeatedly in version_2.ipynb as training proceeds. This confirms repeated exposure of test results, not proof that a particular decision used those results. It limits claims that the final test was a single untouched holdout.

All five apparent video groups span train/validation/test, and bus-l- has no test examples. See [dataset report](DATASET_REPORT.md).

## Additional implementation issues

- Model loaders specify map_location='cuda' before choosing a CPU fallback, so CPU-only loading can fail before that fallback takes effect.
- Constructors use weights=None without explicitly setting weights_backbone=None. Whether this triggers an unnecessary pretrained-backbone download should be checked against the installed torchvision version.
- The 14-output head and 13-entry label list are inconsistent with the observed label IDs.
- testing.ipynb's example cell references absent z.jpg.
- In later training loops, the “stopping training” message actually uses continue. Non-finite batches are skipped, and average loss still divides by all loader batches, which would bias the mean if skips occurred. No occurrence is established by this audit.
- Printed GPU timing uses unsynchronized wall-clock sections; it should not be treated as a reliable deployment latency benchmark.
- No pinned environment, explicit seed setup, standardized evaluation artifact, or best-checkpoint selection record was found in the reviewed pipeline.
- The attempted PR sweep reruns inference for each threshold and retains the same matching defect. No completed sweep result is saved.

## What the results do and do not show

They show decreasing training losses and historical custom matching ratios generally improving through the experiment sequence. They also show that v6 is not automatically preferable: its saved validation precision/recall are marginally below v5's under the same flawed procedure. Neither conclusion establishes which current file is best.

They do not show verified COCO mAP, reliable all-class performance, calibrated confidence scores, independent-video performance, or deployment speed.

## Required next evaluation

1. Validate architecture, class mapping, tensor shapes, and loading for each candidate checkpoint.
2. Preserve the 14-output architecture when reproducing existing checkpoints; decide explicitly how any unsupported label is handled and disclosed.
3. Use a standard COCO-compatible evaluator and preserve image IDs, box format, category mapping, and empty predictions.
4. Report mAP@0.50, mAP@0.50:0.95, per-class AP with support, and precision/recall at stated operating points.
5. Verify evaluator behavior with small cases for duplicate predictions, wrong classes, missing detections, and empty images.
6. Compare candidates on validation data, then document the selected checkpoint and threshold before final evaluation.
7. Treat the existing test as historically used and source-overlapping; add a genuinely independent assessment for stronger claims.

This is the phase-3 work specification, not a claim that evaluation has already been corrected.
