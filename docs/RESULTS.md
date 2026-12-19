# Results and evaluation status

## What can be concluded

The project has trained checkpoints and saved prediction examples. **No completed
standard COCO comparison of all six checkpoints exists, and no best checkpoint
has been established.** v6 is the current dashboard default because it is the
latest named experiment, not because a benchmark selected it.

The full laptop GPU run was interrupted before the first checkpoint completed.
It must not be resumed on this throttled laptop. No new multi-image evaluation
was performed for this lightweight completion. Historical values below are read
from saved notebook outputs; the original notebooks and weights are preserved.

## Historical training losses

These are mean training losses, not accuracy percentages. Cell references count
stored notebook cells starting at one, including Markdown/empty cells.

| Notebook in notebooks/archive/ | Stage | Epoch losses |
|---|---|---|
| model.ipynb, cell 10 | Original, Adam LR 0.001 | 0.9720, 0.7946, 0.7429, 0.7048, 0.6831, 0.6587, 0.6468, 0.6311, 0.6220, 0.6089 |
| version_2.ipynb, cell 12 | v2 first block | 0.5969, 0.5614, 0.5470, 0.5339 |
| version_2.ipynb, cell 15 | v2 continuation | 0.5223, 0.5174, 0.5093, 0.5051 |
| version_2.ipynb, cell 20 | v3 | 0.4884, 0.4682, 0.4394, 0.4166 |
| version_3.ipynb, cell 12 | v4 | 0.3975, 0.3804, 0.3661, 0.3509 |
| version_5.ipynb, cell 11 | v5 first block | 0.3310, 0.3301, 0.3301, 0.3314 |
| version_5.ipynb, cell 14 | v5 second block | 0.2983, 0.2847, 0.2774, 0.2727 |
| version_5.ipynb, cell 18 | v6 | 0.2690, 0.2643, 0.2622, 0.2599 |

The displayed sequence totals 38 epochs if each block ran once in source order.
That is a reconstructed history, not certified checkpoint metadata. v2 and v5
were each overwritten by a later save. Lower training loss alone does not identify
the best model on unseen images. See [experiment history](EXPERIMENT_HISTORY.md).

## Historical custom IoU ratios — not COCO mAP

All rows below use confidence >0.5 and IoU >0.5. The notebook's printed
“IoU-based Accuracy” is a custom matched-prediction ratio, not standard detection
accuracy or COCO AP. It permits repeated matches to one ground-truth object and
excludes predictions on empty-ground-truth images from its denominator.

| Notebook / cell | Stage | Split | Matched / counted predictions | Historical custom ratio |
|---|---|---|---|---:|
| testing.ipynb / 8 | Original | Test | 4,396 / 7,512 | 58.52% |
| version_2.ipynb / 8 | Loaded original | Test | 4,395 / 7,509 | 58.53% |
| version_2.ipynb / 14 | v2 first block | Test | 4,356 / 7,135 | 61.05% |
| version_2.ipynb / 17 | v2 continuation | Test | 4,523 / 7,286 | 62.08% |
| version_2.ipynb / 22 | v3 | Validation | 9,651 / 14,214 | 67.90% |
| version_3.ipynb / 8 | Loaded v3 | Test | 4,383 / 6,755 | 64.89% |
| version_3.ipynb / 14 | v4 | Validation | 9,415 / 13,810 | 68.18% |
| version_5.ipynb / 8 | Loaded v4 | Validation | 9,415 / 13,813 | 68.16% |
| version_5.ipynb / 16 | v5 second block | Validation | 9,645 / 13,893 | 69.42% |
| version_6.ipynb / 8 | Loaded v6 | Test | 4,315 / 6,367 | 67.77% |

Later custom precision/recall functions count empty cases before skipping, but
still use flawed unrestricted maximum-IoU matching without one-to-one assignment.

| Notebook / cell | Stage / split | IoU | Matched / predictions / ground truth | Historical precision | Historical recall |
|---|---|---:|---|---:|---:|
| version_5.ipynb / 17 | v5 validation | >=0.5 | 9,645 / 13,911 / 13,450 | 69.33% | 71.71% |
| version_5.ipynb / 20 | v6 validation | >=0.5 | 9,624 / 13,887 / 13,450 | 69.30% | 71.55% |
| version_6.ipynb / 9 | v6 test | >=0.7 | 3,503 / 6,425 / 6,222 | 54.52% | 56.30% |

Confidence is >0.5 in these three rows. The v6 cell heading says “mAP@0.5,” but
the function actually reports a custom precision/recall point at IoU 0.7.
Different splits and IoU thresholds cannot be directly ranked together.

## Existing eight-image COCO smoke result

Source: [smoke_result.json](../reports/phase3_smoke/smoke_result.json).
This is **the original checkpoint**, not v6, on **eight validation images**.
Its purpose was load/inference/evaluator compatibility, not model selection.

| Metric | Saved smoke value |
|---|---:|
| COCO AP50:95 | 32.85% |
| COCO AP50 | 60.21% |
| COCO AP75 | 30.80% |
| COCO AR100 | 41.56% |

These are standard COCO-style calculations on a tiny subset; they do not estimate
full-split performance or establish v6 performance. The stored signature records
FP32 CUDA, batch 1, resize 800/1333, score floor 0.001, NMS 0.5, cap 100,
FrozenBatchNorm epsilon 1e-5 and checkpoint SHA-256
`28a4c517b8e8afa02cb99cd26a5cc4453da14cd3d3e9da8ab56233cc56251e83`.
Old signature paths refer to the pre-reorganization layout.

## Phase 3 caveats and next decision

- Standard evaluation code and synthetic metric tests exist, but full checkpoint
  ranking and threshold tuning remain deferred to suitable compute.
- All five apparent video groups cross train/validation/test; 1,781 pairs with
  consecutive frame numbers cross splits. This limits unseen-video claims.
- Test results were examined repeatedly during historical experiments.
- `bus-l-` has zero test examples and eight validation objects; per-class test
  performance is unmeasured. Cars dominate object counts.
- Existing weights have 14 outputs; real vehicle labels are 1–12, background is
  0, and output 13 has no training category. Do not resize the head on load.
- The first v5 block omitted enabled layer-3 parameters from its optimizer.
- Dependency/runtime differences and FrozenBatchNorm epsilon are part of the
  evaluation protocol, not fully encoded in historical state dictionaries.

Use v6 as a provisional demonstration default only. A future comparison should
rank checkpoints on full validation COCO AP50:95, select thresholds on validation,
and evaluate the winner on a clearly described test set. Additional unseen-source
data is needed for stronger generalization claims. See the
[evaluation audit](EVALUATION_AUDIT.md), [model card](MODEL_CARD.md) and
[reproduction guide](REPRODUCIBILITY.md).
