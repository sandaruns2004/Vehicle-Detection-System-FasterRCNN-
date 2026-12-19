# Experiment history

This is a reconstruction from notebook source and saved outputs, not a newly executed experiment log. Source references are one-based stored cell positions.

## Shared setup

The main pipeline uses torchvision fasterrcnn_resnet50_fpn, a 14-output FastRCNNPredictor, COCO category IDs without remapping, ToTensor, and batch size 4. Training is shuffled; validation/test loading is not. The original notebook initializes pretrained detection weights. Later notebooks load a previous checkpoint.

RPN proposes objects, ROI heads classify/refine them, FPN combines feature scales, and ResNet body layers supply features. Progressively unfreezing these components adapts more of the pretrained network to vehicle images.

## Recorded training stages

All later SGD configurations use momentum 0.9 and weight decay 0.0005. Losses below are saved mean total training losses by epoch.

| Stage | Notebook / cells | Intended trainable components | Optimizer | Epoch losses | Save |
|---|---|---|---|---|---|
| Original | model.ipynb 8–11 | RPN + ROI heads; backbone frozen in source | Adam, LR 0.001 | 0.9720, 0.7946, 0.7429, 0.7048, 0.6831, 0.6587, 0.6468, 0.6311, 0.6220, 0.6089 | Original .pth |
| v2 first stage | version_2.ipynb 10–13 | RPN + ROI + FPN | SGD, LR 0.005 | 0.5969, 0.5614, 0.5470, 0.5339 | v2, first save |
| v2 continuation | version_2.ipynb 15–16 | Same components; reuses in-memory optimizer | Same SGD | 0.5223, 0.5174, 0.5093, 0.5051 | v2 overwritten |
| v3 | version_2.ipynb 18–21 | Above + ResNet layers 3 and 4 | New SGD, LR 0.005 | 0.4884, 0.4682, 0.4394, 0.4166 | v3 |
| v4 | version_3.ipynb 10–13 | RPN + ROI + FPN + layers 3 and 4 | New SGD, LR 0.005 | 0.3975, 0.3804, 0.3661, 0.3509 | v4 |
| v5 first stage | version_5.ipynb 9–12 | Flags enable RPN + ROI + FPN + layers 3 and 4; optimizer omits layer 3 | SGD: layer 4/FPN LR 0.0001; RPN/ROI LR 0.001 | 0.3310, 0.3301, 0.3301, 0.3314 | v5, first save |
| v5 second stage | version_5.ipynb 13–15 | RPN + ROI + FPN + layers 2, 3, 4 | New SGD: body/FPN LR 0.0001; RPN/ROI LR 0.001 | 0.2983, 0.2847, 0.2774, 0.2727 | v5 overwritten |
| v6 | version_5.ipynb 18–19 | Same as v5 second stage | New SGD, same grouped rates | 0.2690, 0.2643, 0.2622, 0.2599 | v6 |

The displayed chain contains ten original epochs plus seven four-epoch blocks: **38 recorded epochs if the blocks ran once in the intended sequence**. That is not a certified lifetime training total. Several execution counters are missing, files can have been rerun, and old checkpoint saves can have been replaced.

## What changed over time

- The original stage trains the proposal and detection parts while retaining pretrained backbone features.
- v2 enables FPN learning, changes Adam to SGD, and continues for a second block without recreating the optimizer.
- v3 and v4 adapt deeper ResNet layers.
- v5 reduces learning rates for feature extraction and later adds layer 2 to the explicitly optimized groups.
- v6 continues with the same grouped rates but recreates SGD, resetting momentum state at that point.
- Later loops use mixed precision when CUDA is available, unscale gradients, and clip total gradient norm to 10.

Lower training loss indicates a better fit to the training objective; it does not establish better unseen-image detection.

## v5 optimizer mismatch

In version_5.ipynb cell 9, layer 3 parameters have requires_grad=True. Cell 11's optimizer lists layer 4, FPN, RPN, and ROI heads only. Therefore layer 3 is not updated by that optimizer even though it receives gradients.

Because optimizer.zero_grad() only clears its own parameter groups, omitted layer-3 gradients can accumulate. The clipping call covers model.parameters(), so those gradients can also affect the clipping norm. This is a code-level issue; this audit does not quantify its effect on the stored weights. Cell 14 later includes layers 2, 3, and 4 explicitly.

## Checkpoint overwrite and provenance limitations

- version_2.ipynb saves v2 after four and eight additional epochs at the same path.
- version_5.ipynb saves v5 after its first and second blocks at the same path.
- The overwritten intermediate weights are not separately named in the present root. Their printed metrics remain, but the corresponding intermediate checkpoint may not be recoverable from these files.
- The latest suffix denotes sequence, not a documented best-validation selection.
- Save calls do not preserve optimizer/scaler state, seeds, full configuration, or epoch metadata.
- model_layers.txt is a snapshot of trainability flags, not proof of every historical stage.
- Recent Git commit dates span January–February 2026, but commit dates do not establish exact training dates. Dataset export metadata dates to 2022 and is not a model-training date.

## Other experiment branches

Scratch.ipynb builds a custom ResNet/RPN/ROI/head sketch. Cell 18 ends with NameError because train_dataloader is undefined. Cell 19 also uses with torch.no_grad rather than calling torch.no_grad(). Anchor/proposal/target matching would need further implementation review before treating this as a working detector. There is no demonstrated connection from this branch to the six main checkpoints.

version_5.ipynb cell 21 attempts a precision-recall sweep across 21 confidence thresholds. Only initial progress is saved; no completed curve or best-F1 result is established.

See [evaluation audit](EVALUATION_AUDIT.md) for the complete historical metric ledger.
