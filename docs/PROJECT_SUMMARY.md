# Project summary

## What you built

You built a Python image-based vehicle detector using **torchvision Faster R-CNN with a ResNet-50 backbone and Feature Pyramid Network (FPN)**. It predicts bounding boxes, vehicle categories, and confidence scores. The code does not establish a Flutter application or a CRNN model.

The main implementation uses an existing pretrained detector and fine-tunes it on the local vehicle dataset. Scratch.ipynb is a separate, incomplete attempt to implement detector components manually; it is not the demonstrated source of the saved main checkpoints.

## Tools and responsibilities

| Tool | Role evidenced in the repository |
|---|---|
| Python / Jupyter | Experiment code and saved outputs; several notebooks record Python 3.10.0 metadata |
| PyTorch | Tensors, GPU execution, gradients, Adam/SGD optimization, mixed precision, checkpoint saving/loading |
| torchvision | Faster R-CNN model, ResNet-50/FPN, replacement FastRCNNPredictor, CocoDetection, image transforms, IoU operations |
| COCO JSON / pycocotools dependency | Dataset annotations and underlying COCO loading through CocoDetection; standard COCO evaluation is not implemented in these notebooks |
| Pillow | Opening example images and RGB conversion |
| Matplotlib | Bounding-box plots and prediction examples |
| tqdm | Training/evaluation progress bars |
| NumPy | Confidence-threshold sweep and F1 calculations in the attempted PR-curve code |
| Google Colab / Drive | Hosted experiment paths; explicit Drive mounting in version_5.ipynb |
| Git / Git LFS configuration | Version control; .gitattributes assigns .pth and .jpg to LFS |

Exact PyTorch/torchvision versions are not pinned in the repository. Colab accelerator metadata is not reliable proof of actual training hardware: version_6.ipynb includes TPU metadata, while its implementation uses CUDA/CPU and no TPU execution path.

## What you did, step by step

1. Loaded a COCO-format vehicle dataset from train, valid, and test folders.
2. Converted COCO boxes from x, y, width, height into x1, y1, x2, y2.
3. Passed annotation category IDs directly into training labels and converted images to tensors. The explicit dataset transform is ToTensor; torchvision also performs model-internal preprocessing.
4. Used a custom collate function to create lists of images and targets, with batch size 4.
5. Initialized fasterrcnn_resnet50_fpn using pretrained default detection weights and replaced its prediction head with 14 outputs.
6. Trained the detection heads/RPN first, then progressively enabled FPN and deeper ResNet layers.
7. Used Adam for the original stage and SGD for later stages, with CUDA mixed precision where available. Later loops add gradient clipping.
8. Saved six named state-dictionary checkpoints, with intermediate overwrite points for v2 and v5.
9. Evaluated predictions using custom IoU-based counts and generated visual examples.
10. Started a confidence-threshold / precision-recall sweep, but no completed sweep result is saved.

See [experiment history](EXPERIMENT_HISTORY.md) for exact stages and [file guide](FILE_GUIDE.md) for the dependency map.

## How detection works

An image becomes a tensor. ResNet-50 extracts visual features; FPN represents them at several scales. The region proposal network suggests candidate boxes. ROI heads classify and refine those proposals. In evaluation mode, the detector returns boxes, labels, and scores; plotting code filters by confidence and draws the retained detections.

The project does not implement video tracking, unique vehicle counting across frames, traffic-speed estimation, or an online dashboard.

## Dataset and classes

The local export contains 4,058 images and 51,577 annotated objects: 2,634 training images, 966 validation images, and 458 test images. There are 12 annotated vehicle categories, IDs 1–12. Category 0 is a metadata grouping entry named vehicles and has no annotations.

The 14-output prediction head therefore has an extra output beyond background plus the 12 used vehicle categories. The visualization label list only covers IDs 0–12. Existing checkpoints must retain a compatible head until a deliberate migration or retraining decision is made.

One local export does not prove one original dataset source. Filename patterns indicate five apparent source-video groups, and the export's original project URL is incomplete.

## What results exist

Historical outputs show the original training loss falling from 0.9720 to 0.6089 over ten epochs. Later stages report a final training loss of 0.2599. These are optimization measurements, not percentages of correct detections.

The v6 notebook saves a custom test “IoU-based Accuracy” of 67.77%, plus custom precision 54.52% and recall 56.30% at IoU 0.7 and confidence above 0.5. None is verified standard mAP. The matching code has defects described in [the evaluation audit](EVALUATION_AUDIT.md).

## Is the project finished?

| Area | Status |
|---|---|
| Training experiments | Historical completed runs and six checkpoint files exist |
| Prediction visualization | Code and embedded outputs exist; not rerun here |
| Dataset structural integrity | Read-only checks passed; class coverage and split independence are problematic |
| Trustworthy benchmark | Not complete: standard evaluation and an independent assessment are needed |
| Reproducibility | Not complete: environment, paths, configuration, and checkpoint metadata need work |
| GitHub presentation | Existing README is incomplete and partly inaccurate; these reports supply the missing context |
| Web deployment | No application/deployment implementation found |

The appropriate description is **a trained research prototype with saved examples and provisional metrics**. The next step is to validate the existing model and evaluation, not automatically retrain or declare the latest checkpoint best.
