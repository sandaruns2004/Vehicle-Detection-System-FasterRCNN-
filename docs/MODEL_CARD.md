# Model card: provisional v6 vehicle detector

## Artifact and intended use

`models/fasterrcnn_resnet50_fpn_v6.pth` is the latest saved fine-tuning stage and
the current dashboard default. **It has not been selected as best by standard
full-split COCO evaluation.** Its size is 165,979,528 bytes (about 166 MB / 158 MiB).
SHA-256: `49042bd38b6678af80b27c934f7b7faded0f954f4f7502224aacc4b94db84696`.

Intended use: still-image vehicle-detection research and a Streamlit demonstration
on traffic scenes resembling the training export. Tracking, unique counting
across frames, speed measurement and operational traffic control are not validated.

## Architecture and labels

PyTorch/torchvision Faster R-CNN with ResNet-50, FPN, RPN and ROI heads.
The loader uses FrozenBatchNorm2d, strict state-dictionary matching and no pretrained
weight download. It deserializes to CPU with `weights_only=True`, then moves to
the requested device and enters evaluation mode with gradients disabled.

| Output IDs | Meaning |
|---|---|
| 0 | Background; dataset metadata calls its unused grouping entry `vehicles` |
| 1–6 | big bus, big truck, bus-l-, bus-s-, car, mid truck |
| 7–12 | small bus, small truck, truck-l-, truck-m-, truck-s-, truck-xl- |
| 13 | `extra_unused_13`: no corresponding annotated vehicle category |

The original **14-output head must be retained for checkpoint compatibility**.
The authoritative mapping is `src/vehicle_detection/config.py`. The dashboard
filters to IDs 1–12; the CLI without an allowed-label filter can expose output 13
under its explicit placeholder name. It must not be described as a vehicle type.
Detection scores are not calibrated probabilities of correctness.

## Training and measurements

Likely lineage: original → v2 → v3 → v4 → v5 → v6, reconstructed from the
archived notebooks. The final four-epoch block used grouped SGD learning rates
0.0001 for enabled backbone/FPN layers and 0.001 for RPN/ROI heads. Saved mean
loss fell from 0.2690 to 0.2599 in that block. State dictionaries do not preserve
the optimizer, complete configuration or exact historical runtime.

Historical v6 custom test ratio: **67.77%**, confidence >0.5, IoU >0.5.
Historical custom test precision/recall: **54.52% / 56.30%**, confidence >0.5,
IoU >=0.7. These use flawed matching and **are not COCO mAP**. Full-split v6
standard AP, best-checkpoint status and a tuned confidence threshold are unknown.
The dashboard's 0.50 threshold is an initial setting, not a validated optimum.
See [results and definitions](RESULTS.md).

## Data and limitations

Training: 2,634 images / 31,905 objects; validation: 966 / 13,450; test: 458 / 6,222.
There are 12 annotated vehicle classes. Cars dominate, and `bus-l-` has **no test
objects**. All five apparent source-video groups span all splits, and the test
set was used repeatedly historically. Unseen-camera, weather, location and
lighting performance are unestablished. No uncertainty interval is available.

## Provenance and maintenance

Dataset metadata records CC BY 4.0 but has an incomplete source URL and blank
contributor. Recover the original source, attribution and class definitions before
redistribution. Dataset metadata does not grant a license for project code or
weights. The first v5 training block has an optimizer mismatch documented in
[experiment history](EXPERIMENT_HISTORY.md).

Use the [CPU reproduction guide](REPRODUCIBILITY.md) for load and sample checks,
and the [deployment guide](DEPLOYMENT.md) for Streamlit and model storage. The
single-image CPU test checks software compatibility; it does not validate accuracy.
