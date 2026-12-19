# Vehicle Detection System Using Faster R-CNN

Image-based multi-class vehicle detection using PyTorch and `torchvision` **Faster R-CNN** with a **ResNet-50 + Feature Pyramid Network (FPN)** backbone.

**[Open the live CPU dashboard](https://vehicle-detection-v6-sandaru.streamlit.app/)**

The deployed code is merged into `main`. Streamlit currently follows
`codex/streamlit-v6-deploy`; future changes to `main` require syncing that branch
or changing the app's deployment source. [Hosted verification](docs/CLOUD_DEPLOYMENT.md).

> **Project status:** Working research prototype with 6 saved checkpoints and an interactive Streamlit dashboard. Standard COCO mAP comparison across all checkpoints is deferred to suitable compute — see [docs/README.md](docs/README.md) for the full audit, dataset findings, and experiment history.

---

## Vehicle Classes

The dataset defines 12 vehicle classes (`1`–`12`), plus `0` (`background`). Existing checkpoints use a 14-output head (`13` is an unused extra slot preserved for checkpoint compatibility).

| Class ID | Vehicle Type | Class ID | Vehicle Type |
|---|---|---|---|
| 1 | `big bus` | 7 | `small bus` |
| 2 | `big truck` | 8 | `small truck` |
| 3 | `bus-l-` | 9 | `truck-l-` |
| 4 | `bus-s-` | 10 | `truck-m-` |
| 5 | `car` | 11 | `truck-s-` |
| 6 | `mid truck` | 12 | `truck-xl-` |

---

## Quick Start

### 1. Clone the repository and retrieve weights

Install Git, [Git LFS](https://git-lfs.com/), and Python 3.12. From PowerShell:

```powershell
git lfs install
git clone --branch main https://github.com/sandaruns2004/Vehicle-Detection-System-FasterRCNN-.git vehicle-detection
cd vehicle-detection
git lfs pull --include="models/fasterrcnn_resnet50_fpn_v6.pth,examples/*"
```

The app requires the actual v6 weights (~166 MB), not a small LFS pointer file.
The research repository preserves all six original checkpoints and archived
notebooks, so a normal LFS-enabled clone may download roughly 1 GB of model files.
See [model provenance and checksum](docs/MODEL_CARD.md).

### 2. Create an environment and install CPU dependencies

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r app/requirements.txt
```

`app/requirements.txt` pins the matched **CPU-only** PyTorch/torchvision wheels
and the tested Streamlit server dependencies. Use this file for dashboard setup;
the root requirements.txt also covers research/evaluation dependencies. On Linux
or macOS, create the environment with `python3.12 -m venv .venv` and use
`.venv/bin/python` in place of `.\.venv\Scripts\python.exe` below.

### 3. Launch the Streamlit Web Dashboard

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

The dashboard lets you:
- Use the v6 checkpoint on CPU with a single cached model
- Upload an image or test on `examples/test1.jpg`–`test4.jpg`
- Adjust confidence thresholds and filter vehicle classes
- Click Detect vehicles to view counts and download annotated PNGs or JSON results
- Reject oversized/corrupt uploads (10 MB, 4096 pixels per side, 4 million pixels total)

### 4. Optional single-image CPU inference

```powershell
.\.venv\Scripts\python.exe -m src.vehicle_detection.predict examples/test1.jpg --checkpoint models/fasterrcnn_resnet50_fpn_v6.pth --device cpu --threshold 0.5 --output reports/test1_pred.png
```

No GPU is needed. The dashboard loads v6 on CPU only and preserves its historical
14-output head. v6 is a provisional default; no completed standard COCO comparison
has established a best checkpoint. [Results and limitations](docs/RESULTS.md).

---

## Repository Structure

```text
.
├── app/
│   └── streamlit_app.py          # Interactive Streamlit web dashboard
├── src/vehicle_detection/
│   ├── config.py                 # Authoritative class mapping & checkpoint discovery
│   ├── model.py                  # Portable CPU/CUDA Faster R-CNN loader
│   └── predict.py                # Single-image inference, annotation, and CLI
├── evaluation/                   # Standard COCO evaluation & metric tests
├── docs/                         # Audit, historical results, reproduction & deployment guides
├── notebooks/archive/            # Historical training & testing notebooks
├── models/                       # 6 saved Faster R-CNN checkpoints (original, v2–v6)
├── examples/                     # Sample test images (test1.jpg ... test4.jpg)
├── dataset/                      # COCO-format train / valid / test splits
├── model_layers.txt              # Saved model architecture summary
├── requirements.txt
└── .gitignore
```

---

## Documentation

Start at [docs/README.md](docs/README.md) for:
- [Project Summary](docs/PROJECT_SUMMARY.md)
- [File Guide](docs/FILE_GUIDE.md)
- [Experiment History](docs/EXPERIMENT_HISTORY.md)
- [Dataset Report](docs/DATASET_REPORT.md)
- [Evaluation Audit](docs/EVALUATION_AUDIT.md)
- [Next Steps](docs/NEXT_STEPS.md)

---

## Author

Sandaru Nethmina Samarasekara  
GitHub: https://github.com/sandaruns2004
