# Vehicle Detection System Using Faster R-CNN

Image-based multi-class vehicle detection using PyTorch and `torchvision` **Faster R-CNN** with a **ResNet-50 + Feature Pyramid Network (FPN)** backbone.

**Live CPU dashboard:** https://vehicle-detection-v6-sandaru.streamlit.app/
Deployment branch: `codex/streamlit-v6-deploy`. [Hosted verification](docs/CLOUD_DEPLOYMENT.md).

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

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Launch the Streamlit Web Dashboard

```bash
streamlit run app/streamlit_app.py
```

The dashboard lets you:
- Use the v6 checkpoint on CPU with a single cached model
- Upload an image or test on `examples/test1.jpg`–`test4.jpg`
- Adjust confidence thresholds and filter vehicle classes
- Click Detect vehicles to view counts and download annotated PNGs or JSON results
- Reject oversized/corrupt uploads (10 MB, 4096 pixels per side, 4 million pixels total)

### 3. Run single-image CLI inference

```bash
python -m src.vehicle_detection.predict examples/test1.jpg --threshold 0.5 --output reports/test1_pred.png
```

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
