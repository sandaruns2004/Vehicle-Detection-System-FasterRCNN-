# Lightweight reproduction and verification

## Scope

Run only CPU checks and one sample-image inference on this laptop. The full
six-checkpoint GPU comparison is deferred. Do not run archived notebooks with
“Run All”: they contain training and checkpoint-overwrite cells and old paths.

## Environment

The existing environment records Python 3.10.0, torch 2.5.1+cu121, torchvision
0.20.1+cu121, NumPy 2.0.2, Pillow 12.1.0 and pycocotools 2.0.11. A CUDA-enabled
installation can still run these checks entirely on CPU. Root requirements.txt
contains broad minimum versions rather than an exact historical lockfile.

For a new CPU-only environment, start at the repository root:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

Use the environment's Python below. Streamlit is pinned to the locally tested
1.58.0 for deployment. Other root dependencies retain broad minimum versions;
the versions above record the tested model environment.

## Obtain and verify weights

Weights belong under models/. A Git LFS clone may initially contain a tiny text
pointer rather than model bytes; retrieve the LFS content before loading:

```powershell
git lfs pull --include="models/fasterrcnn_resnet50_fpn_v6.pth"
Get-FileHash models/fasterrcnn_resnet50_fpn_v6.pth -Algorithm SHA256
```

Expected v6 SHA-256 is in [MODEL_CARD.md](MODEL_CARD.md). The loader reads this
local checkpoint with `weights_only=True`, CPU deserialization and strict matching;
it constructs the 14-output model without downloading external pretrained weights.
FrozenBatchNorm epsilon is 1e-5, matching the historical reload construction;
the initial pretrained detector used epsilon 0, a setting absent from the weights.

## Fast CPU checks

```powershell
python -B -m pytest tests -q
python -B -m unittest discover -s evaluation -p test_metrics.py -v
python -m py_compile src/vehicle_detection/__init__.py src/vehicle_detection/config.py src/vehicle_detection/model.py src/vehicle_detection/predict.py app/streamlit_app.py evaluation/metrics.py tests/test_inference.py
```

Without pytest, the same inference tests also run with the standard library:

```powershell
python -B -m unittest discover -s tests -v
```

Tests verify mapping, CPU fallback, missing-file behavior, v6 loading, default
checkpoint discovery and **one actual CPU forward pass on examples/test1.jpg**.
They check output structure, allowed labels, confidence/bounds, counts, annotation
and unchanged checkpoint/sample digests. They do not assert a particular number
of vehicles without ground truth. Seven synthetic metric tests check duplicate,
wrong-class, empty-image, missed-detection and threshold cases without model inference.

## Optional single-image CLI and dashboard

```powershell
python -m src.vehicle_detection.predict examples/test1.jpg --checkpoint models/fasterrcnn_resnet50_fpn_v6.pth --device cpu --threshold 0.5 --output reports/test1_pred.png
python -m streamlit run app/streamlit_app.py
```

The CLI is another forward pass, so it is optional after tests. No CLI or dashboard
execution is needed for the lightweight syntax checks. The dashboard explicitly
loads only v6 from models/ on CPU and uses examples/. That choice is not model ranking.

## Evidence and deferred work

### Lightweight verification completed

- `pytest tests -q`: **5 passed in 53.70 seconds**, including one CPU-only
  v6 load and one sample-image forward pass. No multi-image GPU run was started.
- `unittest discover -s evaluation -p test_metrics.py -v`: **7 passed**.
- `py_compile`: **10 Python files compiled** across src/, app/, evaluation/ and tests/.
- `.streamlit/config.toml` parsed successfully; upload limit verified as 10 MB.
- All documentation links resolve; `git diff --check` passed.
- All seven archived notebooks, six checkpoints and three annotation JSON files
  match the original smoke-run SHA-256 manifest after accounting for moved paths.
- Git LFS lists v6 as a materialized object with prefix `49042bd38b`.
  Remote availability and hosting quotas still require release verification.
- pytest 8.4.2 was added to the existing Python environment for development tests;
  model/runtime packages were not upgraded.

[RESULTS.md](RESULTS.md) preserves historical notebook outputs and the existing
eight-image original-model COCO smoke result. reports/phase3/ holds interrupted-run
setup metadata only. It contains no full benchmark or selected winner.

The current evaluation runner was authored before reorganization and still expects
root-level checkpoints; its report generator expects a completed comparison.json.
Do not invoke either as a lightweight check or as a source of historical reports.
Before a later remote benchmark, adapt discovery to models/, protect
notebooks/archive/, and record data, code, environment, model and protocol hashes.
Then compare validation AP50:95, tune thresholds on validation, and document the
test set's historical exposure and video overlap. None of that benchmark is claimed
complete here.
