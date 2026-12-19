# Project documentation

Audit date: 2026-12-19. Scope: reconstruct the existing project and audit its dataset and evaluation. This section records the original audit scope. The reorganized layout now keeps notebooks in notebooks/archive/, weights in models/, samples in examples/, inference in src/vehicle_detection/ and the dashboard in app/.

## Reading order

1. [Project summary](PROJECT_SUMMARY.md): what was built, how it works, and completion status.
2. [File guide](FILE_GUIDE.md): responsibilities, inputs, outputs, and connections.
3. [Experiment history](EXPERIMENT_HISTORY.md): staged fine-tuning and checkpoint lineage.
4. [Dataset report](DATASET_REPORT.md): verified counts, integrity checks, imbalance, and split concerns.
5. [Evaluation audit](EVALUATION_AUDIT.md): saved results, metric defects, and interpretation.
6. [Next steps](NEXT_STEPS.md): prioritized fixes and acceptance criteria.

## Evidence and scope

Findings come from the current notebook JSON source and saved outputs, dataset COCO JSON files, image-file existence and SHA-256 comparisons, model_layers.txt, repository inventory, and recent Git history. Notebook cell references are **one-based positions in the stored cells array**, including Markdown and empty cells; they are not execution counters.

- **Confirmed:** directly observable in current files or this audit's read-only calculations.
- **Historical:** printed output saved in a notebook, not reproduced in this audit.
- **Inferred:** a likely explanation supported by code, with uncertainty stated.
- **Pending:** requires runtime evaluation, image review, original source information, or further work.

No notebooks were executed, no model weights were deserialized, and no training or inference was run. Image bytes were hashed, but images were not decoded for a comprehensive visual/corruption audit. Dependency compatibility, checkpoint tensor contents, performance, and a working deployment remain unverified.

The reports document the source as it stands. Saved notebook outputs and current source can diverge after edits or out-of-order execution. Checkpoint provenance is reconstructed from load/save cells, not proven by the filenames alone.

## Current state after reorganization

Phases 1–2 documentation and Phase 4 organization are complete. Historical
notebooks and model bytes remain preserved. Standard evaluation code and an existing
eight-image smoke result are available; full Phase 3 checkpoint ranking is deferred.
The laptop GPU comparison was interrupted and must not be resumed here.

- [Results: historical numbers, smoke check and caveats](RESULTS.md)
- [Provisional v6 model card](MODEL_CARD.md)
- [CPU verification and reproduction](REPRODUCIBILITY.md)
- [Streamlit deployment preparation](DEPLOYMENT.md)

The CPU-only app is now hosted at https://vehicle-detection-v6-sandaru.streamlit.app/.
A hosted sample prediction and JSON export were verified; independent-source
accuracy assessment and serving-load validation remain pending. See
[cloud deployment record](CLOUD_DEPLOYMENT.md).
The dashboard is now v6-only and CPU-only, with upload validation, a single-entry
model cache, serialized inference and explicit Detect vehicles action. Local app
tests and a server health check are recorded in [deployment preparation](DEPLOYMENT.md).
The original phases 1–2 reports preserve historical findings and should be read
with these current-state reports.
