# Project audit: phases 1 and 2

Audit date: 2026-12-19. Scope: reconstruct the existing project and audit its dataset and evaluation. Original notebooks, checkpoints, dataset, and root README are preserved.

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
