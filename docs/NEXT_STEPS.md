# Issues and next steps

Phases 1–2 documentation and Phase 4 reorganization are complete. The inference package and initial Streamlit dashboard exist. The following original issue register preserves the audit findings; the current completion update below takes precedence where implementation work has since progressed.

## Prioritized issue register

| ID | Priority | Evidence / issue | Next action | Acceptance criterion |
|---|---|---|---|---|
| E01 | P0: before publishing performance claims | Custom matching permits duplicate true positives and is not class-aware | Add standard detection evaluation | Duplicate, wrong-class, empty-image, and missed-detection cases behave correctly; metrics are reproducible |
| E02 | P0 | “Accuracy” and mAP labels overstate what was computed | Preserve old figures as historical custom metrics; publish verified metrics separately | Every number has checkpoint, split, threshold, definition, and provenance |
| D01 | P0 | All five apparent video groups cross splits; 1,781 consecutive-number cross-split pairs | Recover source grouping; design unseen-source assessment | Evaluation data is demonstrably independent of training, or limitation is explicitly stated |
| D02 | P0 | IDs 1–12, 14 head outputs, label list only 0–12 | Establish authoritative mapping and checkpoint compatibility strategy | Supported labels and output dimensions agree, with no silent dropping or display index errors |
| D03 | P1: before a full model-quality claim | No bus-l- test objects; severe imbalance | Report support and per-class AP; collect adequate independent coverage | Missing-support classes are marked unmeasured, and additional coverage is documented |
| T01 | P1: before retraining | First v5 block enables layer 3 gradients but omits it from optimizer | Align trainability flags, optimizer groups, clearing, and clipping | Every intended trainable parameter belongs to the optimizer; frozen/omitted gradients cannot accumulate |
| R01 | P1: before a reproducible demo | CUDA-specific loads, Colab paths, missing z.jpg | Add portable paths/device handling and a standalone prediction entry point | A fresh environment can run a supplied image without training |
| R02 | P1 | No dependency lock/configuration or reliable runtime version record | Pin a tested environment and record seeds/configuration | Fresh setup can load checkpoints and run documented checks |
| R03 | P1 | v2/v5 overwritten; state dictionaries omit experiment metadata | Create checkpoint manifest and unique future run IDs | Each model links to configuration, dataset identity, source revision, metrics, and file digest |
| D04 | P1: before dataset redistribution | Export URL incomplete, contributor blank, license only recorded in metadata | Recover original source and attribution | Dataset provenance and redistribution documentation are reviewable |
| T02 | P2 | Non-finite-loss message says stop but skips; average includes skipped batches | Define failure policy and valid-batch averaging | Run log reports skips/failures accurately and loss mean uses correct count |
| R04 | P2 | Notebook logic duplicated; root README incomplete; editor artifacts tracked | Organize repository after preserving originals | Shared modules, updated quick start, and clean tracking policy |
| D05 | P2 | Pixel decoding, visual labels, and perceptual similarity not audited | Add decode/dimension and sample-annotation review | Corruption/dimension report and reviewed examples exist |
| S01 | P2 / optional | Scratch.ipynb incomplete with saved NameError | Archive as educational experiment or scope separate completion | It cannot be mistaken for the trained production model |
| P01 | Later | No web application or runtime benchmark | Build dashboard after model selection | Upload, detect, display, and export work within chosen host resources |

P0 identifies blockers to trustworthy claims, not instructions to delete files or discard the project.

## Recommended execution order

### Step 1: make existing inference reproducible

Keep the original notebooks/checkpoints immutable. Establish a tested environment, CPU/GPU loading, a checkpoint manifest, and an inference command that uses supplied examples. Resolve the extra output class without casually resizing existing heads.

### Step 2: correct and reproduce evaluation

Implement standard metrics, test the evaluator's matching behavior, compare candidates on validation data, and document test-set history. Preserve the old metric ledger for historical context.

Deliverables for this later phase: RESULTS.md, MODEL_CARD.md, machine-readable metrics, and a selected-checkpoint record.

### Step 3: strengthen dataset evidence

Recover source attribution and class definitions, decode images, review labels, and design additional evaluation with unseen videos/cameras and sufficient rare-class coverage.

Do not relabel previously trained-on data as an independent test set. If a new group-based split is introduced within the same data, retraining from an appropriate initialization is required for an honest evaluation of that new split.

### Step 4: organize the repository

Move preserved historical notebooks into an archive, extract shared dataset/model/prediction/evaluation modules, centralize configuration, update README and ignore rules, and choose a deliberate model/data storage policy. Reorganization should preserve traceability.

### Step 5: build and review a dashboard

Use the validated checkpoint for an image-upload demonstration. Add class labels, counts, threshold control, annotated-image/detection downloads, and model limitations. Benchmark before selecting hosting. Public deployment is a separate later action.

## Information that still needs recovery

- Original dataset project URL, creator, version, and label definitions.
- Original split-generation method and actual video extraction intervals.
- Exact historical package versions and actual run hardware.
- Whether local checkpoints are the exact files that produced saved Colab outputs.
- Whether intermediate overwritten checkpoints are available elsewhere.
- Whether any test result influenced model selection.
- Intended target images, acceptable latency, hosting budget, and desired dashboard audience.

These unknowns do not prevent documentation or evaluation engineering, but they limit historical certainty and deployment decisions.

## Completion record for this audit

- [x] Read all seven main notebooks and inspect the empty notebook checkpoint.
- [x] Trace load/save dependencies and record optimizer/unfreezing stages.
- [x] Preserve historical loss and metric values with cell references.
- [x] Audit 4,058 image references and 51,577 annotations.
- [x] Check exact image duplicates and filename-derived source overlap.
- [x] Document class imbalance, missing coverage, and head/label mismatch.
- [x] Review evaluation defects and prioritize fixes.
- [x] Create linked Markdown reports.
- [ ] Execute models, reproduce metrics, or select the best checkpoint.
- [ ] Change notebooks, weights, labels, or repository layout.
- [ ] Publish a repository update or dashboard.

## Current completion update

Completed: phases 1–2 reports; archived notebooks and models in their organized
locations; shared class mapping, portable CPU/CUDA loader, single-image inference;
initial Streamlit dashboard; root requirements/README/ignore rules; lightweight
results, v6 model card, reproduction and deployment guides; CPU-only inference and
metric tests; project .streamlit/config.toml. Editor artifacts are already untracked.
The interrupted full-run progress log was removed and an explanatory note preserves
its status. Its setup JSON files and the original smoke artifacts remain intact.

Phase 3 is **partial**: metric implementation and compatibility checks exist, but
full COCO comparison, checkpoint selection and threshold tuning are uncompleted.
The old evaluation runner still expects root-level weights and needs path updates
before any future remote run. Do not run the six-model GPU comparison on this laptop.
Do not run evaluation/write_reports.py without a completed comparison; the current
RESULTS.md deliberately documents historical evidence instead.

Next actions in order:

1. Complete hosted dashboard acceptance checks and pin the host environment. The
   dashboard now uses v6 on CPU only, validates image byte/pixel bounds and decoding,
   bounds model caching to one entry, and serializes inference across sessions.
2. Retrieve and verify v6 LFS bytes in a clean checkout; resolve artifact licensing,
   source attribution and host resource capacity, then review publication separately.
3. Adapt evaluation discovery/integrity paths to the reorganized layout on suitable
   external compute. Rank by validation COCO AP50:95 and retain full per-class results.
4. Recover source-video/class definitions and collect independent-source data with
   enough rare-category examples. bus-l- has no current test support.
5. Before new training, fix the v5 optimizer mismatch, non-finite-batch accounting,
   checkpoint metadata and the extra output-head design deliberately.

v6 remains a provisional default, not a measured winner. The 67.77% saved figure is
historical custom IoU matching, not standard mAP. Phase 7 is now deployed at
https://vehicle-detection-v6-sandaru.streamlit.app/ and a hosted CPU sample plus
JSON export passed. Concurrent serving capacity is not load-tested. See
CLOUD_DEPLOYMENT.md, RESULTS.md and DEPLOYMENT.md.

Verification completed: five inference-package pytest tests passed (one CPU sample
inference), seven synthetic metric tests passed, ten Python files compiled, TOML
and local documentation links validated, and all original notebook/model/annotation
digests matched. See REPRODUCIBILITY.md for the recorded verification details.
