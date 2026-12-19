# Streamlit deployment preparation

## Hosted deployment verified

Live: https://vehicle-detection-v6-sandaru.streamlit.app/ — deployed from
`codex/streamlit-v6-deploy`. A hosted test1.jpg CPU prediction completed and its
JSON export was downloaded. See [cloud deployment record](CLOUD_DEPLOYMENT.md).

Entrypoint: `app/streamlit_app.py`. The dashboard imports src/vehicle_detection/,
loads only `models/fasterrcnn_resnet50_fpn_v6.pth` on CPU, and uses examples/ for samples.
v6 is provisional, not a proven best model. Other checkpoint files remain archived
in models/ but are never discovered or loaded by the dashboard. See [MODEL_CARD.md](MODEL_CARD.md).

Launch from the repository root with `python -m streamlit run app/streamlit_app.py`.
For Community Cloud, choose the GitHub repository/branch and set the main file to
`app/streamlit_app.py`. Select **Python 3.12** in Advanced settings (supported by
the pinned Linux CPU wheels). `app/requirements.txt` is the deployment-specific
dependency file: matched torch 2.5.1+cpu / torchvision 0.20.1+cpu from the official
CPU wheel index, NumPy 2.0.2, Pillow 12.1.0 and Streamlit 1.58.0. It takes precedence
over root requirements.txt for this entrypoint. Local app checks used Python 3.10;
the cloud Python 3.12 installation still needs build/runtime verification.
Verify dependency installation, CPU loading and a sample request
before sharing a new deployment URL. The deployment above has completed its sample check.

## Model files and Git LFS

v6 is about 166 MB (158 MiB); six weights total about 996 MB. GitHub blocks ordinary
Git files larger than 100 MiB, so use Git LFS or a separately managed artifact
download. The existing .gitattributes applies LFS to .pth and .jpg files.
[GitHub file limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).

Check `git lfs ls-files`, `git lfs status` and the v6 SHA-256 before release. A clean
clone must contain actual model bytes, not the short LFS pointer. `.gitattributes`
alone does not prove that an existing committed blob was stored through LFS.
Do not rewrite existing history as part of routine deployment preparation.
The current local check does list v6 as an LFS object (`49042bd38b`) and its
materialized file matches the model-card SHA-256; remote download remains a release check.

Streamlit documents Community Cloud support for LFS repositories. Verify that the
account's LFS storage/bandwidth quotas permit deployment downloads. For a smaller
deployment checkout, ship only v6 and the samples; retain all six originals in the
research repository. Alternatively, explicitly provision a versioned model artifact,
verify its checksum, and place it in models/ before app startup; automatic downloading
is not implemented in the current app.
[Streamlit file organization](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization),
[LFS quotas](https://docs.github.com/en/billing/concepts/product-billing/git-lfs).

## CPU, memory and caching

Plan for CPU hosting; do not assume a CUDA device is available. Streamlit's resource
page lists approximate historical limits of up to 2 CPU cores and 2.7 GB memory,
and explicitly says limits can change. Check the current host allocation before
publishing. Weight size on disk is much smaller than total runtime memory, which
also includes model tensors, image resizing, activations and cached instances.
[Resource limits](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app).

The app has a no-argument `st.cache_resource(max_entries=1)` loader for v6 on CPU,
with two PyTorch CPU threads. Each server process holds at most one cached detector.
A lock shared with the detector serializes forward passes across sessions. This
bounds concurrent model activation memory, not the memory of all connected sessions.
Model loading occurs only after clicking **Detect vehicles**. Changing controls or
downloading results does not rerun inference automatically. Results are shown for
the explicit detection run; click Detect vehicles again after changing inputs.
Missing/corrupt weights, unresolved LFS pointers and inference failures show friendly
messages; full diagnostics remain in server logs. Serving capacity under concurrent
load still needs host-side validation.
[Streamlit resource guidance](https://docs.streamlit.io/knowledge-base/deploy/resource-limits).

## Repository configuration

`.streamlit/config.toml` sets headless mode, disables run-on-save and usage telemetry,
uses a light theme, keeps CORS/XSRF protections enabled and caps uploaded files at
10 MB. Start Streamlit from the repo root so the project config is used.
The limit applies to uploaded image bytes, not model files. The same validation
also checks JPEG/PNG/WebP content, a maximum side of 4096 pixels, at most 4,000,000
pixels total, one frame, and valid decoding. Empty, oversized, corrupt, unsupported
and animated images are rejected before weights are loaded. EXIF orientation is
applied before RGB conversion. Decompression-bomb warnings/errors are rejected.
[Configuration](https://docs.streamlit.io/develop/api-reference/configuration/config.toml),
[upload limits](https://docs.streamlit.io/knowledge-base/deploy/increase-file-uploader-limit-streamlit-cloud).

## Release checks still required

- Streamlit is pinned to the locally tested 1.58.0. Pin matched torch/torchvision for the host;
  prefer CPU wheels on CPU-only hosting to reduce dependency size.
- Retrieve v6 via LFS and verify its documented checksum in a clean checkout.
- Run the documented CPU tests and validate a hosted sample and upload manually.
- Verify memory and responsiveness for the deployed host and expected active sessions.
- Keep the UI explicit that notebook percentages are historical custom metrics;
  do not advertise 67.77% as COCO mAP or a best-checkpoint result.
- Resolve dataset/weight/code licensing and provenance before redistribution.

These are release checks, not completed performance or production-readiness claims.

## Local deployment verification

Streamlit 1.58.0 AppTest exercised the actual dashboard with v6 and test1.jpg:
one CPU forward pass rendered a detection result and both PNG/JSON downloads.
Changing a control did not run inference again. Twelve other dashboard/validation
cases passed, covering file and pixel limits, bad formats/decoding, EXIF rotation,
animation rejection, single-entry CPU model reuse and friendly load/prediction
errors. Large generated pytest case IDs were shortened for Windows; affected
validation cases were rerun without repeating the real forward pass.

A local server bound to 127.0.0.1 returned HTTP 200 from /_stcore/health and was
then stopped. Python compilation and git whitespace checks passed. Original model,
notebook and annotation hashes still match the saved manifest. No GPU benchmarks
were run. These checks establish local compatibility; hosted capacity remains unmeasured.
