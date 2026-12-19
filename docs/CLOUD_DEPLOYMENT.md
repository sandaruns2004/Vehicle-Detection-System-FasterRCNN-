# Streamlit Community Cloud deployment

## Prepared deployment settings

- Repository: `sandaruns2004/Vehicle-Detection-System-FasterRCNN-`
- Branch: `codex/streamlit-v6-deploy`
- Main file: `app/streamlit_app.py`
- Python: **3.12**, selected in Advanced settings.
- Dependencies: `app/requirements.txt`, pinned to CPU-only torch/torchvision.
- Secrets: none required by this app.

The dashboard loads only v6 on CPU. Original archived notebooks and all six
checkpoint files are preserved; they do not all load into the app.

## Repository and LFS verification

GitHub main was at `cb855bc04d02cb46ccdc608e8b9c4d1b68d88c8a` when checked.
The v6 Git pointer declares SHA-256
`49042bd38b6678af80b27c934f7b7faded0f954f4f7502224aacc4b94db84696`
and size 165,979,528 bytes. GitHub's LFS download API returned the matching object;
a 128-byte range request returned HTTP 206 and total size 165,979,528. The response
was actual binary content, not a Git LFS text pointer. Signed download URLs were
not stored. This confirms remote availability at check time, not future quota availability.

## Cloud status

Live dashboard: https://vehicle-detection-v6-sandaru.streamlit.app/

The deployment was verified in the hosted browser. The build log confirms Python
3.12.16 and `app/requirements.txt`, including torch 2.5.1+cpu, torchvision
0.20.1+cpu and Streamlit 1.58.0. The cloud checkout materialized 1.09 GiB of LFS
content successfully. All original models remain in the repository, but the app
loads only v6. No secrets were required.

Hosted sample: test1.jpg, confidence 0.50, all vehicle classes enabled. The actual
v6 forward pass produced 9 detections: 6 cars, 1 big truck, 2 truck-xl- detections.
The annotated image, class-count chart, detection table and PNG/JSON download
controls rendered. The downloaded JSON records the v6 checkpoint and CPU device.
This verifies hosted functionality, not accuracy against ground truth or serving
capacity under load. No GPU evaluation was run.

The initial form reverted to Python 3.14; app settings were corrected to 3.12 and
the resulting build log confirms the final runtime. The first build's unconstrained
Starlette 1.11.2 / Uvicorn 0.58.0 stack produced ASGI static/media-response errors:
inference and JSON succeeded, but rendered images/PNG delivery were affected.
Deployment dependencies now pin the locally verified Starlette 0.50.0, Uvicorn
0.40.0, AnyIO 4.12.1 and httptools 0.8.0 alongside Streamlit 1.58.0.

After publishing these pins, a manual **Manage app → Reboot app** pulled and
installed the update; the cloud build log confirmed the pinned versions and CPU
wheels. The rebuilt app displayed the actual sample pixels and completed the
same 9-detection CPU result. Both `test1_v6_detected.png` and
`test1_v6_detections.json` were downloaded from the final hosted build. Results
remained visible after each download with `on_click="ignore"`.

Verified runtime commit: `f18ed5f` (subsequent documentation-only commits do not
change that application configuration). This was a functional sample check, not
a GPU benchmark or standard accuracy evaluation. Original model weights and
notebooks were not changed.

The local Streamlit app tests and localhost health check already passed; no GPU
benchmark is required for deployment. See DEPLOYMENT.md for resource limits and
remaining hosted checks.
