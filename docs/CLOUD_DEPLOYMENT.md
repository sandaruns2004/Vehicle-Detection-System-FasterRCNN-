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

Deployment is not yet verified. Streamlit Community Cloud is waiting for account
sign-in. After authentication, create the app with the settings above, inspect the
build log, and confirm a repository sample completes CPU detection and both
downloads appear. Do not call the deployment successful until the hosted app runs.

The local Streamlit app tests and localhost health check already passed; no GPU
benchmark is required for deployment. See DEPLOYMENT.md for resource limits and
remaining hosted checks.
