"""Minimal Streamlit dashboard for Faster R-CNN vehicle detection."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys

from PIL import Image
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vehicle_detection import (  # noqa: E402
    CLASS_NAMES,
    VEHICLE_CLASS_IDS,
    annotate_image,
    discover_checkpoints,
    discover_sample_images,
    load_detector,
    predict_image,
    resolve_device,
)

st.set_page_config(
    page_title="Vehicle Detection — Faster R-CNN",
    page_icon="🚗",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading Faster R-CNN checkpoint...")
def get_model(checkpoint_path: str, device_name: str):
    return load_detector(checkpoint_path, device=device_name)


def image_to_png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def main() -> None:
    st.title("Vehicle Detection Dashboard")
    st.caption("Faster R-CNN (ResNet-50 FPN) — Local prototype & inspection UI")

    checkpoints = discover_checkpoints(ROOT)
    if not checkpoints:
        st.error("No `.pth` model checkpoints found in the repository root or `models/`.")
        st.stop()

    with st.sidebar:
        st.header("Model & Inference")
        ckpt_names = [p.name for p in checkpoints]
        selected_name = st.selectbox("Checkpoint", ckpt_names, index=0)
        selected_ckpt = next(p for p in checkpoints if p.name == selected_name)

        auto_device = resolve_device().type
        device_options = ["cuda", "cpu"] if auto_device == "cuda" else ["cpu"]
        device_choice = st.selectbox("Device", device_options, index=0)

        threshold = st.slider("Confidence threshold", min_value=0.05, max_value=0.95, value=0.50, step=0.05)

        vehicle_labels = {cid: CLASS_NAMES[cid] for cid in VEHICLE_CLASS_IDS}
        selected_classes = st.multiselect(
            "Filter vehicle classes",
            options=list(vehicle_labels.keys()),
            default=list(vehicle_labels.keys()),
            format_func=lambda cid: f"{cid}: {vehicle_labels[cid]}",
        )

        st.divider()
        st.info(
            "Note: Standard COCO mAP comparison across checkpoints is still pending "
            "(Phase 3 was interrupted). Treat historical notebook scores as provisional."
        )

    tab_detect, tab_info = st.tabs(["Detect Vehicles", "Model & Audit Info"])

    with tab_detect:
        sample_images = discover_sample_images(ROOT)
        source_mode = st.radio(
            "Image source",
            options=["Upload an image", "Use repository sample"] if sample_images else ["Upload an image"],
            horizontal=True,
        )

        input_image: Image.Image | None = None
        image_label = "uploaded_image"

        if source_mode == "Upload an image":
            uploaded = st.file_uploader("Choose a road/traffic image", type=["jpg", "jpeg", "png", "webp"])
            if uploaded is not None:
                input_image = Image.open(uploaded)
                image_label = Path(uploaded.name).stem
        else:
            sample_map = {p.name: p for p in sample_images}
            chosen_sample = st.selectbox("Sample image", list(sample_map.keys()))
            sample_path = sample_map[chosen_sample]
            input_image = Image.open(sample_path)
            image_label = sample_path.stem

        if input_image is None:
            st.info("Upload an image or select a sample image to run vehicle detection.")
        else:
            model, device, num_classes = get_model(str(selected_ckpt), device_choice)
            allowed = set(selected_classes)
            result = predict_image(
                model,
                input_image,
                device=device,
                score_threshold=threshold,
                allowed_labels=allowed,
            )
            annotated = annotate_image(input_image, result.detections)

            col_orig, col_pred = st.columns(2)
            with col_orig:
                st.subheader("Original Image")
                st.image(input_image, use_container_width=True)
            with col_pred:
                st.subheader("Detections")
                st.image(annotated, use_container_width=True)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Detections", len(result.detections))
            m2.metric("Inference Time", f"{result.inference_ms:.1f} ms")
            m3.metric("Device", result.device.upper())
            m4.metric("Model Outputs", str(num_classes))

            if result.counts:
                c_left, c_right = st.columns([1, 1])
                with c_left:
                    st.subheader("Vehicle Counts by Class")
                    st.bar_chart(result.counts)
                with c_right:
                    st.subheader("Detection Details")
                    rows = [
                        {
                            "Class": d.label_name,
                            "Confidence": d.score,
                            "Box (x1, y1, x2, y2)": ", ".join(str(v) for v in d.bbox_xyxy),
                        }
                        for d in result.detections
                    ]
                    st.dataframe(rows, use_container_width=True, hide_index=True)
            else:
                st.warning("No vehicles detected above the selected confidence threshold.")

            dl1, dl2 = st.columns(2)
            with dl1:
                st.download_button(
                    label="Download Annotated PNG",
                    data=image_to_png_bytes(annotated),
                    file_name=f"{image_label}_{selected_ckpt.stem}_detected.png",
                    mime="image/png",
                )
            with dl2:
                payload = {
                    "checkpoint": selected_ckpt.name,
                    "threshold": threshold,
                    **result.to_dict(),
                }
                st.download_button(
                    label="Download Detections JSON",
                    data=json.dumps(payload, indent=2),
                    file_name=f"{image_label}_{selected_ckpt.stem}_detections.json",
                    mime="application/json",
                )

    with tab_info:
        st.subheader("Project & Audit Summary")
        st.markdown(
            """
            - **Architecture**: `torchvision` Faster R-CNN with ResNet-50 + FPN backbone.
            - **Classes**: 12 annotated vehicle classes (`1`–`12`) + `0` background. Saved checkpoints have a **14-output head** (slot `13` is an unused extra output preserved for checkpoint compatibility).
            - **Dataset**: 4,058 images / 51,577 annotations (`2,634` train, `966` valid, `458` test). Note: `bus-l-` has 0 test examples, and apparent source-video groups span splits.
            - **Checkpoints**: 6 saved `.pth` files (`fasterrcnn_resnet50_fpn.pth` and `v2`–`v6`, ~166 MB each).
            - **Evaluation Status**: Historical notebook metrics (e.g., v6 custom 67.77% IoU-based accuracy) used non-standard matching. Standard COCO mAP evaluation (`evaluation/run_evaluation.py`) passed its 8-image smoke test; full 6-checkpoint validation is pending.
            - **Documentation**: See `docs/README.md` for the full audit reports (`PROJECT_SUMMARY.md`, `FILE_GUIDE.md`, `EXPERIMENT_HISTORY.md`, `DATASET_REPORT.md`, `EVALUATION_AUDIT.md`, `NEXT_STEPS.md`).
            """
        )


if __name__ == "__main__":
    main()
