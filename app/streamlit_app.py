"""CPU-only v6 vehicle detection dashboard."""
from __future__ import annotations
import io
import json
import logging
from pathlib import Path
import sys
import threading
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
from app.image_input import decode_image
from vehicle_detection import CLASS_NAMES, VEHICLE_CLASS_IDS, annotate_image
from vehicle_detection import discover_sample_images, load_detector, predict_image

CHECKPOINT = ROOT / "models" / "fasterrcnn_resnet50_fpn_v6.pth"
LOGGER = logging.getLogger(__name__)
st.set_page_config(page_title="Vehicle Detection", page_icon="🚗", layout="wide")

@st.cache_resource(max_entries=1, show_spinner="Loading vehicle detector...")
def get_model():
    """One CPU model and inference lock per server process."""
    torch.set_num_threads(2)
    with CHECKPOINT.open("rb") as stream:
        if stream.read(100).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError("Model weights are an unresolved Git LFS pointer")
    model, device, outputs = load_detector(CHECKPOINT, device="cpu")
    if outputs != 14:
        raise ValueError("v6 requires its historical 14-output head")
    return model, device, threading.Lock()

def main():
    st.title("Vehicle Detection Dashboard")
    st.caption("Faster R-CNN · ResNet-50 FPN · v6 · CPU")
    with st.sidebar:
        st.header("Detection settings")
        st.caption("Model: v6 (provisional default)")
        threshold = st.slider("Confidence threshold", 0.05, 0.95, 0.50, 0.05)
        classes = st.multiselect("Vehicle classes", list(VEHICLE_CLASS_IDS),
                                 default=list(VEHICLE_CLASS_IDS),
                                 format_func=lambda cid: CLASS_NAMES[cid])
        st.info("Full COCO comparison is pending. Historical notebook percentages use custom IoU metrics.")
    detect, info = st.tabs(["Detect Vehicles", "Model & Audit Info"])
    with info:
        st.markdown("""
        v6 is the latest saved experiment; it has not been established as the best checkpoint.
        The model retains its 14-output head for compatibility. Only the 12 vehicle
        classes are shown; the extra output is not a vehicle category.

        The dataset's source videos overlap across splits, and bus-l- has no test
        examples. See docs/RESULTS.md and docs/MODEL_CARD.md for recorded evidence.
        """)
    with detect:
        st.caption("Still JPEG, PNG or WebP · up to 10 MB · 4096 pixels per side · 4 million pixels total")
        samples = {p.name: p for p in discover_sample_images(ROOT / "examples")}
        modes = ["Upload an image"] + (["Use repository sample"] if samples else [])
        mode = st.radio("Image source", modes, horizontal=True)
        image = None
        label = "uploaded_image"
        try:
            if mode == "Upload an image":
                uploaded = st.file_uploader("Choose a road/traffic image", type=["jpg", "jpeg", "png", "webp"])
                if uploaded is not None:
                    image = decode_image(uploaded.getvalue())
                    label = Path(uploaded.name).stem
            else:
                sample = st.selectbox("Sample image", list(samples))
                image = decode_image(samples[sample].read_bytes())
                label = Path(sample).stem
        except ValueError as exc:
            st.error(str(exc))
            return
        except Exception:
            LOGGER.exception("Image input failed")
            st.error("The image could not be opened. Please choose another image.")
            return
        if image is None:
            st.info("Upload an image or choose a sample to begin.")
            return
        st.image(image, caption="Input image", width=500)
        if not classes:
            st.info("Select at least one vehicle class.")
        if not st.button("Detect vehicles", type="primary", disabled=not classes):
            return
        try:
            model, device, lock = get_model()
        except Exception:
            LOGGER.exception("v6 model loading failed")
            st.error("The v6 model could not be loaded. Ask the app owner to check the model download and server logs.")
            return
        try:
            with st.spinner("Detecting vehicles..."), lock:
                result = predict_image(model, image, device, threshold, set(classes))
            annotated = annotate_image(image, result.detections)
            buffer = io.BytesIO()
            annotated.save(buffer, format="PNG")
        except Exception:
            LOGGER.exception("CPU prediction/rendering failed")
            st.error("Detection could not be completed. Try a smaller image or contact the app owner.")
            return
        st.image(annotated, caption="Detected vehicles", use_container_width=True)
        st.metric("Total detections", len(result.detections))
        if result.counts:
            st.bar_chart(result.counts)
            st.dataframe([{"Class": d.label_name, "Confidence": d.score,
                           "Box": str(d.bbox_xyxy)} for d in result.detections],
                         hide_index=True, use_container_width=True)
        else:
            st.info("No vehicles detected with the current settings.")
        st.download_button("Download annotated PNG", buffer.getvalue(),
                           file_name=f"{label}_v6_detected.png", mime="image/png", on_click="ignore")
        st.download_button("Download detections JSON",
                           json.dumps({"checkpoint": CHECKPOINT.name, "threshold": threshold,
                                       **result.to_dict()}, indent=2),
                           file_name=f"{label}_v6_detections.json", mime="application/json", on_click="ignore")

if __name__ == "__main__":
    main()
