"""Image validation and local Streamlit tests; all inference explicitly uses CPU."""
import io
from pathlib import Path
import sys
from unittest.mock import patch

import pytest
from PIL import Image
import streamlit as st
from streamlit.testing.v1 import AppTest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from app.image_input import MAX_FILE_BYTES, decode_image


def encoded(size=(32, 24), format="PNG"):
    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, format=format)
    return buffer.getvalue()


@pytest.mark.parametrize("data,match", [
    (b"", "empty"), (b"not an image", "could not be read"),
    (b"x" * (MAX_FILE_BYTES + 1), "10 MB"),
    (encoded((4097, 1)), "4096"), (encoded((2001, 2000)), "4 million"),
    (encoded(format="BMP"), "JPEG, PNG or WebP"),
    (encoded()[:30], "could not be read"),
], ids=["empty", "invalid", "file-size", "side-limit", "pixel-limit", "format", "truncated"])
def test_reject_bad_images(data, match):
    with pytest.raises(ValueError, match=match):
        decode_image(data)


def test_decode_valid_image_and_orientation():
    buffer = io.BytesIO()
    image = Image.new("RGB", (32, 24))
    exif = Image.Exif()
    exif[274] = 6
    image.save(buffer, format="JPEG", exif=exif)
    decoded = decode_image(buffer.getvalue())
    assert decoded.mode == "RGB"
    assert decoded.size == (24, 32)
    assert decoded.getpixel((0, 0)) == (0, 0, 0)


def test_reject_animation():
    buffer = io.BytesIO()
    first = Image.new("RGB", (20, 20), "red")
    first.save(buffer, format="PNG", save_all=True,
               append_images=[Image.new("RGB", (20, 20), "blue")], duration=100)
    with pytest.raises(ValueError, match="still image"):
        decode_image(buffer.getvalue())


def test_cache_loads_only_v6_cpu_once():
    from app import streamlit_app as dashboard
    dashboard.get_model.clear()
    try:
        fake = (object(), torch.device("cpu"), 14)
        with patch.object(dashboard, "load_detector", return_value=fake) as loader:
            first = dashboard.get_model()
            assert dashboard.get_model() is first
            loader.assert_called_once_with(ROOT / "models" / "fasterrcnn_resnet50_fpn_v6.pth",
                                           device="cpu")
    finally:
        dashboard.get_model.clear()


def sample_app():
    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=90).run()
    assert not app.exception
    app.radio[0].set_value("Use repository sample").run()
    assert not app.exception
    assert app.selectbox[0].value == "test1.jpg"
    return app


def test_model_load_error_is_friendly():
    st.cache_resource.clear()
    with patch("vehicle_detection.load_detector", side_effect=RuntimeError("private server path")):
        app = sample_app()
        app.button[0].click().run()
        assert not app.exception
        assert "model could not be loaded" in app.error[0].value
        assert "private server path" not in app.error[0].value
    st.cache_resource.clear()


def test_prediction_error_is_friendly():
    st.cache_resource.clear()
    fake = (object(), torch.device("cpu"), 14)
    with patch("vehicle_detection.load_detector", return_value=fake), patch(
        "vehicle_detection.predict_image", side_effect=RuntimeError("private failure")
    ):
        app = sample_app()
        app.button[0].click().run()
        assert not app.exception
        assert "Detection could not be completed" in app.error[0].value
    st.cache_resource.clear()


def test_dashboard_real_single_cpu_prediction():
    """Exercise the actual v6 loader, button, rendering and downloads once on CPU."""
    import vehicle_detection
    st.cache_resource.clear()
    try:
        with patch("vehicle_detection.load_detector", wraps=vehicle_detection.load_detector) as loader, patch(
            "vehicle_detection.predict_image", wraps=vehicle_detection.predict_image
        ) as predictor:
            app = sample_app()
            loader.assert_not_called()
            predictor.assert_not_called()
            app.button[0].click().run(timeout=90)
            assert not app.exception
            assert not app.error
            loader.assert_called_once_with(ROOT / "models" / "fasterrcnn_resnet50_fpn_v6.pth",
                                           device="cpu")
            assert predictor.call_count == 1
            assert predictor.call_args.args[2].type == "cpu"
            assert app.metric[0].label == "Total detections"
            assert len(app.get("download_button")) == 2
            app.slider[0].set_value(0.6).run()
            assert predictor.call_count == 1  # controls do not automatically infer
    finally:
        st.cache_resource.clear()
