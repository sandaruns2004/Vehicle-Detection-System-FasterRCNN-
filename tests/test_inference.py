"""CPU-only checks; one real sample forward pass, no benchmark or dataset loop."""
import hashlib
import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from PIL import Image
from vehicle_detection import CLASS_NAMES, VEHICLE_CLASS_IDS, load_detector, predict_image
from vehicle_detection import annotate_image, discover_checkpoints, resolve_device


class InferenceTests(unittest.TestCase):
    def test_mapping(self):
        self.assertEqual(VEHICLE_CLASS_IDS, tuple(range(1, 13)))
        self.assertEqual(set(CLASS_NAMES), set(range(14)))
        self.assertEqual(CLASS_NAMES[0], "background")
        self.assertEqual(CLASS_NAMES[3], "bus-l-")
        self.assertEqual(CLASS_NAMES[13], "extra_unused_13")
        self.assertNotIn(13, VEHICLE_CLASS_IDS)

    def test_cpu_fallback(self):
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(resolve_device("cuda").type, "cpu")
            self.assertEqual(resolve_device("cpu").type, "cpu")

    def test_missing_checkpoint(self):
        with self.assertRaises(FileNotFoundError):
            load_detector(ROOT / "models" / "not_present.pth", device="cpu")

    def test_cpu_checkpoint_and_single_sample(self):
        """Load v6 strictly and infer exactly once at the model's default resolution."""
        checkpoint = ROOT / "models" / "fasterrcnn_resnet50_fpn_v6.pth"
        sample = ROOT / "examples" / "test1.jpg"
        def sha(path):
            h = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(chunk)
            return h.hexdigest()
        before = (sha(checkpoint), sha(sample))
        old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            # Any accidental GPU transfer or pretrained-weight download fails this test.
            with patch("torch.cuda.is_available", return_value=False), patch(
                "torch.hub.download_url_to_file", side_effect=AssertionError("Unexpected download")
            ):
                model, device, outputs = load_detector(checkpoint, device="cpu")
                self.assertEqual(outputs, 14)
                self.assertEqual(device.type, "cpu")
                self.assertFalse(model.training)
                self.assertTrue(all(p.device.type == "cpu" and not p.requires_grad
                                    for p in model.parameters()))
                with Image.open(sample) as image:
                    result = predict_image(model, image, device, allowed_labels=set(VEHICLE_CLASS_IDS))
                    self.assertEqual(result.image_size, image.size)
                    self.assertEqual(result.device, "cpu")
                    self.assertEqual(result.counts, dict(Counter(d.label_name for d in result.detections)))
                    for detection in result.detections:
                        self.assertIn(detection.label_id, VEHICLE_CLASS_IDS)
                        self.assertEqual(detection.label_name, CLASS_NAMES[detection.label_id])
                        self.assertGreaterEqual(detection.score, 0.5)
                        self.assertLessEqual(detection.score, 1.0)
                        x1, y1, x2, y2 = detection.bbox_xyxy
                        self.assertTrue(0 <= x1 <= x2 <= image.width)
                        self.assertTrue(0 <= y1 <= y2 <= image.height)
                    self.assertEqual(annotate_image(image, result.detections).size, image.size)
                    self.assertEqual(result.to_dict()["total_detections"], len(result.detections))
            self.assertEqual(before, (sha(checkpoint), sha(sample)))
        finally:
            torch.set_num_threads(old_threads)

    def test_discovery_prefers_v6(self):
        self.assertEqual(discover_checkpoints(ROOT)[0].name, "fasterrcnn_resnet50_fpn_v6.pth")


if __name__ == "__main__":
    unittest.main()
