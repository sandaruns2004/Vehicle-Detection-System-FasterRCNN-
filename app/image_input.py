"""Validate images before allocating tensors or loading model weights."""
import io
import warnings
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_SIDE = 4096
MAX_PIXELS = 4_000_000
FORMATS = {"JPEG", "PNG", "WEBP"}


def decode_image(data: bytes) -> Image.Image:
    """Check size, format, dimensions and integrity; return detached oriented RGB."""
    if not data:
        raise ValueError("The image file is empty. Choose a JPEG, PNG or WebP image.")
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("The image must be 10 MB or smaller.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                if image.format not in FORMATS:
                    raise ValueError("Choose a JPEG, PNG or WebP image.")
                width, height = image.size
                if max(width, height) > MAX_SIDE or width * height > MAX_PIXELS:
                    raise ValueError("Resize the image to at most 4096 pixels per side and 4 million pixels total.")
                if getattr(image, "n_frames", 1) != 1:
                    raise ValueError("Choose a still image; animated images are not supported.")
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                return ImageOps.exif_transpose(image).convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError("The image is too large. Resize it before uploading.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError("This image could not be read. Try a valid JPEG, PNG or WebP file.") from exc
