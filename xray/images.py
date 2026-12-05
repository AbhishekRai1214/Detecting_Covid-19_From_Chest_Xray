from io import BytesIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000
IMAGE_FORMATS = ("JPEG", "PNG")


class InvalidImage(ValueError):
    """An upload or dataset image cannot be used by the pipeline."""


def decode_image(raw: bytes) -> Image.Image:
    if not raw or len(raw) > MAX_FILE_BYTES:
        raise InvalidImage("Choose a PNG or JPEG image up to 10 MB.")

    try:
        with Image.open(BytesIO(raw), formats=IMAGE_FORMATS) as image:
            if image.width * image.height > MAX_PIXELS:
                raise InvalidImage("Image dimensions exceed 16 megapixels.")
            if getattr(image, "n_frames", 1) != 1:
                raise InvalidImage("Choose a single-frame image.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise InvalidImage("This file could not be decoded as a PNG or JPEG image.") from exc


def image_array(image: Image.Image, size: int) -> np.ndarray:
    """Letterbox RGB pixels to a square, preserving the aspect ratio."""
    resized = ImageOps.pad(image, (size, size), Image.Resampling.BILINEAR, color="black")
    return np.asarray(resized, dtype=np.uint8)
