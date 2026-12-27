from io import BytesIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

IMAGE_SIZE = (224, 224)
ALLOWED_FORMATS = {"JPEG", "PNG"}


def decode_image(data: bytes, max_pixels: int = 40_000_000) -> tuple[Image.Image, np.ndarray]:
    """Decode a user image safely, apply orientation, and return RGB image and model tensor."""
    try:
        with Image.open(BytesIO(data)) as source:
            if source.format not in ALLOWED_FORMATS:
                raise ValueError("Please upload a valid JPG, JPEG, or PNG image.")
            if source.width < 64 or source.height < 64:
                raise ValueError("Image dimensions must be at least 64 × 64 pixels.")
            if source.width * source.height > max_pixels:
                raise ValueError("Image is too large to process safely (maximum 40 megapixels).")
            source.verify()
        with Image.open(BytesIO(data)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            if image.width < 64 or image.height < 64:
                raise ValueError("Image dimensions must be at least 64 × 64 pixels.")
            resized = image.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
            array = np.asarray(resized, dtype=np.float32)
            return image.copy(), np.expand_dims(array, axis=0)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("The file could not be decoded as a valid JPG or PNG image.") from exc


def is_plausible_mri(image: Image.Image) -> tuple[bool, str]:
    """Conservative quality screen; this cannot establish that an image is an MRI."""
    arr = np.asarray(image.convert("L"), dtype=np.uint8)
    if float(arr.std()) < 8:
        return False, "The image has very little visible detail or contrast."
    # Ignore a narrow edge region so black image borders do not mask the test.
    inner = arr[max(0, arr.shape[0] // 10):-max(1, arr.shape[0] // 10),
                max(0, arr.shape[1] // 10):-max(1, arr.shape[1] // 10)]
    if inner.size and float(np.mean(inner < 5)) > 0.92:
        return False, "The image appears mostly blank or outside the scan field."
    return True, ""
