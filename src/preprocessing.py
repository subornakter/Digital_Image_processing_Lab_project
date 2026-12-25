"""Color normalization, center cropping, and optional format standardization.

The preprocessing path decodes all usable images as RGB and center-crops
without resizing. Upscaling a 32x32 source would invent high-frequency detail
and distort the FFT, noise, and texture measurements used by this project.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from config import DATASETS
from src.dataset import ImageRecord

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProcessedBigGANImage:
    """BigGAN model input and the byte size of its in-memory JPEG encoding."""

    image: np.ndarray
    jpeg_size_bytes: int


def read_rgb(path: Path) -> Optional[np.ndarray]:
    """Decode an image as RGB, returning None and logging a warning if corrupt."""
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        LOGGER.warning("Skipping unreadable image: %s", path)
        return None
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def center_crop(image: np.ndarray, crop_size: int) -> Optional[np.ndarray]:
    """Return a square center crop, or None when cropping would require upscaling."""
    if crop_size < 1:
        raise ValueError("crop_size must be a positive integer.")
    if image.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D or 3D image, received shape {image.shape}.")
    height, width = image.shape[:2]
    if height < crop_size or width < crop_size:
        return None
    top = (height - crop_size) // 2
    left = (width - crop_size) // 2
    return image[top : top + crop_size, left : left + crop_size].copy()


def prepare_inference_image(
    image: np.ndarray,
    dataset_id: str,
    crop_size: int,
) -> Optional[np.ndarray]:
    """Apply the registered inference framing policy without upscaling."""
    try:
        dataset = DATASETS[dataset_id]
    except KeyError as error:
        raise ValueError(f"Unknown dataset profile: {dataset_id!r}.") from error
    if dataset.inference_mode == "whole_image_area_downscale":
        if image.ndim not in (2, 3):
            raise ValueError(
                f"Expected a 2D or 3D image, received shape {image.shape}."
            )
        height, width = image.shape[:2]
        if height < crop_size or width < crop_size:
            return None
        if (height, width) == (crop_size, crop_size):
            return image.copy()
        return cv2.resize(
            image,
            (crop_size, crop_size),
            interpolation=cv2.INTER_AREA,
        )
    if dataset.inference_mode != "center_crop":
        raise ValueError(
            f"Unsupported inference mode: {dataset.inference_mode!r}."
        )
    return center_crop(image, crop_size)


def reencode_rgb_as_jpeg(image: np.ndarray, quality: int) -> np.ndarray:
    """Round-trip an RGB image through JPEG at a fixed quality."""
    processed, _ = _jpeg_round_trip(image, quality)
    return processed


def _jpeg_round_trip(image: np.ndarray, quality: int) -> tuple[np.ndarray, int]:
    """Return decoded RGB pixels and the size of their in-memory JPEG."""
    if not 0 <= quality <= 100:
        raise ValueError("JPEG quality must be between 0 and 100.")
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("JPEG re-encoding requires an 8-bit RGB image.")
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(
        ".jpg",
        image_bgr,
        [cv2.IMWRITE_JPEG_QUALITY, quality],
    )
    if not success:
        raise RuntimeError("Could not JPEG-encode the image.")
    decoded_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded_bgr is None:
        raise RuntimeError("Could not decode the JPEG-reencoded image.")
    return cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB), int(encoded.size)


def preprocess_biggan_image(
    path: Path,
    label: str,
    real_mode: str = "crop",
    crop_size: int = 128,
    jpeg_quality: int = 90,
) -> Optional[ProcessedBigGANImage]:
    """Apply BigGAN framing, then JPEG-round-trip either class identically."""
    if label not in {"real", "fake"}:
        raise ValueError(f"Unsupported BigGAN image label: {label!r}.")
    if real_mode not in {"crop", "downscale"}:
        raise ValueError("BigGAN real_mode must be 'crop' or 'downscale'.")
    if crop_size < 1:
        raise ValueError("crop_size must be positive.")
    if not 0 <= jpeg_quality <= 100:
        raise ValueError("JPEG quality must be between 0 and 100.")

    image = read_rgb(path)
    if image is None:
        return None

    if real_mode == "crop":
        framed = center_crop(image, crop_size)
    elif label == "real":
        height, width = image.shape[:2]
        if min(height, width) < crop_size:
            LOGGER.warning(
                "Skipping real BigGAN image smaller than %dx%d on its short side: %s",
                crop_size,
                crop_size,
                path,
            )
            return None
        framed = cv2.resize(
            image,
            (crop_size, crop_size),
            interpolation=cv2.INTER_AREA,
        )
    else:
        framed = image.copy()

    if framed is None:
        LOGGER.warning(
            "Skipping BigGAN image smaller than %dx%d crop: %s",
            crop_size,
            crop_size,
            path,
        )
        return None
    encoded_image, jpeg_size_bytes = _jpeg_round_trip(framed, jpeg_quality)
    return ProcessedBigGANImage(encoded_image, jpeg_size_bytes)


def preprocess_general_image(
    path: Path,
    crop_size: int = 128,
    jpeg_quality: int = 90,
) -> Optional[ProcessedBigGANImage]:
    """Native-resolution center crop, never upscale, then fixed-quality JPEG."""
    if crop_size < 1:
        raise ValueError("crop_size must be positive.")
    if not 0 <= jpeg_quality <= 100:
        raise ValueError("JPEG quality must be between 0 and 100.")
    image = read_rgb(path)
    if image is None:
        return None
    cropped = center_crop(image, crop_size)
    if cropped is None:
        LOGGER.warning(
            "Skipping general-image sample smaller than %dx%d crop: %s",
            crop_size,
            crop_size,
            path,
        )
        return None
    encoded, jpeg_size = _jpeg_round_trip(cropped, jpeg_quality)
    return ProcessedBigGANImage(encoded, jpeg_size)


def prepare_general_rgb(
    image: np.ndarray,
    crop_size: int = 128,
    jpeg_quality: int = 90,
) -> Optional[ProcessedBigGANImage]:
    """Apply the general profile's crop-then-JPEG policy to decoded pixels."""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("General profile preprocessing requires 8-bit RGB.")
    if crop_size < 1:
        raise ValueError("crop_size must be positive.")
    if not 0 <= jpeg_quality <= 100:
        raise ValueError("JPEG quality must be between 0 and 100.")
    cropped = center_crop(image, crop_size)
    if cropped is None:
        return None
    encoded, jpeg_size = _jpeg_round_trip(cropped, jpeg_quality)
    return ProcessedBigGANImage(encoded, jpeg_size)


def preprocess_image(
    path: Path,
    crop_size: int = 32,
    reencode_jpeg_quality: Optional[int] = None,
) -> Optional[np.ndarray]:
    """Decode to RGB, optionally JPEG-round-trip, then center-crop."""
    image = read_rgb(path)
    if image is None:
        return None
    if reencode_jpeg_quality is not None:
        image = reencode_rgb_as_jpeg(image, reencode_jpeg_quality)
    cropped = center_crop(image, crop_size)
    if cropped is None:
        LOGGER.warning(
            "Skipping image smaller than %dx%d crop: %s",
            crop_size,
            crop_size,
            path,
        )
    return cropped


def reencode_records_as_jpeg(
    records: List[ImageRecord],
    output_dir: Path,
    jpeg_quality: int = 95,
) -> List[ImageRecord]:
    """Write all readable sources as same-quality JPEGs in label subfolders.

    Re-encoding standardizes container format and quality across classes. It
    does not resize or crop, so original dimensions remain available for
    resolution-aware experiments.
    """
    if not 0 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality must be between 0 and 100.")
    destination = Path(output_dir)
    encoded_records: List[ImageRecord] = []
    for index, record in enumerate(records):
        image_rgb = read_rgb(record.path)
        if image_rgb is None:
            continue
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        success, encoded = cv2.imencode(
            ".jpg",
            image_bgr,
            [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
        )
        if not success:
            LOGGER.warning("Could not JPEG-encode image: %s", record.path)
            continue
        class_dir = destination / record.label
        class_dir.mkdir(parents=True, exist_ok=True)
        output_path = class_dir / f"{index:08d}.jpg"
        try:
            output_path.write_bytes(encoded.tobytes())
        except OSError:
            LOGGER.warning("Could not write re-encoded image: %s", output_path)
            continue
        encoded_records.append(ImageRecord(path=output_path, label=record.label))
    return encoded_records
