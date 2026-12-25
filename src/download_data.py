"""Download registered image datasets from KaggleHub or Hugging Face.

KaggleHub manages Kaggle authentication and caching. The GenImage BigGAN
provider streams a deterministic, balanced training sample into the project
data directory.
"""

import json
import logging
import tempfile
from collections.abc import Iterable, Mapping
from io import BytesIO
from pathlib import Path
from typing import Dict

import kagglehub
from PIL import Image

from config import (
    DATA_DIR,
    DATASET_PATHS_DIR,
    DEFAULT_GENERAL_TOTAL_PER_CLASS,
    DEFAULT_SUBSET_PER_CLASS,
    IMAGE_EXTENSIONS,
    DatasetConfig,
    get_dataset_config,
)

LOGGER = logging.getLogger(__name__)


def _materialize_balanced_images(
    records: Iterable[Mapping[str, object]],
    destination: Path,
    sample_per_class: int,
) -> Dict[str, int]:
    """Save a balanced image sample from GenImage's binary labels."""
    if sample_per_class < 1:
        raise ValueError("sample_per_class must be positive.")

    label_names = {0: "real", 1: "fake"}
    counts = {"real": 0, "fake": 0}
    for record in records:
        if all(count >= sample_per_class for count in counts.values()):
            break
        label = record.get("label")
        if (
            isinstance(label, bool)
            or not isinstance(label, int)
            or label not in label_names
        ):
            raise ValueError(f"Unexpected GenImage label: {label!r}.")
        class_name = label_names[label]
        if counts[class_name] >= sample_per_class:
            continue

        class_dir = destination / "train" / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        image_path = class_dir / f"image-{counts[class_name]:05d}.png"
        image_data = record.get("image")
        if isinstance(image_data, bytes):
            with Image.open(BytesIO(image_data)) as image:
                image.convert("RGB").save(image_path, format="PNG")
        elif isinstance(image_data, Image.Image):
            image_data.convert("RGB").save(image_path, format="PNG")
        else:
            raise TypeError(
                "GenImage records must contain image bytes or a decoded PIL image."
            )
        counts[class_name] += 1

    if any(count < sample_per_class for count in counts.values()):
        raise RuntimeError(
            "GenImage stream ended before a balanced sample was available: "
            f"{counts}."
        )
    return counts


def _download_general_huggingface(
    dataset_id: str,
    dataset: DatasetConfig,
    sample_per_class: int = 3000,
) -> Path:
    """Stream Defactify, split fake images equally, and stage with provenance."""
    destination = DATA_DIR / dataset_id
    if destination.is_dir():
        manifest = destination / "source_manifest.json"
        if manifest.is_file():
            LOGGER.info("Using existing general dataset sample at %s", destination)
            return destination

    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "Install project requirements to download Hugging Face datasets."
        ) from error

    stream = load_dataset(
        dataset.slug,
        dataset.source_config or "default",
        split="train",
        streaming=True,
    ).shuffle(seed=42, buffer_size=20_000)

    generator_names = {
        1: "SD21",
        2: "SDXL",
        3: "SD3",
        4: "DALLE3",
        5: "Midjourney",
    }
    real_needed = sample_per_class
    fake_per_generator = sample_per_class // 5
    fake_remainder = sample_per_class % 5
    counts = {"real": 0, "fake": 0}
    generator_counts = {name: 0 for name in generator_names.values()}
    images_manifest = []

    destination.mkdir(parents=True, exist_ok=True)
    staging = destination
    train_dir = staging / "train"
    (train_dir / "real").mkdir(parents=True, exist_ok=True)
    (train_dir / "fake").mkdir(parents=True, exist_ok=True)

    for record in stream:
        label_a = record.get("Label_A")
        label_b = record.get("Label_B")
        image_data = record.get("Image")
        if label_a == 0:
            if counts["real"] >= real_needed:
                continue
            generator = "MS_COCO"
            label_dir = train_dir / "real"
        elif label_a == 1:
            generator = generator_names.get(
                int(label_b) if isinstance(label_b, (int, str)) else -1,
                "unknown",
            )
            if generator == "unknown":
                continue
            ordinal = list(generator_names.values()).index(generator)
            target = fake_per_generator + (1 if ordinal < fake_remainder else 0)
            if generator_counts[generator] >= target:
                continue
            label_dir = train_dir / "fake" / generator
            label_dir.mkdir(parents=True, exist_ok=True)
        else:
            continue

        if isinstance(image_data, Image.Image):
            pil_image = image_data.convert("RGB")
        elif isinstance(image_data, bytes):
            with Image.open(BytesIO(image_data)) as decoded:
                pil_image = decoded.convert("RGB")
        else:
            continue

        width, height = pil_image.size
        if label_a == 0:
            output_name = f"real-{counts['real']:05d}.jpg"
            output_path = label_dir / output_name
        else:
            output_name = f"{generator}-{generator_counts[generator]:05d}.jpg"
            output_path = label_dir / output_name

        pil_image.save(output_path, format="JPEG", quality=95)
        relative_path = output_path.relative_to(staging).as_posix()
        images_manifest.append(
            {
                "relative_path": relative_path,
                "label": "real" if label_a == 0 else "fake",
                "generator": generator,
                "original_width": width,
                "original_height": height,
                "file_format": "jpeg",
            }
        )
        if label_a == 0:
            counts["real"] += 1
        else:
            counts["fake"] += 1
            generator_counts[generator] += 1

        if (
            counts["real"] >= real_needed
            and counts["fake"] >= sample_per_class
        ):
            break

    if counts["real"] < real_needed or counts["fake"] < sample_per_class:
        raise RuntimeError(
            f"General dataset stream ended before balanced sampling: {counts}, "
            f"{generator_counts}"
        )

    source_manifest = {
        "dataset": dataset.slug,
        "config": dataset.source_config,
        "provider": "huggingface",
        "split": "train",
        "shuffle_seed": 42,
        "sample_per_class": sample_per_class,
        "sample_counts": counts,
        "generator_counts": generator_counts,
        "images": images_manifest,
    }
    (staging / "source_manifest.json").write_text(
        json.dumps(source_manifest, indent=2),
        encoding="utf-8",
    )
    LOGGER.info("General dataset sample is available at %s", staging)
    return staging


def _download_huggingface_sample(
    dataset_id: str,
    dataset: DatasetConfig,
) -> Path:
    """Stream and stage the configured Hugging Face dataset sample."""
    if not dataset.source_config:
        raise ValueError(
            f"Hugging Face dataset '{dataset_id}' has no source config."
        )

    destination = DATA_DIR / dataset_id
    if destination.exists():
        existing_counts = {
            label: sum(
                1
                for folder in folders
                for path in (destination / folder).rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            for label, folders in dataset.class_dirs.items()
        }
        if all(
            count >= DEFAULT_SUBSET_PER_CLASS
            for count in existing_counts.values()
        ):
            LOGGER.info("Using existing dataset sample at %s", destination)
            return destination
        raise FileExistsError(
            f"Dataset directory already exists but is incomplete: "
            f"{destination} ({existing_counts}). Move it aside before retrying."
        )

    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "Install project requirements to download Hugging Face datasets."
        ) from error

    LOGGER.info(
        "Streaming %s (%s) from Hugging Face",
        dataset.slug,
        dataset.source_config,
    )
    stream = load_dataset(
        dataset.slug,
        dataset.source_config,
        split="train",
        streaming=True,
    ).shuffle(seed=42, buffer_size=10_000)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{dataset_id}-",
        dir=DATA_DIR,
    ) as temporary:
        staging = Path(temporary)
        counts = _materialize_balanced_images(
            stream,
            staging,
            DEFAULT_SUBSET_PER_CLASS,
        )
        source_manifest = {
            "dataset": dataset.slug,
            "config": dataset.source_config,
            "split": "train",
            "label_mapping": {"0": "real", "1": "fake"},
            "sample_per_class": DEFAULT_SUBSET_PER_CLASS,
            "sample_counts": counts,
            "shuffle_seed": 42,
            "license": "CC BY-NC-SA 4.0",
        }
        (staging / "source_manifest.json").write_text(
            json.dumps(source_manifest, indent=2),
            encoding="utf-8",
        )
        staging.rename(destination)

    LOGGER.info("Dataset sample is available at %s", destination)
    return destination


def download_dataset(dataset_id: str) -> Path:
    """Download a registered dataset and return its local root."""
    dataset = get_dataset_config(dataset_id)
    if dataset_id == "general" and dataset.provider == "huggingface":
        return _download_general_huggingface(
            dataset_id,
            dataset,
            DEFAULT_GENERAL_TOTAL_PER_CLASS,
        )
    if dataset.provider == "huggingface":
        return _download_huggingface_sample(dataset_id, dataset)
    if dataset.provider != "kaggle":
        raise ValueError(
            f"Unsupported dataset provider '{dataset.provider}' for '{dataset_id}'."
        )

    LOGGER.info("Downloading %s from Kaggle (%s)", dataset.name, dataset.slug)
    try:
        downloaded_path = kagglehub.dataset_download(dataset.slug)
    except Exception as error:
        raise RuntimeError(
            f"Could not download dataset '{dataset_id}' from Kaggle using slug "
            f"'{dataset.slug}'. Verify that the slug exists and that your "
            "Kaggle credentials are configured."
        ) from error

    path = Path(downloaded_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(
            f"KaggleHub returned a dataset path that does not exist: {path}"
        )
    DATASET_PATHS_DIR.mkdir(parents=True, exist_ok=True)
    (DATASET_PATHS_DIR / f"{dataset_id}.txt").write_text(
        str(path),
        encoding="utf-8",
    )
    if dataset_id == "general":
        manifest_images = []
        for image_path in path.rglob("*"):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                label = "real" if "real" in {p.lower() for p in image_path.parts} else "fake"
                generator = next(
                    (
                        p
                        for p in image_path.parts
                        if p.lower()
                        in {"sd21", "sdxl", "sd3", "dalle3", "midjourney"}
                    ),
                    "MS_COCO" if label == "real" else "unknown",
                )
                with Image.open(image_path) as image:
                    width, height = image.size
                    image_format = (
                        image.format or image_path.suffix.lstrip(".")
                    ).lower()
                manifest_images.append(
                    {
                        "relative_path": str(image_path.relative_to(path).as_posix()),
                        "label": label,
                        "generator": generator,
                        "original_width": width,
                        "original_height": height,
                        "file_format": image_format,
                    }
                )
        (path / "source_manifest.json").write_text(
            json.dumps(
                {
                    "dataset": dataset.slug,
                    "provider": "kaggle",
                    "config": "kaggle",
                    "images": manifest_images,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    LOGGER.info("Dataset is available at %s", path)
    return path
