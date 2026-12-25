"""Registry-driven dataset discovery and image metadata reporting.

Real and generated images must be sampled consistently. This loader uses the
same deterministic per-class subset rule for both classes and reports their
original size and file-format distributions so dataset-specific biases can be
identified before feature extraction.
"""

import logging
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2

from config import (
    DATA_DIR,
    DATASET_PATHS_DIR,
    DEFAULT_SUBSET_PER_CLASS,
    IMAGE_EXTENSIONS,
    DatasetConfig,
    get_dataset_config,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ImageRecord:
    """A discovered image path and its binary semantic label."""

    path: Path
    label: str
    generator: Optional[str] = None


def _resolve_root(
    dataset_id: str,
    dataset: DatasetConfig,
    dataset_root: Optional[Path],
) -> Path:
    """Resolve the configured dataset directory, with a useful missing-data error."""
    if dataset_root is not None:
        root = Path(dataset_root).expanduser().resolve()
    else:
        root = (DATA_DIR / dataset_id).resolve()
        if not root.is_dir():
            saved_path = DATASET_PATHS_DIR / f"{dataset_id}.txt"
            if saved_path.is_file():
                saved_root = saved_path.read_text(encoding="utf-8").strip()
                if not saved_root:
                    raise ValueError(
                        f"Saved KaggleHub path is empty: {saved_path}. "
                        f"Download '{dataset_id}' again."
                    )
                root = Path(saved_root).expanduser().resolve()
    if dataset.root_subdir:
        root = root / Path(dataset.root_subdir)
    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset directory was not found: {root}. Download it first with "
            f"`python main.py download --dataset {dataset_id}` "
            "or pass dataset_root explicitly."
        )
    return root


def load_dataset(
    dataset_id: str,
    dataset_root: Optional[Path] = None,
    subset_per_class: Optional[int] = DEFAULT_SUBSET_PER_CLASS,
    full_dataset: bool = False,
    seed: int = 42,
    split: Optional[str] = None,
) -> List[ImageRecord]:
    """Discover registered class folders and return a reproducible balanced sample.

    ``dataset_root`` is the directory returned by ``download_dataset`` or an
    extracted local dataset root. Set ``full_dataset`` to bypass the default
    5,000-images-per-class cap. Set ``split`` to keep official train, validation,
    or test folders separate; ``None`` searches every configured folder.
    """
    dataset = get_dataset_config(dataset_id)
    root = _resolve_root(dataset_id, dataset, dataset_root)
    generator_by_path: Dict[str, str] = {}
    manifest_path = root / "source_manifest.json"
    if dataset_id == "general" and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for item in manifest.get("images", []):
            relative_path = item.get("relative_path")
            generator = item.get("generator")
            if relative_path and generator:
                generator_by_path[str(relative_path).replace("\\", "/")] = str(generator)
    if split not in (None, "train", "valid", "test"):
        raise ValueError("split must be 'train', 'valid', 'test', or None.")
    if subset_per_class is not None and subset_per_class < 1:
        raise ValueError("subset_per_class must be positive or None.")

    rng = random.Random(seed)
    records: List[ImageRecord] = []
    for label, folders in dataset.class_dirs.items():
        paths = set()
        selected_folders = [
            folder
            for folder in folders
            if split is None or Path(folder).parts[0] == split
        ]
        if split is not None and not selected_folders:
            raise ValueError(
                f"Dataset '{dataset_id}' has no configured '{split}' folders "
                f"for class '{label}'."
            )
        for folder in selected_folders:
            class_dir = root / Path(folder)
            if class_dir.is_dir():
                paths.update(
                    path
                    for path in class_dir.rglob("*")
                    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
                )
        class_paths = sorted(paths, key=lambda path: str(path).lower())
        if not class_paths:
            expected = ", ".join(f"{root / folder}" for folder in folders)
            raise FileNotFoundError(
                f"No supported {label} images found for '{dataset_id}'. "
                f"Expected images under: {expected}"
            )
        if not full_dataset and subset_per_class is not None:
            rng.shuffle(class_paths)
            if dataset_id == "general" and label == "fake":
                grouped: Dict[str, List[Path]] = {}
                for path in class_paths:
                    generator = next(
                        (
                            part
                            for part in path.parts
                            if part
                            in {"SD21", "SDXL", "SD3", "DALLE3", "Midjourney"}
                        ),
                        "unknown",
                    )
                    grouped.setdefault(generator, []).append(path)
                generators = sorted(generator for generator in grouped if generator != "unknown")
                if not generators:
                    generators = sorted(grouped)
                per_generator = subset_per_class // len(generators)
                remainder = subset_per_class % len(generators)
                selected_fake: List[Path] = []
                for index, generator in enumerate(generators):
                    group = grouped.get(generator, [])
                    rng.shuffle(group)
                    target = per_generator + (1 if index < remainder else 0)
                    selected_fake.extend(group[:target])
                class_paths = selected_fake
            else:
                class_paths = class_paths[:subset_per_class]
        records.extend(
            ImageRecord(
                path=path,
                label=label,
                generator=(
                    generator_by_path.get(
                        path.relative_to(root).as_posix(),
                        next(
                            (
                                part
                                for part in path.parts
                                if part in {
                                    "SD21",
                                    "SDXL",
                                    "SD3",
                                    "DALLE3",
                                    "Midjourney",
                                }
                            ),
                            "unknown",
                        ),
                    )
                    if dataset_id == "general"
                    else None
                ),
            )
            for path in class_paths
        )
        LOGGER.info("Discovered %d %s images", len(class_paths), label)

    return records


def summarize_dataset(records: List[ImageRecord]) -> Dict[str, Dict[str, object]]:
    """Report source image dimensions and extensions separately for each class."""
    summary: Dict[str, Dict[str, object]] = {}
    for label in sorted({record.label for record in records}):
        sizes: Counter[Tuple[int, int]] = Counter()
        formats: Counter[str] = Counter()
        unreadable = 0
        for record in records:
            if record.label != label:
                continue
            image = cv2.imread(str(record.path), cv2.IMREAD_UNCHANGED)
            if image is None:
                unreadable += 1
                continue
            height, width = image.shape[:2]
            sizes[(width, height)] += 1
            formats[record.path.suffix.lower().lstrip(".")] += 1
        summary[label] = {
            "count": sum(sizes.values()) + unreadable,
            "size_distribution": {
                f"{width}x{height}": count
                for (width, height), count in sorted(sizes.items())
            },
            "format_distribution": dict(sorted(formats.items())),
            "unreadable": unreadable,
        }
    return summary

