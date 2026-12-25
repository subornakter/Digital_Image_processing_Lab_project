"""Shared configuration for the DIP image-detection project.

Dataset paths are relative to each downloaded Kaggle dataset directory. To add
a dataset, register its Kaggle slug, expected image size, root subdirectory,
and per-class directory patterns in ``DATASETS``.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DATASET_PATHS_DIR = DATA_DIR / ".dataset_paths"
FEATURES_DIR = PROJECT_ROOT / "features"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

RANDOM_SEED = 42
DEFAULT_SUBSET_PER_CLASS = 5_000
DEFAULT_GENERAL_TOTAL_PER_CLASS = 3_000
GENERAL_GENERATORS = (
    "SD21",
    "SDXL",
    "SD3",
    "DALLE3",
    "Midjourney",
)
DEFAULT_SENSITIVITY = "balanced"
INCONCLUSIVE_MARGIN = 0.10
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
COMMON_CROP_SIZE = 32
RESOLUTION_STUDY_SIZES = (32, 64, 128, 256)


@dataclass(frozen=True)
class DatasetConfig:
    """Describe a dataset source and its canonical real/fake folder layout."""

    name: str
    slug: str
    image_size: int
    root_subdir: str
    class_dirs: Dict[str, Tuple[str, ...]]
    profile: str
    domain_id: str
    inference_mode: str = "center_crop"
    provider: str = "kaggle"
    source_config: Optional[str] = None


DATASETS: Dict[str, DatasetConfig] = {
    "cifake": DatasetConfig(
        name="CIFAKE",
        slug="birdy654/cifake-real-and-ai-generated-synthetic-images",
        image_size=32,
        root_subdir="",
        class_dirs={
            "real": ("train/REAL", "test/REAL"),
            "fake": ("train/FAKE", "test/FAKE"),
        },
        profile="32px CIFAR object images; external-photo performance is limited",
        domain_id="cifake_objects",
        inference_mode="whole_image_area_downscale",
    ),
    "highres_faces": DatasetConfig(
        name="140K High-Resolution Faces",
        slug="xhlulu/140k-real-and-fake-faces",
        image_size=256,
        root_subdir="real_vs_fake/real-vs-fake",
        class_dirs={
            "real": ("train/real", "valid/real", "test/real"),
            "fake": ("train/fake", "valid/fake", "test/fake"),
        },
        profile="256px human faces; not intended for arbitrary subjects",
        domain_id="faces",
    ),
    "biggan": DatasetConfig(
        name="GenImage BigGAN",
        slug="nebula/GenImage-arrow",
        image_size=128,
        root_subdir="",
        class_dirs={
            "real": ("train/real",),
            "fake": ("train/fake",),
        },
        profile="128px ImageNet-style objects; generated images from BigGAN",
        domain_id="imagenet_objects",
        provider="huggingface",
        source_config="biggan-train",
    ),
    "general": DatasetConfig(
        name="Defactify General Image Dataset",
        slug="Rajarshi-Roy-research/Defactify_Image_Dataset",
        image_size=128,
        root_subdir="",
        class_dirs={
            "real": ("train/real",),
            "fake": ("train/fake",),
        },
        profile="Mixed general-domain real and AI-generated images",
        domain_id="general",
        inference_mode="center_crop",
        provider="huggingface",
        source_config="default",
    ),
}


def get_dataset_config(dataset_id: str) -> DatasetConfig:
    """Return a registered dataset or raise a useful error listing valid IDs."""
    try:
        return DATASETS[dataset_id]
    except KeyError as error:
        choices = ", ".join(sorted(DATASETS))
        raise ValueError(
            f"Unknown dataset '{dataset_id}'. Choose one of: {choices}."
        ) from error
