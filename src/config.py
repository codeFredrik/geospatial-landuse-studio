"""Central configuration and locked hyperparameters for the Geospatial GenAI mini-project."""

from __future__ import annotations

import os
import random
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional on Colab
    load_dotenv = None

# Paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
MODELS_DIR: Path = PROJECT_ROOT / "models"

for _dir in (DATA_DIR, OUTPUTS_DIR, MODELS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

if load_dotenv is not None and (PROJECT_ROOT / ".env").exists():
    load_dotenv(PROJECT_ROOT / ".env", override=False)

# Student & Project Metadata
STUDENT_NAME: str = os.getenv("STUDENT_NAME", "Fredrik Roshan B")
REGISTER_NO: str = os.getenv("REGISTER_NO", "2548312")
DOMAIN: str = os.getenv("DOMAIN", "Geospatial")

# Locked Personal Parameters
SEED: int = int(os.getenv("SEED", 8312))
TOP_K: int = int(os.getenv("TOP_K", 10))
LR: float = float(os.getenv("LR", 5e-5))
IMG_RES: int = int(os.getenv("IMG_RES", 32))
N_TRAIN_IMAGES: int = int(os.getenv("N_TRAIN_IMAGES", 800))
GAN_LATENT_DIM: int = int(os.getenv("GAN_LATENT_DIM", 64))
VAE_BETA: float = float(os.getenv("VAE_BETA", 2.0))
DIFFUSION_T: int = int(os.getenv("DIFFUSION_T", 500))
NOISE_SCHEDULE: str = os.getenv("NOISE_SCHEDULE", "cosine")

LOCAL_EUROSAT_DIR: str = os.getenv(
    "LOCAL_EUROSAT_DIR",
    r"C:\Users\Fredrik\vscode_projects\Notebooks\datasets\EuroSAT_RGB",
)

SELECTED_CLASSES: list[str] = [
    "AnnualCrop",
    "Forest",
    "Highway",
    "Industrial",
    "Residential",
    "River",
]

TARGET_WORDS: list[str] = [
    "impervious",
    "chlorophyll",
    "multispectral",
    "deforestation",
    "coniferous",
    "topography",
    "arable",
    "estuary",
    "suburban",
    "cartography",
]


def resolve_eurosat_root(base_dir: str | Path | None = None) -> Path:
    """Resolve the directory directly containing EuroSAT class subfolders.

    Handles both flat extraction (`<base>/AnnualCrop/...`) and nested archive
    extraction (`<base>/EuroSAT_RGB/AnnualCrop/...` or `<base>/2750/AnnualCrop/...`).
    """
    base = Path(base_dir or LOCAL_EUROSAT_DIR)
    for candidate in (base, base / "EuroSAT_RGB", base / "2750"):
        if candidate.is_dir() and (candidate / "AnnualCrop").is_dir():
            return candidate
    return base


def set_global_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy, and PyTorch (when installed) for reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
