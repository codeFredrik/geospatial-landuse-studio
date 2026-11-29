"""Verify or download the EuroSAT RGB dataset and summarize selected classes."""

from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests

from src.config import LOCAL_EUROSAT_DIR, SELECTED_CLASSES, resolve_eurosat_root

EUROSAT_DOWNLOAD_URLS = [
    "https://zenodo.org/record/7711810/files/EuroSAT_RGB.zip",
    "https://madm.dfki.de/files/sentinel/EuroSAT.zip",
]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def _count_images_in_dir(directory: Path) -> int:
    return sum(
        1
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _has_valid_classes(root: Path) -> bool:
    if not root.is_dir():
        return False
    return all(
        (root / cls_name).is_dir() and _count_images_in_dir(root / cls_name) > 0
        for cls_name in SELECTED_CLASSES
    )


def download_eurosat_rgb(target_dir: Path) -> Path:
    """Download and extract EuroSAT RGB into `target_dir` if missing/empty."""
    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir / "EuroSAT_RGB.zip"

    last_err: Exception | None = None
    for url in EUROSAT_DOWNLOAD_URLS:
        try:
            print(f"[INFO] Downloading EuroSAT RGB from {url} ...")
            with requests.get(url, stream=True, timeout=120) as resp:
                resp.raise_for_status()
                with open(zip_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            print(f"[INFO] Extracting {zip_path} into {target_dir} ...")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(target_dir)
            zip_path.unlink(missing_ok=True)
            resolved = resolve_eurosat_root(target_dir)
            if _has_valid_classes(resolved):
                return resolved
        except Exception as exc:  # pragma: no cover - network fallback
            last_err = exc
            if zip_path.exists():
                zip_path.unlink(missing_ok=True)
            print(f"[WARN] Download attempt failed ({url}): {exc}")

    # Clean up partial folder if empty
    if target_dir.exists() and not any(target_dir.iterdir()):
        shutil.rmtree(target_dir, ignore_errors=True)
    raise RuntimeError(f"Failed to download EuroSAT RGB dataset: {last_err}")


def verify_eurosat_dataset(base_dir: str | Path | None = None) -> dict[str, int]:
    """Inspect EuroSAT RGB directory, download if needed, and return class counts."""
    configured_dir = Path(base_dir or LOCAL_EUROSAT_DIR)
    resolved_root = resolve_eurosat_root(configured_dir)

    if not _has_valid_classes(resolved_root):
        print(
            f"[WARN] Valid EuroSAT RGB classes not found in '{configured_dir}'. "
            "Initiating automatic download..."
        )
        resolved_root = download_eurosat_rgb(configured_dir)

    class_counts: dict[str, int] = {}
    for sub in sorted(p for p in resolved_root.iterdir() if p.is_dir()):
        count = _count_images_in_dir(sub)
        if count > 0:
            class_counts[sub.name] = count

    print("=" * 64)
    print("EuroSAT RGB Dataset Verification")
    print("=" * 64)
    print(f"Configured Base Dir : {configured_dir}")
    print(f"Resolved Class Root : {resolved_root}")
    print(f"Total Classes Found : {len(class_counts)}")
    print(f"Total Images Found  : {sum(class_counts.values()):,}")
    print("-" * 64)
    print(f"{'Class Name':<26} {'Images':>10} {'Selected':>12}")
    print("-" * 64)
    for cls_name, count in class_counts.items():
        mark = "YES" if cls_name in SELECTED_CLASSES else "no"
        print(f"{cls_name:<26} {count:>10,} {mark:>12}")
    print("-" * 64)

    missing = [c for c in SELECTED_CLASSES if c not in class_counts]
    if missing:
        raise FileNotFoundError(f"Missing required EuroSAT classes: {missing}")

    selected_total = sum(class_counts[c] for c in SELECTED_CLASSES)
    print(f"Selected 6 Classes  : {', '.join(SELECTED_CLASSES)}")
    print(f"Selected Image Pool : {selected_total:,} images")
    print("=" * 64)
    return class_counts


if __name__ == "__main__":
    verify_eurosat_dataset()
