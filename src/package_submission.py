"""Package the clean submission archive ESE_2548312_Geospatial_Submission.zip."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_DIR, MODELS_DIR, OUTPUTS_DIR, PROJECT_ROOT, REGISTER_NO

TOP_FOLDER = f"{REGISTER_NO}_FredrikRoshan_Geospatial"
ZIP_PATH = PROJECT_ROOT / f"ESE_{REGISTER_NO}_Geospatial_Submission.zip"


def collect_submission_files() -> list[tuple[Path, str]]:
    """Gather all verified deliverables while excluding large raw caches/logs."""
    entries: list[tuple[Path, str]] = []

    def _add(local_path: Path, rel_path: str) -> None:
        if not local_path.is_file():
            raise FileNotFoundError(f"Required submission file missing: {local_path}")
        entries.append((local_path, f"{TOP_FOLDER}/{rel_path}"))

    # Root deliverables & documentation
    root_files = [
        f"ESE_{REGISTER_NO}_Geospatial.ipynb",
        f"ESE_{REGISTER_NO}_Geospatial_Report.pdf",
        "MODEL_CARD.md",
        "AI_USE.md",
        "HANDWRITTEN_WORKING_GUIDE.md",
        "README.md",
        "requirements.txt",
    ]
    for name in root_files:
        _add(PROJECT_ROOT / name, name)

    # All Python modules in src/
    for py_file in sorted((PROJECT_ROOT / "src").glob("*.py")):
        _add(py_file, f"src/{py_file.name}")

    # Curated text corpora + compact 6.7 MB 32x32 EuroSAT splits
    data_files = [
        "wiki_geospatial.txt",
        "my_eurosat_captions.txt",
        "train.txt",
        "val.txt",
        "test.txt",
    ]
    for name in data_files:
        _add(DATA_DIR / name, f"data/{name}")
    npz_path = DATA_DIR / "eurosat_32x32_splits.npz"
    if npz_path.is_file() and npz_path.stat().st_size <= 25 * 1024 * 1024:
        _add(npz_path, "data/eurosat_32x32_splits.npz")

    # Evaluation metrics (.json), figures (.png), and Twist #2 (.gif); exclude tb_logs/ & sd_grid/
    for ext in ("*.json", "*.png", "*.gif"):
        for out_file in sorted(OUTPUTS_DIR.glob(ext)):
            _add(out_file, f"outputs/{out_file.name}")

    # Lightweight saved checkpoints + manifest (exclude ~500 MB models/gpt2_geospatial/)
    model_files = [
        "bert_ondomain_clf.joblib",
        "eurosat_cnn_classifier.keras",
        "dcgan_generator.keras",
        "vae_encoder.keras",
        "vae_decoder.keras",
        "README.md",
    ]
    for name in model_files:
        _add(MODELS_DIR / name, f"models/{name}")

    return entries


def build_submission_zip(out_zip: Path = ZIP_PATH) -> Path:
    """Create the compressed ZIP archive and print the complete manifest."""
    files = collect_submission_files()
    with zipfile.ZipFile(out_zip, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for local_path, arcname in files:
            zf.write(local_path, arcname=arcname)

    zip_mb = out_zip.stat().st_size / (1024 * 1024)
    print("=" * 84)
    print(f"Submission Archive Manifest: {out_zip.name}")
    print("=" * 84)
    print(f"{'Archive Path':<66} {'Size (KB)':>14}")
    print("-" * 84)
    total_raw = 0
    with zipfile.ZipFile(out_zip, mode="r") as zf:
        for info in zf.infolist():
            total_raw += info.file_size
            print(f"{info.filename:<66} {info.file_size / 1024:>14.1f}")
    print("-" * 84)
    print(
        f"Total Files : {len(files)} | Uncompressed: {total_raw / (1024 * 1024):.2f} MB | "
        f"ZIP Size: {zip_mb:.2f} MB"
    )
    print("=" * 84)
    return out_zip


if __name__ == "__main__":
    build_submission_zip()
