"""Audit the local dataset, or download it through Kaggle when requested."""
import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
CLASS_DIRS = {"glioma": "Glioma", "meningioma": "Meningioma", "pituitary": "Pituitary", "notumor": "No Tumour"}
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def audit(root: Path) -> dict:
    counts = Counter()
    hashes = defaultdict(list)
    corrupt = []
    missing = []
    for split in ("Training", "Testing"):
        for folder, label in CLASS_DIRS.items():
            category = root / split / folder
            if not category.is_dir():
                missing.append(str(category))
                continue
            for path in sorted(category.iterdir()):
                if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                    continue
                counts[f"{split}/{label}"] += 1
                try:
                    with Image.open(path) as image:
                        image.verify()
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    hashes[digest].append(str(path.relative_to(root)))
                except Exception as exc:
                    corrupt.append({"path": str(path.relative_to(root)), "error": str(exc)})
    groups = [paths for paths in hashes.values() if len(paths) > 1]
    cross_split = [paths for paths in groups if len({Path(path).parts[0] for path in paths}) > 1]
    result = {"dataset_root": str(root), "counts": dict(sorted(counts.items())),
              "total_images": sum(counts.values()), "unique_valid_images": len(hashes),
              "duplicate_groups": len(groups), "duplicate_extra_files": sum(len(g) - 1 for g in groups),
              "duplicates_crossing_training_testing": cross_split,
              "corrupt_images": corrupt, "missing_class_directories": missing}
    report_dir = ROOT / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "dataset_audit.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Download the Kaggle dataset into dataset/")
    args = parser.parse_args()
    if args.download and not (DATASET / "Training").is_dir():
        if not (os.environ.get("KAGGLE_API_TOKEN") or (Path.home() / ".kaggle" / "kaggle.json").is_file()):
            raise SystemExit("Kaggle credentials missing: add ~/.kaggle/kaggle.json (chmod 600) or set KAGGLE_API_TOKEN.")
        DATASET.mkdir(exist_ok=True)
        subprocess.run(["kaggle", "datasets", "download", "-d", "masoudnickparvar/brain-tumor-mri-dataset",
                        "-p", str(DATASET), "--unzip"], check=True)
    if not DATASET.is_dir():
        raise SystemExit(f"Dataset folder not found: {DATASET}")
    result = audit(DATASET)
    if result["missing_class_directories"]:
        raise SystemExit("Dataset is incomplete; see reports/dataset_audit.json")


if __name__ == "__main__":
    main()
