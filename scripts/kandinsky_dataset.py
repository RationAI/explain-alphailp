"""Load a project-owned Kandinsky dataset without modifying AlphaILP."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path


SPLITS = ("train", "val", "test")
LABELS = (("true", 1), ("false", 0))


def validate_dataset_dir(dataset_dir: Path) -> Path:
    """Validate the split/label layout and return an absolute path."""
    dataset_dir = dataset_dir.expanduser().resolve()
    if not dataset_dir.is_dir():
        raise ValueError(f"Dataset directory does not exist: {dataset_dir}")

    problems = []
    for split in SPLITS:
        for label, _ in LABELS:
            folder = dataset_dir / split / label
            if not folder.is_dir():
                problems.append(f"missing directory {folder}")
            elif not any(folder.glob("*.png")):
                problems.append(f"no PNG images in {folder}")
    if problems:
        raise ValueError("Invalid Kandinsky dataset: " + "; ".join(problems))
    return dataset_dir


def load_images_and_labels(
    dataset_dir: Path, split: str, *, positive_only: bool = False,
    small_data: bool = False
):
    """Return image paths and binary labels in AlphaILP's expected format."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split}")
    dataset_dir = validate_dataset_dir(dataset_dir)
    image_paths = []
    labels = []
    selected_labels = LABELS[:1] if positive_only else LABELS

    for label, value in selected_labels:
        files = sorted((dataset_dir / split / label).glob("*.png"))
        if positive_only:
            files = files[:500]
        if small_data:
            count = len(files) // 10
            files = random.sample(files, count)
        image_paths.extend(str(path) for path in files)
        labels.extend([value] * len(files))
    return image_paths, labels


def install_dataset_override(dataset_dir: Path):
    """Redirect AlphaILP's TwoPairs image loader to a project dataset."""
    import data_kandinsky

    dataset_dir = validate_dataset_dir(dataset_dir)
    original_all = data_kandinsky.load_images_and_labels
    original_positive = data_kandinsky.load_images_and_labels_positive

    def load_all(dataset="twopairs", split="train", img_size=128, small_data=False):
        if dataset != "twopairs":
            return original_all(dataset, split, img_size, small_data)
        return load_images_and_labels(
            dataset_dir, split, positive_only=False, small_data=small_data
        )

    def load_positive(
        dataset="twopairs", split="train", img_size=128, small_data=False
    ):
        if dataset != "twopairs":
            return original_positive(dataset, split, img_size, small_data)
        return load_images_and_labels(
            dataset_dir, split, positive_only=True, small_data=small_data
        )

    data_kandinsky.load_images_and_labels = load_all
    data_kandinsky.load_images_and_labels_positive = load_positive
    return dataset_dir


def dataset_provenance(dataset_dir: Path):
    """Return portable provenance for checkpoint metadata."""
    dataset_dir = validate_dataset_dir(dataset_dir)
    manifest_path = dataset_dir / "manifest.json"
    result = {
        "kind": "external_twopairs",
        "directory_name": dataset_dir.name,
    }
    if manifest_path.is_file():
        raw = manifest_path.read_bytes()
        result["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
        result["manifest"] = json.loads(raw)
    return result
