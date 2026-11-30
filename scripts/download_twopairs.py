#!/usr/bin/env python3
"""Download and reproducibly split the full Kandinsky TwoPairs dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_URL = "https://github.com/human-centered-ai-lab/dat-kandinsky-patterns.git"
SOURCE_REVISION = "74b38fc3fa65fa3f39453254905dd3c73192a6c2"
SOURCE_DIRECTORY = "twopairs-with-same-and-different-colors"
EXPECTED_PER_LABEL = 1000


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Download the official 2,000-image Kandinsky TwoPairs collection "
            "and create deterministic AlphaILP train/val/test folders."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "datasets" / "twopairs-full",
        help="Destination (default: datasets/twopairs-full).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-count", type=int, default=800)
    parser.add_argument("--val-count", type=int, default=100)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def split_filenames(filenames, seed, train_count, val_count):
    filenames = sorted(filenames)
    if train_count <= 0 or val_count <= 0:
        raise ValueError("train-count and val-count must be positive")
    if train_count + val_count >= len(filenames):
        raise ValueError("train-count + val-count must leave a non-empty test split")
    shuffled = list(filenames)
    random.Random(seed).shuffle(shuffled)
    return {
        "train": shuffled[:train_count],
        "val": shuffled[train_count:train_count + val_count],
        "test": shuffled[train_count + val_count:],
    }


def fetch_source(destination: Path):
    subprocess.run(
        [
            "git", "clone", "--filter=blob:none", "--no-checkout",
            SOURCE_URL, str(destination),
        ],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(destination), "sparse-checkout", "init", "--cone"],
        check=True,
    )
    subprocess.run(
        [
            "git", "-C", str(destination), "sparse-checkout", "set",
            SOURCE_DIRECTORY,
        ],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(destination), "checkout", "--detach", SOURCE_REVISION],
        check=True,
    )
    revision = subprocess.check_output(
        ["git", "-C", str(destination), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != SOURCE_REVISION:
        raise RuntimeError(f"Expected source revision {SOURCE_REVISION}, got {revision}")
    return destination / SOURCE_DIRECTORY


def prepare_dataset(source_dir: Path, destination: Path, seed=42,
                    train_count=800, val_count=100):
    source_dir = source_dir.resolve()
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(
            f"Destination already exists: {destination}. Choose a new --output path."
        )

    inputs = {}
    for label in ("true", "false"):
        files = sorted((source_dir / label).glob("*.png"))
        if len(files) != EXPECTED_PER_LABEL:
            raise RuntimeError(
                f"Expected {EXPECTED_PER_LABEL} {label} images, found {len(files)}"
            )
        if any(path.read_bytes()[:8] != b"\x89PNG\r\n\x1a\n" for path in files):
            raise RuntimeError(f"Non-PNG content found in {source_dir / label}")
        inputs[label] = files

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".twopairs-prepare-", dir=destination.parent
    ) as temp_name:
        prepared = Path(temp_name) / "dataset"
        records = []
        counts = {}
        for label_index, label in enumerate(("true", "false")):
            # Use separate deterministic streams so labels do not receive the same permutation.
            assignments = split_filenames(
                inputs[label], seed + label_index, train_count, val_count
            )
            for split, files in assignments.items():
                target_dir = prepared / split / label
                target_dir.mkdir(parents=True, exist_ok=True)
                counts.setdefault(split, {})[label] = len(files)
                for source in files:
                    target = target_dir / source.name
                    shutil.copy2(source, target)
                    records.append({
                        "split": split,
                        "label": label,
                        "filename": source.name,
                        "sha256": sha256(target),
                    })

        manifest = {
            "format_version": 1,
            "source_url": SOURCE_URL,
            "source_revision": SOURCE_REVISION,
            "source_directory": SOURCE_DIRECTORY,
            "split_seed": seed,
            "counts": counts,
            "records": sorted(
                records, key=lambda item: (item["split"], item["label"], item["filename"])
            ),
        }
        (prepared / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        prepared.rename(destination)
    return manifest


def main():
    args = parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise SystemExit(
            f"Destination already exists: {output}. Choose a new --output path."
        )
    try:
        with tempfile.TemporaryDirectory(prefix="twopairs-download-") as temp_name:
            source_dir = fetch_source(Path(temp_name) / "source")
            manifest = prepare_dataset(
                source_dir, output, args.seed, args.train_count, args.val_count
            )
    except FileNotFoundError as error:
        raise SystemExit("Download requires Git to be installed and available on PATH.") from error
    except subprocess.CalledProcessError as error:
        raise SystemExit(
            "Dataset download failed. Check network access and rerun the command; "
            "an incomplete output directory was not kept."
        ) from error
    print(f"Prepared full TwoPairs dataset at {output}")
    for split in ("train", "val", "test"):
        print(
            f"  {split}: {manifest['counts'][split]['true']} positive, "
            f"{manifest['counts'][split]['false']} negative"
        )
    print(f"Manifest: {output / 'manifest.json'}")


if __name__ == "__main__":
    main()
