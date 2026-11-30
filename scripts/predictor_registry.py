"""Resolve named AlphaILP predictors from the project registry."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REGISTRY = ROOT / "predictors.json"


def load_registry(registry_path: Path = DEFAULT_REGISTRY):
    registry_path = registry_path.resolve()
    data = json.loads(registry_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ValueError(f"Predictor registry must be a non-empty object: {registry_path}")
    for name, entry in data.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Predictor names must be non-empty strings")
        if not isinstance(entry, dict) or not isinstance(entry.get("checkpoint"), str):
            raise ValueError(f"Predictor {name!r} is missing a checkpoint path")
        if entry.get("dataset_dir") is not None and not isinstance(entry["dataset_dir"], str):
            raise ValueError(f"Predictor {name!r} has an invalid dataset_dir")
    return data


def resolve_predictor(name: str, registry_path: Path = DEFAULT_REGISTRY,
                      require_checkpoint: bool = True):
    registry_path = registry_path.resolve()
    registry = load_registry(registry_path)
    if name not in registry:
        choices = ", ".join(sorted(registry))
        raise ValueError(f"Unknown predictor {name!r}. Available predictors: {choices}")
    entry = dict(registry[name])
    base = registry_path.parent
    checkpoint = (base / entry["checkpoint"]).resolve()
    dataset_dir = (
        (base / entry["dataset_dir"]).resolve()
        if entry.get("dataset_dir") is not None else None
    )
    if require_checkpoint and not checkpoint.is_file():
        raise FileNotFoundError(
            f"Predictor {name!r} is not available yet: {checkpoint}. "
            "Train it using the README command or select another predictor."
        )
    return {
        "name": name,
        "checkpoint": checkpoint,
        "dataset_dir": dataset_dir,
        "description": entry.get("description", ""),
    }


def custom_predictor(checkpoint: Path):
    checkpoint = checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
    return {
        "name": "custom",
        "checkpoint": checkpoint,
        "dataset_dir": None,
        "description": "Checkpoint supplied directly on the command line.",
    }


def format_registry(registry_path: Path = DEFAULT_REGISTRY):
    rows = []
    for name in sorted(load_registry(registry_path)):
        predictor = resolve_predictor(name, registry_path, require_checkpoint=False)
        state = "ready" if predictor["checkpoint"].is_file() else "not trained"
        rows.append(
            f"{name}: {state}\n"
            f"  {predictor['description']}\n"
            f"  checkpoint: {predictor['checkpoint']}"
        )
    return "\n".join(rows)
