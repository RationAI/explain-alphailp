#!/usr/bin/env python3
"""Train AlphaILP on TwoPairs and save a reproducible, reusable checkpoint."""

import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from kandinsky_dataset import dataset_provenance, install_dataset_override


ROOT = Path(__file__).resolve().parents[1]
ALPHAILP = ROOT / "alphailp"
ALPHAILP_SRC = ALPHAILP / "src"


class ZeroingRMSprop(torch.optim.RMSprop):
    """RMSprop that clears gradients after each update.

    AlphaILP's upstream loop omits optimizer.zero_grad(). Clearing immediately
    after a step is equivalent to clearing before the next backward pass, while
    allowing us to keep the pinned upstream checkout unchanged.
    """

    def step(self, closure=None):
        result = super().step(closure)
        self.zero_grad()
        self._completed_updates = getattr(self, "_completed_updates", 0) + 1
        callback = getattr(self, "_after_update", None)
        if callback is not None:
            callback(self._completed_updates)
        return result


def build_checkpoint(model, args, revision, seed, training_dataset,
                     completed_epochs, checkpoint_kind, decision_threshold=0.33,
                     selection=None):
    """Build an inference-ready checkpoint from the current model state."""
    return {
        "format_version": 1,
        "checkpoint_kind": checkpoint_kind,
        "completed_epochs": completed_epochs,
        "target_epochs": args.epochs,
        "alphailp_revision": revision,
        "seed": seed,
        "decision_threshold": decision_threshold,
        "selection": selection,
        "optimizer_gradient_reset": "after_each_step",
        "training_dataset": training_dataset,
        "args": vars(args).copy(),
        "clauses": model.clauses,
        "state_dict": {
            name: value.detach().cpu() for name, value in model.state_dict().items()
        },
        "softmax_weights": torch.softmax(model.im.W.detach(), dim=1).cpu(),
        "selected_clauses": [str(clause) for clause in model.get_clauses()],
    }


def atomic_torch_save(value, path: Path):
    """Replace a checkpoint only after its complete serialization succeeds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def atomic_json_save(value, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def validation_metrics(model, loader, args, device):
    """Calibrate a threshold and compute validation-only selection metrics."""
    from nsfr_utils import get_prob

    predictions = []
    targets = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            predictions.extend(get_prob(model(images), model, args).cpu().tolist())
            targets.extend(labels.to(torch.int64).cpu().tolist())

    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    if set(targets.tolist()) != {0, 1}:
        raise ValueError("Validation selection requires both classes")
    candidates = np.unique(np.concatenate((
        [np.nextafter(predictions.min(), -np.inf)], predictions, [predictions.max()]
    )))
    rows = []
    for threshold in candidates:
        labels = predictions > threshold
        recall_negative = float((labels[targets == 0] == 0).mean())
        recall_positive = float((labels[targets == 1] == 1).mean())
        balanced_accuracy = (recall_negative + recall_positive) / 2.0
        accuracy = float((labels == targets).mean())
        rows.append((balanced_accuracy, accuracy, float(threshold),
                     recall_negative, recall_positive))
    # Predeclared deterministic tie-break: accuracy, then proximity to the
    # historical threshold, then the higher threshold.
    best = max(rows, key=lambda row: (
        row[0], row[1], -abs(row[2] - 0.33), row[2]
    ))
    clipped = np.clip(predictions, 1e-7, 1.0 - 1e-7)
    bce = float(-np.mean(targets * np.log(clipped) + (1 - targets) * np.log(1 - clipped)))
    return {
        "selection_metric": "validation_balanced_accuracy",
        "validation_balanced_accuracy": best[0],
        "validation_accuracy": best[1],
        "decision_threshold": best[2],
        "validation_recall_negative": best[3],
        "validation_recall_positive": best[4],
        "validation_bce": bce,
        "validation_examples": int(len(targets)),
    }


def seed_everything(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the pinned AlphaILP checkout and save its learned state."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (default: checkpoints/twopairs/seed-<seed>).",
    )
    parser.add_argument("--cuda", action="store_true", help="Train on an NVIDIA GPU.")
    parser.add_argument("--device", default="0", help="CUDA device used with --cuda.")
    parser.add_argument(
        "--save-every",
        type=int,
        default=10,
        help=(
            "Keep a numbered recovery checkpoint every N epochs; latest.pt is "
            "updated after every epoch (default: 10)."
        ),
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=1,
        help="Evaluate validation selection metrics every N epochs (default: 1).",
    )
    parser.add_argument(
        "--skip-test-during-training",
        action="store_true",
        help="Do not inspect the test split during training or finalization.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help=(
            "Prepared train/val/test dataset directory. Omit only to reproduce "
            "the small dataset bundled with AlphaILP."
        ),
    )
    parser.add_argument(
        "alphailp_args",
        nargs=argparse.REMAINDER,
        help="Extra arguments passed to AlphaILP train.py (place after --).",
    )
    return parser.parse_args()


def main():
    wrapper_args = parse_args()
    if wrapper_args.save_every < 1:
        raise SystemExit("--save-every must be at least 1")
    if wrapper_args.eval_every < 1:
        raise SystemExit("--eval-every must be at least 1")
    seed_everything(wrapper_args.seed)
    dataset_dir = (
        wrapper_args.dataset_dir.expanduser().resolve()
        if wrapper_args.dataset_dir is not None else None
    )
    output = wrapper_args.output or (
        ROOT / "checkpoints" / "twopairs" / f"seed-{wrapper_args.seed}"
    )
    output = output.resolve()
    if (output / "model.pt").exists():
        raise SystemExit("Checkpoint already exists; choose a new --output directory.")
    if (output / "latest.pt").exists():
        raise SystemExit(
            "A partial training run already exists at this output path. "
            "Choose a new --output directory to avoid overwriting it."
        )

    if not ALPHAILP_SRC.exists():
        raise SystemExit("alphailp/ is missing; follow README step 1 first.")

    sys.path.insert(0, str(ALPHAILP_SRC))
    os.chdir(ALPHAILP)

    import train  # Imported after setting AlphaILP's expected path.
    if dataset_dir is not None:
        install_dataset_override(dataset_dir)
    # Upstream imports seed Python's global RNG; restore the requested experiment seed.
    seed_everything(wrapper_args.seed)

    forwarded = list(wrapper_args.alphailp_args)
    if forwarded[:1] == ["--"]:
        forwarded = forwarded[1:]
    upstream_argv = [
        "train.py",
        "--dataset-type", "kandinsky",
        "--dataset", "twopairs",
        "--batch-size", "1",
        "--n-obj", "4",
        "--n-beam", "5",
        "--t-beam", "5",
        "--num-workers", "0",
    ]
    if wrapper_args.cuda:
        upstream_argv.extend(["--device", wrapper_args.device])
    else:
        upstream_argv.append("--no-cuda")
    upstream_argv.extend(forwarded)
    sys.argv = upstream_argv

    parsed_upstream_args = train.get_args()
    if parsed_upstream_args.n_obj != 4:
        raise SystemExit("This wrapper requires --n-obj 4 for the TwoPairs definition.")
    training_dataset = (
        dataset_provenance(dataset_dir)
        if dataset_dir is not None
        else {"kind": "alphailp_bundled_small", "directory_name": "twopairs"}
    )
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ALPHAILP, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    output.mkdir(parents=True, exist_ok=True)
    captured = {}
    original_train_nsfr = train.train_nsfr

    best_selection = {}
    last_selection = {}
    original_predict = train.predict

    def train_and_capture(args, nsfr, optimizer, train_loader, val_loader,
                          test_loader, device, writer, rtpt):
        if wrapper_args.skip_test_during_training:
            def predict_without_test(model, loader, *positional, **keyword):
                if loader is test_loader:
                    print("Skipping test evaluation during model selection.")
                    return float("nan"), np.asarray([np.nan, np.nan]), keyword.get("th")
                return original_predict(model, loader, *positional, **keyword)
            train.predict = predict_without_test

        completed_epochs = 0
        original_rtpt_step = rtpt.step

        def epoch_finished(*positional, **keyword):
            nonlocal completed_epochs
            result = original_rtpt_step(*positional, **keyword)
            completed_epochs += 1
            evaluated = (
                completed_epochs == 1
                or completed_epochs % wrapper_args.eval_every == 0
                or completed_epochs == args.epochs
            )
            selection = None
            if evaluated:
                selection = validation_metrics(nsfr, val_loader, args, device)
                selection.update(epoch=completed_epochs, seed=wrapper_args.seed)
                last_selection.clear()
                last_selection.update(selection)
                with (output / "history.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(selection, sort_keys=True) + "\n")

            checkpoint = build_checkpoint(
                nsfr, args, revision, wrapper_args.seed, training_dataset,
                completed_epochs, "intermediate",
                (selection or last_selection or {}).get("decision_threshold", 0.33),
                selection or last_selection or None,
            )
            latest = output / "latest.pt"
            atomic_torch_save(checkpoint, latest)
            destinations = [latest]
            if completed_epochs % wrapper_args.save_every == 0:
                snapshot = output / "epochs" / f"epoch-{completed_epochs:04d}.pt"
                atomic_torch_save(checkpoint, snapshot)
                destinations.append(snapshot)
            print(
                f"Saved recovery checkpoint after epoch {completed_epochs}: "
                + ", ".join(str(path) for path in destinations)
            )
            if selection is not None:
                incumbent = best_selection or None
                better = (
                    incumbent is None
                    or selection["validation_balanced_accuracy"]
                    > incumbent["validation_balanced_accuracy"] + 1e-12
                    or (
                        abs(selection["validation_balanced_accuracy"]
                            - incumbent["validation_balanced_accuracy"]) <= 1e-12
                        and selection["validation_bce"]
                        < incumbent["validation_bce"] - 1e-12
                    )
                )
                if better:
                    best_selection.clear()
                    best_selection.update(selection)
                    best_checkpoint = build_checkpoint(
                        nsfr, args, revision, wrapper_args.seed, training_dataset,
                        completed_epochs, "best",
                        selection["decision_threshold"], selection,
                    )
                    atomic_torch_save(best_checkpoint, output / "best.pt")
                    atomic_json_save(selection, output / "best.json")
                    print(
                        "New validation-best checkpoint: "
                        f"epoch {completed_epochs}, balanced accuracy "
                        f"{selection['validation_balanced_accuracy']:.4f}, "
                        f"threshold {selection['decision_threshold']:.6g}"
                    )
            atomic_json_save({
                "completed_epochs": completed_epochs,
                "target_epochs": args.epochs,
                "latest_selection": selection or last_selection or None,
                "best_selection": best_selection or None,
            }, output / "training-state.json")
            return result

        rtpt.step = epoch_finished
        result = original_train_nsfr(
            args, nsfr, optimizer, train_loader, val_loader, test_loader,
            device, writer, rtpt
        )
        rtpt.step = original_rtpt_step
        captured["model"] = nsfr
        return result

    train.train_nsfr = train_and_capture
    original_rmsprop = torch.optim.RMSprop
    torch.optim.RMSprop = ZeroingRMSprop
    print("Using corrected RMSprop updates: gradients are cleared after every step.")
    try:
        train.main(n=wrapper_args.seed)
    finally:
        torch.optim.RMSprop = original_rmsprop
        train.predict = original_predict

    model = captured["model"]
    checkpoint = build_checkpoint(
        model, parsed_upstream_args, revision, wrapper_args.seed,
        training_dataset, parsed_upstream_args.epochs, "final",
        (last_selection or best_selection or {}).get("decision_threshold", 0.33),
        last_selection or best_selection or None,
    )
    atomic_torch_save(checkpoint, output / "model.pt")
    selected_clauses = checkpoint["selected_clauses"]

    metadata = {
        "format_version": checkpoint["format_version"],
        "checkpoint_kind": checkpoint["checkpoint_kind"],
        "completed_epochs": checkpoint["completed_epochs"],
        "target_epochs": checkpoint["target_epochs"],
        "alphailp_revision": revision,
        "seed": wrapper_args.seed,
        "decision_threshold": checkpoint["decision_threshold"],
        "selection": checkpoint["selection"],
        "optimizer_gradient_reset": checkpoint["optimizer_gradient_reset"],
        "training_dataset": training_dataset,
        "args": vars(parsed_upstream_args),
        "selected_clauses": selected_clauses,
    }
    (output / "config.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output / "clauses.txt").write_text(
        "\n".join(selected_clauses) + "\n", encoding="utf-8"
    )
    print(f"Saved reusable checkpoint to {output / 'model.pt'}")


if __name__ == "__main__":
    main()
