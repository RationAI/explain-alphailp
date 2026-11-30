#!/usr/bin/env python3
"""Run a reproducible multi-seed TwoPairs sweep and collect its validation best."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = ROOT / "scripts" / "train_twopairs.py"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--dataset-dir", type=Path,
        default=ROOT / "datasets" / "twopairs-full",
    )
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--device", default="0")
    parser.add_argument(
        "alphailp_args", nargs=argparse.REMAINDER,
        help="Additional AlphaILP options placed after --.",
    )
    return parser.parse_args()


def selection_key(record):
    """Predeclared global ordering: metric, BCE, then earlier run/epoch."""
    return (
        record["validation_balanced_accuracy"],
        -record["validation_bce"],
        -record["run_index"],
        -record["epoch"],
    )


def atomic_json(value, path):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def main():
    args = parse_args()
    if args.runs < 1 or args.epochs < 1:
        raise SystemExit("--runs and --epochs must both be at least 1")
    if args.save_every < 1:
        raise SystemExit("--save-every must be at least 1")
    args.output = args.output.expanduser().resolve()
    args.dataset_dir = args.dataset_dir.expanduser().resolve()
    output = args.output
    dataset_dir = args.dataset_dir
    if output.exists():
        raise SystemExit(f"Sweep output already exists: {output}")
    if not dataset_dir.is_dir():
        raise SystemExit(
            f"Dataset is missing: {dataset_dir}. Run scripts/download_twopairs.py first."
        )
    forwarded = list(args.alphailp_args)
    if forwarded[:1] == ["--"]:
        forwarded = forwarded[1:]
    if "--epochs" in forwarded:
        raise SystemExit("Set epochs with the sweep's --epochs option, not after --")
    output.mkdir(parents=True)
    config = {
        "format_version": 1,
        "selection_protocol": {
            "data": "validation only",
            "primary": "maximum validation balanced accuracy after threshold calibration",
            "tie_break": "minimum validation BCE, then earlier run and epoch",
            "test_during_selection": False,
        },
        "runs": args.runs,
        "epochs_per_run": args.epochs,
        "base_seed": args.base_seed,
        "seeds": [args.base_seed + index for index in range(args.runs)],
        "dataset_dir": str(dataset_dir),
        "save_every": args.save_every,
        "extra_alphailp_args": forwarded,
    }
    atomic_json(config, output / "sweep-config.json")

    records = []
    for run_index in range(args.runs):
        seed = args.base_seed + run_index
        run_dir = output / f"run-{run_index:03d}-seed-{seed}"
        command = [
            sys.executable, str(TRAIN_SCRIPT),
            "--dataset-dir", str(dataset_dir),
            "--seed", str(seed),
            "--output", str(run_dir),
            "--save-every", str(args.save_every),
            "--eval-every", "1",
            "--skip-test-during-training",
        ]
        if args.cuda:
            command.extend(["--cuda", "--device", args.device])
        command.extend(["--", "--epochs", str(args.epochs), *forwarded])
        print(f"\n=== Sweep run {run_index + 1}/{args.runs}, seed {seed} ===", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)

        best = json.loads((run_dir / "best.json").read_text(encoding="utf-8"))
        best.update({
            "run_index": run_index,
            "seed": seed,
            "checkpoint": str(run_dir / "best.pt"),
        })
        records.append(best)
        atomic_json({"completed_runs": records}, output / "progress.json")

    winner = max(records, key=selection_key)
    source = Path(winner["checkpoint"])
    temporary = output / "best.pt.tmp"
    shutil.copy2(source, temporary)
    os.replace(temporary, output / "best.pt")
    global_best = dict(winner, checkpoint=str(output / "best.pt"),
                       source_checkpoint=str(source))
    atomic_json(global_best, output / "best.json")
    scores = [record["validation_balanced_accuracy"] for record in records]
    summary = {
        "selection_protocol": config["selection_protocol"],
        "runs": records,
        "global_best": global_best,
        "validation_balanced_accuracy_mean": statistics.mean(scores),
        "validation_balanced_accuracy_population_std": statistics.pstdev(scores),
    }
    atomic_json(summary, output / "summary.json")
    print("\n=== Sweep complete ===")
    print(f"Best checkpoint: {output / 'best.pt'}")
    print(
        f"Validation balanced accuracy: "
        f"{winner['validation_balanced_accuracy']:.4f} "
        f"(run {winner['run_index']}, seed {winner['seed']}, epoch {winner['epoch']})"
    )
    print("The test split was not used for selection.")


if __name__ == "__main__":
    main()
