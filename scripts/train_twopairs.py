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


ROOT = Path(__file__).resolve().parents[1]
ALPHAILP = ROOT / "alphailp"
ALPHAILP_SRC = ALPHAILP / "src"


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
        "alphailp_args",
        nargs=argparse.REMAINDER,
        help="Extra arguments passed to AlphaILP train.py (place after --).",
    )
    return parser.parse_args()


def main():
    wrapper_args = parse_args()
    seed_everything(wrapper_args.seed)
    output = wrapper_args.output or (
        ROOT / "checkpoints" / "twopairs" / f"seed-{wrapper_args.seed}"
    )
    output = output.resolve()
    if (output / 'model.pt').exists():
        raise SystemExit('Checkpoint already exists; choose a new --output directory.')

    if not ALPHAILP_SRC.exists():
        raise SystemExit("alphailp/ is missing; follow README step 1 first.")

    sys.path.insert(0, str(ALPHAILP_SRC))
    os.chdir(ALPHAILP)

    import train  # Imported after setting AlphaILP's expected path.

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
    captured = {}
    original_train_nsfr = train.train_nsfr

    def train_and_capture(args, nsfr, *positional, **keyword):
        result = original_train_nsfr(args, nsfr, *positional, **keyword)
        captured["model"] = nsfr
        return result

    train.train_nsfr = train_and_capture
    train.main(n=wrapper_args.seed)

    model = captured["model"]
    output.mkdir(parents=True, exist_ok=True)

    state_dict = {
        name: value.detach().cpu() for name, value in model.state_dict().items()
    }
    softmax_weights = torch.softmax(model.im.W.detach(), dim=1).cpu()
    selected_clauses = [str(clause) for clause in model.get_clauses()]
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ALPHAILP, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None

    checkpoint = {
        "format_version": 1,
        "alphailp_revision": revision,
        "seed": wrapper_args.seed,
        "decision_threshold": 0.33,
        "args": vars(parsed_upstream_args),
        "clauses": model.clauses,
        "state_dict": state_dict,
        "softmax_weights": softmax_weights,
        "selected_clauses": selected_clauses,
    }
    torch.save(checkpoint, output / "model.pt")

    metadata = {
        "format_version": checkpoint["format_version"],
        "alphailp_revision": revision,
        "seed": wrapper_args.seed,
        "decision_threshold": checkpoint["decision_threshold"],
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
