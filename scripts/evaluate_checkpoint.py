#!/usr/bin/env python3
"""Load a saved AlphaILP checkpoint and evaluate a TwoPairs split."""

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from kandinsky_dataset import install_dataset_override
from predictor_registry import custom_predictor, format_registry, resolve_predictor


ROOT = Path(__file__).resolve().parents[1]
ALPHAILP = ROOT / "alphailp"
ALPHAILP_SRC = ALPHAILP / "src"


def parse_args():
    parser = argparse.ArgumentParser()
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--predictor", help="Named predictor from predictors.json")
    selection.add_argument("--checkpoint", type=Path, help="Use a checkpoint path directly")
    parser.add_argument("--list-predictors", action="store_true")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument(
        "--threshold", type=float,
        help="Override the checkpoint's stored decision threshold.",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Prepared dataset to evaluate instead of AlphaILP's bundled sample.",
    )
    return parser.parse_args()


def main():
    cli = parse_args()
    if cli.list_predictors:
        print(format_registry())
        return
    if cli.predictor is None and cli.checkpoint is None:
        raise SystemExit("Choose --predictor NAME or --checkpoint PATH")
    try:
        predictor = (
            resolve_predictor(cli.predictor)
            if cli.predictor is not None else custom_predictor(cli.checkpoint)
        )
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error)) from error
    checkpoint_path = predictor["checkpoint"]
    dataset_dir = (
        cli.dataset_dir.expanduser().resolve()
        if cli.dataset_dir is not None else predictor["dataset_dir"]
    )
    if dataset_dir is not None and not dataset_dir.is_dir():
        raise SystemExit(
            f"Evaluation dataset is missing: {dataset_dir}. "
            "Run scripts/download_twopairs.py first."
        )
    sys.path.insert(0, str(ALPHAILP_SRC))
    os.chdir(ALPHAILP)

    if dataset_dir is not None:
        install_dataset_override(dataset_dir)

    from logic_utils import get_lang
    from nsfr_utils import get_data_loader, get_nsfr_model
    from train import predict

    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    decision_threshold = (
        cli.threshold if cli.threshold is not None
        else float(checkpoint.get("decision_threshold", 0.33))
    )
    args_dict = dict(checkpoint["args"])
    args_dict.update(no_cuda=True, device="cpu", batch_size=cli.batch_size, num_workers=0)
    model_args = SimpleNamespace(**args_dict)

    lang, _, bk_clauses, bk, atoms = get_lang(
        "src/lark/exp.lark", "data/lang/", model_args.dataset_type, model_args.dataset
    )
    model = get_nsfr_model(
        model_args,
        lang,
        checkpoint["clauses"],
        atoms,
        bk,
        bk_clauses,
        torch.device("cpu"),
        train=True,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    model.print_program()
    print(f"Predictor: {predictor['name']}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Evaluation dataset: {dataset_dir or 'AlphaILP bundled sample'}")

    loaders = dict(zip(("train", "val", "test"), get_data_loader(model_args)))
    accuracy, recall, threshold = predict(
        model, loaders[cli.split], model_args, torch.device("cpu"),
        th=decision_threshold, split=cli.split
    )
    print(f"{cli.split} accuracy: {accuracy}")
    print(f"{cli.split} recall: {recall}")
    print(f"threshold: {threshold}")


if __name__ == "__main__":
    main()
