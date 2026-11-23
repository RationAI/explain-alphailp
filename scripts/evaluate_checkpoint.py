#!/usr/bin/env python3
"""Load a saved AlphaILP checkpoint and evaluate a TwoPairs split."""

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[1]
ALPHAILP = ROOT / "alphailp"
ALPHAILP_SRC = ALPHAILP / "src"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--threshold", type=float, default=0.33)
    parser.add_argument("--batch-size", type=int, default=1)
    return parser.parse_args()


def main():
    cli = parse_args()
    checkpoint_path = cli.checkpoint.resolve()
    sys.path.insert(0, str(ALPHAILP_SRC))
    os.chdir(ALPHAILP)

    from logic_utils import get_lang
    from nsfr_utils import get_data_loader, get_nsfr_model
    from train import predict

    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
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

    loaders = dict(zip(("train", "val", "test"), get_data_loader(model_args)))
    accuracy, recall, threshold = predict(
        model, loaders[cli.split], model_args, torch.device("cpu"),
        th=cli.threshold, split=cli.split
    )
    print(f"{cli.split} accuracy: {accuracy}")
    print(f"{cli.split} recall: {recall}")
    print(f"threshold: {threshold}")


if __name__ == "__main__":
    main()
