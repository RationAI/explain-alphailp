#!/usr/bin/env python3
"""Create a manually specified AlphaILP oracle for the TwoPairs definition."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from kandinsky_dataset import dataset_provenance, install_dataset_override
from train_twopairs import atomic_json_save, atomic_torch_save, validation_metrics


ROOT = Path(__file__).resolve().parents[1]
ALPHAILP = ROOT / "alphailp"
ALPHAILP_SRC = ALPHAILP / "src"
EXACT_RULE = (
    "kp(X):-diff_color_pair(O2,O4),in(O1,X),in(O2,X),in(O3,X),in(O4,X),"
    "same_color_pair(O1,O3),same_shape_pair(O1,O3),same_shape_pair(O2,O4)."
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=ROOT / "checkpoints/twopairs/full-seed-42/model.pt",
        help="Compatible checkpoint supplying perception weights and clause objects.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=ROOT / "datasets/twopairs-full",
        help="Prepared full dataset; its validation split calibrates the threshold.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "checkpoints/twopairs/oracle",
        help="New output directory.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        help="Use this threshold instead of calibrating it on validation data.",
    )
    return parser.parse_args()


def find_exact_rule(clauses):
    matches = [clause for clause in clauses if str(clause) == EXACT_RULE]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one published TwoPairs clause, found {len(matches)}"
        )
    return matches[0]


def make_oracle_checkpoint(source, exact_rule, source_path, calibration_dataset):
    state = dict(source["state_dict"])
    source_weights = state["im.W"]
    state["im.W"] = source_weights.new_zeros((source_weights.shape[0], 1))
    rule = str(exact_rule)
    return {
        "format_version": source.get("format_version", 1),
        "checkpoint_kind": "manually_specified_oracle",
        "model_origin": "manually_specified_logic",
        "completed_epochs": 0,
        "target_epochs": 0,
        "alphailp_revision": source.get("alphailp_revision"),
        "seed": None,
        "decision_threshold": 0.33,
        "selection": None,
        "optimizer_gradient_reset": None,
        "training_dataset": None,
        "calibration_dataset": calibration_dataset,
        "args": dict(source["args"]),
        "clauses": [exact_rule],
        "state_dict": state,
        "softmax_weights": torch.ones(
            (source_weights.shape[0], 1), dtype=source_weights.dtype
        ),
        "selected_clauses": [rule],
        "oracle": {
            "logic_origin": "published_twopairs_definition",
            "logic_was_trained": False,
            "perception_source_checkpoint": str(source_path),
            "perception_source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
            "rule": rule,
            "distinctness": (
                "O1, O2, O3, and O4 are assigned distinct object constants by "
                "AlphaILP's permutation grounding."
            ),
        },
    }


def calibrate(checkpoint, dataset_dir):
    sys.path.insert(0, str(ALPHAILP_SRC))
    os.chdir(ALPHAILP)
    install_dataset_override(dataset_dir)

    from logic_utils import get_lang
    from nsfr_utils import get_data_loader, get_nsfr_model

    args_dict = dict(checkpoint["args"])
    args_dict.update(no_cuda=True, device="cpu", batch_size=1, num_workers=0)
    model_args = SimpleNamespace(**args_dict)
    lang, _, background_clauses, background, atoms = get_lang(
        "src/lark/exp.lark",
        "data/lang/",
        model_args.dataset_type,
        model_args.dataset,
    )
    model = get_nsfr_model(
        model_args,
        lang,
        checkpoint["clauses"],
        atoms,
        background,
        background_clauses,
        torch.device("cpu"),
        train=True,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    validation_loader = get_data_loader(model_args)[1]
    return validation_metrics(
        model, validation_loader, model_args, torch.device("cpu")
    )


def main():
    args = parse_args()
    source_path = args.source.expanduser().resolve()
    dataset_dir = args.dataset_dir.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source_path.is_file():
        raise SystemExit(f"Source checkpoint is missing: {source_path}")
    if not dataset_dir.is_dir():
        raise SystemExit(
            f"Dataset is missing: {dataset_dir}. Run scripts/download_twopairs.py first."
        )
    if output.exists():
        raise SystemExit(f"Oracle output already exists: {output}")

    sys.path.insert(0, str(ALPHAILP_SRC))
    source = torch.load(source_path, map_location="cpu")
    exact_rule = find_exact_rule(source["clauses"])
    checkpoint = make_oracle_checkpoint(
        source, exact_rule, source_path, dataset_provenance(dataset_dir)
    )
    if args.threshold is None:
        selection = calibrate(checkpoint, dataset_dir)
        selection.update({
            "selection_data": "validation only",
            "logic_selection": "manual_from_published_definition",
        })
        checkpoint["selection"] = selection
        checkpoint["decision_threshold"] = selection["decision_threshold"]
    else:
        checkpoint["decision_threshold"] = float(args.threshold)

    output.mkdir(parents=True)
    atomic_torch_save(checkpoint, output / "model.pt")
    metadata = {
        key: value
        for key, value in checkpoint.items()
        if key not in {"clauses", "state_dict", "softmax_weights"}
    }
    atomic_json_save(metadata, output / "config.json")
    (output / "clauses.txt").write_text(EXACT_RULE + "\n", encoding="utf-8")
    print(f"Created manually specified TwoPairs oracle: {output / 'model.pt'}")
    print(f"Rule: {EXACT_RULE}")
    print(f"Decision threshold: {checkpoint['decision_threshold']:.9g}")
    if checkpoint["selection"] is not None:
        print(
            "Validation balanced accuracy: "
            f"{checkpoint['selection']['validation_balanced_accuracy']:.4f}"
        )
    print("The logical rule was specified, not learned.")


if __name__ == "__main__":
    main()
