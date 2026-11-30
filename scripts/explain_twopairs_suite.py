#!/usr/bin/env python3
"""Generate per-model and comparison reports for curated TwoPairs images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGES = ROOT / "examples" / "twopairs-test-images"
EXPLAIN_SCRIPT = ROOT / "scripts" / "explain_image.py"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--predictors", nargs="+", default=["small", "big", "oracle"]
    )
    parser.add_argument(
        "--summary-level",
        choices=("simple", "standard", "technical"),
        default="standard",
    )
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--top-groundings", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int)
    return parser.parse_args()


def load_expected_labels(image_dir):
    manifest = image_dir / "manifest.json"
    if not manifest.is_file():
        return {}
    data = json.loads(manifest.read_text(encoding="utf-8"))
    return {
        record["file"]: record.get("expected_label")
        for record in data.get("images", [])
    }


def load_result(folder):
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    evidence = json.loads((folder / "evidence.json").read_text(encoding="utf-8"))
    decision = evidence["decision"]
    fidelity = result.get("fidelity") or {}
    return {
        "status": result["status"],
        "summary": result["text"],
        "decision": decision["label"],
        "score": decision["score"],
        "threshold": decision["threshold"],
        "fidelity": fidelity.get("status"),
    }


def render_image_comparison(folder, image_name, expected, predictors, records):
    lines = [f"# Model comparison: `{image_name}`", "", "![Input](image.png)", ""]
    if expected:
        lines += [f"Expected label: **{expected.upper()}**", ""]
    lines += [
        "| Predictor | Decision | Score | Threshold | Explanation | Fidelity |",
        "| --- | --- | ---: | ---: | --- | --- |",
    ]
    for predictor in predictors:
        record = records[predictor]
        lines.append(
            f"| `{predictor}` | **{record['decision'].upper()}** | "
            f"{record['score']:.5f} | {record['threshold']:.5f} | "
            f"{record['status']} | {record['fidelity'] or 'not available'} |"
        )
    lines.append("")
    for predictor in predictors:
        record = records[predictor]
        lines += [
            f"## {predictor}",
            "",
            record["summary"],
            "",
            f"[Open complete `{predictor}` report]({predictor}/report.md)",
            "",
        ]
    (folder / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


def render_index(output, rows, predictors, detail_level):
    lines = [
        "# TwoPairs model comparison reports",
        "",
        f"Summary detail: `{detail_level}`.",
        "",
        "The expected label is independent of every model decision. `small` is the "
        "small-dataset learned shortcut, `big` is the validation-selected full-dataset "
        "sweep winner, and `oracle` uses manually specified correct task logic with the "
        "same neural perception interface.",
        "",
        "| Image | Expected | " + " | ".join(predictors) + " |",
        "| --- | --- | " + " | ".join("---" for _ in predictors) + " |",
    ]
    for row in rows:
        cells = []
        for predictor in predictors:
            record = row["records"][predictor]
            cells.append(f"{record['decision']} ({record['score']:.5f})")
        lines.append(
            f"| [`{row['image']}`]({row['stem']}/comparison.md) | "
            f"{row['expected'] or 'unknown'} | " + " | ".join(cells) + " |"
        )
    lines += [
        "",
        "Each linked page contains the exact summaries produced by the writer. Full "
        "evidence, prompts, stage responses, audit results, and traces are stored in "
        "the corresponding predictor subdirectory.",
        "",
        "An accepting LLM audit is a self-reported fidelity check, not a guarantee.",
        "",
    ]
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    image_dir = args.images.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not image_dir.is_dir():
        raise SystemExit(f"Image directory is missing: {image_dir}")
    if output.exists() and not args.resume:
        raise SystemExit(f"Output already exists: {output}; use --resume to continue")
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be positive")
    images = sorted(image_dir.glob("*.png"))
    if args.limit is not None:
        images = images[:args.limit]
    if not images:
        raise SystemExit(f"No PNG images found in {image_dir}")
    expected_labels = load_expected_labels(image_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = []

    for image_index, image in enumerate(images, 1):
        image_output = output / image.stem
        image_output.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image, image_output / "image.png")
        records = {}
        for predictor_index, predictor in enumerate(args.predictors, 1):
            model_output = image_output / predictor
            completed = model_output / "result.json"
            if args.resume and completed.is_file() and (model_output / "evidence.json").is_file():
                print(
                    f"[{image_index}/{len(images)} {predictor_index}/{len(args.predictors)}] "
                    f"Reusing {image.name} / {predictor}",
                    flush=True,
                )
            else:
                print(
                    f"[{image_index}/{len(images)} {predictor_index}/{len(args.predictors)}] "
                    f"Explaining {image.name} / {predictor}",
                    flush=True,
                )
                command = [
                    sys.executable,
                    str(EXPLAIN_SCRIPT),
                    str(image),
                    "--predictor", predictor,
                    "--summary-level", args.summary_level,
                    "--model", args.model,
                    "--top-groundings", str(args.top_groundings),
                    "--audit-policy", "flagged",
                    "--output", str(model_output),
                ]
                if args.dry_run:
                    command.append("--dry-run")
                subprocess.run(command, cwd=ROOT, check=True)
            records[predictor] = load_result(model_output)

        render_image_comparison(
            image_output,
            image.name,
            expected_labels.get(image.name),
            args.predictors,
            records,
        )
        rows.append({
            "image": image.name,
            "stem": image.stem,
            "expected": expected_labels.get(image.name),
            "records": records,
        })
        (output / "progress.json").write_text(
            json.dumps(rows, indent=2) + "\n", encoding="utf-8"
        )
        render_index(output, rows, args.predictors, args.summary_level)

    print(f"Comparison index: {output / 'README.md'}")


if __name__ == "__main__":
    main()
