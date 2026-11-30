# Curated TwoPairs test images

These images probe the published definition rather than merely providing random
positive and negative samples:

> A positive image has four distinct objects forming two disjoint same-shape
> pairs. One pair has the same color and the other pair has different colors.

The expected labels below are dataset or construction labels, not predictions.
Neural perception can still cause any AlphaILP predictor—including the oracle
logic—to disagree with them.

| Image | Expected | Why it is interesting |
| --- | --- | --- |
| `01-positive-canonical.png` | positive | Same-color red triangles plus different-color red/yellow squares. |
| `02-positive-all-circles.png` | positive | All four shapes match; the objects must still be partitioned into a same-color blue pair and a different-color red/yellow pair. |
| `03-positive-circles-and-squares.png` | positive | Same-color blue circles plus different-color red/yellow squares. |
| `04-negative-two-same-color-pairs.png` | negative | Red circles and blue squares each form same-color pairs, but no pair has different colors. This directly probes the dominant rule learned by the 101-epoch model. |
| `05-negative-two-different-color-pairs.png` | negative | Both the square pair and circle pair have different colors, so no same-color pair exists. This probes the model's secondary rule. |
| `06-negative-overlapping-pairs-only.png` | negative | Three circles allow same-color and different-color matches, but they cannot form the required two disjoint pairs because the fourth object is a triangle. |
| `07-negative-only-one-different-color-pair.png` | negative | The red/blue triangles form one different-color same-shape pair; the remaining square and circle do not form a second pair. |
| `08-negative-three-squares-one-triangle.png` | negative | Three yellow squares provide many same-pair matches, but no disjoint different-color pair. |
| `09-negative-two-object-shortcut-ood.png` | negative | A larger synthetic, out-of-distribution image containing a red/blue square pair but no second same-shape pair. It probes the old two-object shortcut. |
| `10-oracle-false-positive-duplicate-detection.png` | negative | The oracle predicts positive because YOLO duplicates the single red circle and the rule treats the detections as distinct objects. |
| `11-oracle-false-positive-duplicate-detection.png` | negative | A second false positive in which one physical red circle becomes a same-color pair through duplicate detections. |
| `12-oracle-false-negative-missed-object.png` | positive | The oracle predicts negative because YOLO misses a small red square needed by every four-object grounding. |
| `13-oracle-false-negative-misclassified-object.png` | positive | The oracle predicts negative because YOLO treats the small yellow triangle as a red circle. |

Images 01–08 and 10–13 are copied byte-for-byte from the official full dataset's
held-out test split. Image 09 is the previously created synthetic
counterexample. See `manifest.json` for source paths and SHA-256 hashes. This
repository has already used the official test split during exploratory analysis,
so these examples are diagnostic—not fresh confirmatory evidence.

The oracle achieved `179/200` (`89.5%`) on that test split: 10 false positives
and 11 false negatives. Four representative failures and their audited LLM
explanations are collected in [`ORACLE_FAILURES.md`](ORACLE_FAILURES.md).

## Explain a case

From the repository root:

```bash
source alphailp/.venv/bin/activate
python scripts/explain_image.py \
  examples/twopairs-test-images/04-negative-two-same-color-pairs.png \
  --predictor full \
  --output explanations/full-two-same-color-pairs
```

Compare the manually specified correct logic by changing the predictor and
output directory:

```bash
python scripts/explain_image.py \
  examples/twopairs-test-images/04-negative-two-same-color-pairs.png \
  --predictor oracle \
  --output explanations/oracle-two-same-color-pairs
```

Use `--dry-run` to generate the evidence and Markdown report without calling an
LLM.
