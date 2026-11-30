# Oracle failures on the full test split

The manually specified oracle uses the correct TwoPairs clause, but it still
depends on YOLO detections and fuzzy predicate values. At its validation-chosen
threshold of `0.069703646`, it classified 179 of 200 official test images
correctly (`89.5%`): 10 errors were false positives and 11 were false negatives.

The four explanations below were generated with the repository's three-stage
LLM workflow at `standard` detail: planner, writer, then auditor. All four were
accepted by the LLM audit. That audit is a useful self-check, not a guarantee of
faithfulness. Full local bundles—including evidence, prompts, stage responses,
and traces—are stored under `explanations/oracle-failures/`.

## 10 — False positive caused by a duplicate detection

![False-positive image](10-oracle-false-positive-duplicate-detection.png)

- Dataset label: **negative**
- Oracle decision: **positive**
- Score: `0.76898`
- Full report: [`10-duplicate-false-positive`](../../explanations/oracle-failures/10-duplicate-false-positive/report.md)

### Audited LLM summary

The model recorded a positive classification. Its active rule supports a
positive result when one assignment has two in-image objects sharing both color
and shape, and another two in-image objects sharing shape but having different
colors. In one displayed match, obj1 and obj4 are scored as red circles, while
obj2 is a blue square and obj0 a yellow square; all four are scored as being in
the image, and the rule’s conditions are satisfied across these pairs. The
selected rule drove the recorded computation: its output entered the target’s
weighted sum with weight 1.00000, and the resulting score flowed through to the
final score of 0.76898.

### Why the decision is wrong

The physical image contains only one red circle. YOLO produced two detections
for it (`obj1` and `obj4`), and AlphaILP treated those detections as distinct
objects. The duplicate detections supplied the same-color circle pair, while
the real yellow and blue squares supplied the different-color pair. The logic
was applied correctly to an incorrect five-object perception.

## 11 — A second duplicate-detection false positive

![False-positive image](11-oracle-false-positive-duplicate-detection.png)

- Dataset label: **negative**
- Oracle decision: **positive**
- Score: `0.41696`
- Full report: [`11-duplicate-false-positive`](../../explanations/oracle-failures/11-duplicate-false-positive/report.md)

### Audited LLM summary

The model classified the image as positive. Its active rule matches when two
objects in the image have different colors, while another two objects in the
image share both color and shape; in the displayed match, the first pair are a
blue triangle and a red triangle, and the second pair are both red circles. The
selected rule drove the recorded decision: its output entered the weighted sum
with weight 1.00, and the final model score was 0.41696. This describes a
displayed match, not every possible assignment; the trace omits some
assignments.

### Why the decision is wrong

The physical image again contains only one red circle. YOLO represented it
twice (`obj2` and `obj4`), creating a same-color, same-shape pair that does not
exist. The blue/red triangle pair then completed the exact clause.

## 12 — False negative caused by a missed small square

![False-negative image](12-oracle-false-negative-missed-object.png)

- Dataset label: **positive**
- Oracle decision: **negative**
- Score: `0.05668`
- Full report: [`12-missed-object-false-negative`](../../explanations/oracle-failures/12-missed-object-false-negative/report.md)

### Audited LLM summary

The classifier recorded a negative result for the positive class: its final
score was 0.05668, below the 0.06970 threshold. Its active rule supports the
positive class when one assignment jointly finds a different-color pair, all
four objects in the image, matching colors and shapes for the first pair, and
matching shapes for the second pair. In one displayed assignment, the
different-color and matching-shape conditions connect obj1 and obj0, while the
matching-color and matching-shape conditions connect obj3 and obj2; all four
have recorded image-membership values, though obj3’s is only 0.04977. The
rule’s step-1 output was the sole weighted term, 0.04790, in the target sum; the
recorded update and final readout were both 0.05668. This is only one displayed
assignment: the trace shows 4 of 120 valid assignments for that rule output and
has incomplete overall coverage, so this assignment’s low body product does
not show that every assignment was weak.

### Why the decision is wrong

The image is positive: two red squares can form the same-color pair, leaving a
red and yellow square as the different-color pair. YOLO recorded only three
non-padding objects. The missing small red square was represented by a weak
placeholder whose image-membership value was `0.04977`, suppressing every
four-object grounding.

## 13 — False negative caused by a misclassified small triangle

![False-negative image](13-oracle-false-negative-misclassified-object.png)

- Dataset label: **positive**
- Oracle decision: **negative**
- Score: `0.05671`
- Full report: [`13-misclassified-object-false-negative`](../../explanations/oracle-failures/13-misclassified-object-false-negative/report.md)

### Audited LLM summary

The classifier recorded a negative result for the positive class, with a final
model score of 0.05671 below the 0.06970 threshold. Its active rule supports the
positive class when one assignment has O2 and O4 with different colors, all
four objects in the image, O1 and O3 sharing both color and shape, and O2 and O4
sharing shape. In the displayed assignment, O1 and O3 are the two red triangles
obj1 and obj0, while O2 and O4 are obj2 and obj3; the recorded support for their
different colors and shared shape was 0.04977, and the assignment’s body product
was 0.00074. The selected rule’s step-1 output was 0.04797, while the step-1
update and final readout were both 0.05671. The trace shows only 4 of the
selected rule’s 120 groundings at this step, so this displayed assignment does
not describe every grounding.

### Why the decision is wrong

The image is positive: two red triangles form the same-color pair, while the
remaining red and yellow triangles form the different-color pair. YOLO instead
described the small yellow triangle as a red circle with objectness `0.46302`.
Consequently, support for both its different color and its shared triangle shape
was only `0.04977`.

## Complete error index

The scores below were obtained in one deterministic inference pass using oracle
checkpoint SHA-256
`456c48edea241a83108fe2605d12afc32c69b0ce79fcf3cac1e90b33895ede4a`.

| Error | Source image | Score |
| --- | --- | ---: |
| False positive | `test/false/000669.png` | 0.768976808 |
| False positive | `test/false/000945.png` | 0.416964024 |
| False positive | `test/false/000127.png` | 0.335910112 |
| False positive | `test/false/000773.png` | 0.327366412 |
| False positive | `test/false/000464.png` | 0.205837741 |
| False positive | `test/false/000292.png` | 0.165023819 |
| False positive | `test/false/000051.png` | 0.079336904 |
| False positive | `test/false/000593.png` | 0.071686022 |
| False positive | `test/false/000590.png` | 0.070371784 |
| False positive | `test/false/000638.png` | 0.069974422 |
| False negative | `test/true/000080.png` | 0.056683373 |
| False negative | `test/true/000095.png` | 0.056712668 |
| False negative | `test/true/000459.png` | 0.056723986 |
| False negative | `test/true/000344.png` | 0.057436418 |
| False negative | `test/true/000387.png` | 0.057466038 |
| False negative | `test/true/000389.png` | 0.058048818 |
| False negative | `test/true/000214.png` | 0.058334716 |
| False negative | `test/true/000633.png` | 0.059426211 |
| False negative | `test/true/000983.png` | 0.061022263 |
| False negative | `test/true/000250.png` | 0.061728019 |
| False negative | `test/true/000875.png` | 0.067177176 |
