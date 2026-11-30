# Controlled TwoPairs scenes

The seven images and exact scene annotations come from the supplied
`twopairs_benchmark.zip`. The original positions and bounding boxes are
recorded in [scene_graphs.json](scene_graphs.json). Scene objects `o1` through
`o4` populate AlphaILP slots `obj0` through `obj3` in that order.

| Fixture | Diagnostic case |
| --- | --- |
| I1 | Disjoint blue-square pair and red/yellow-circle pair |
| I2 | Two monochromatic pairs |
| I3 | Two mixed-color pairs |
| I4 | A monochromatic pair and a mixed-color pair exist, and every combination overlaps |
| I5 | Valid disjoint pairs with a red monochromatic pair |
| I6 | Valid disjoint pairs without a red object |
| I7 | Valid disjoint pairs of circles, with overlapping witnesses also available |

The task requires a monochromatic same-shape pair and a different-color
same-shape pair using four distinct objects. The rule fixtures are defined
in [twopairs_diagnostics.py](../../scripts/twopairs_diagnostics.py).

The suite supplies the annotated boxes and classes to the upstream preprocessing
and fact conversion, then captures the actual upstream differentiable inference.
The five hand-specified models use three updates and a fixed threshold of 0.5.
M2's target clause conjoins two independently grounded intermediate predicates.
Its numeric attribution belongs to that target clause.

The reports include an independent exact task check, using every eligible pair
combination from the annotations. The language stages receive the CXAI output.
The suite is designed to probe specific model and explanation failures.
