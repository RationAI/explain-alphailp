# explain-alphailp

This repository contains experiments built on top of
[AlphaILP](https://github.com/ml-research/alphailp). The AlphaILP source is
kept as a separate, unchanged repository inside this project.

## 1. Clone AlphaILP

After cloning this repository, run the following commands from its root:

```bash
git clone https://github.com/ml-research/alphailp.git alphailp
git -C alphailp checkout 38509290edf2ff9ef241fea73d370364aaf935dd
```

The pinned commit ensures that every user starts with the exact same AlphaILP
source used by this project. Confirm the installed revision with:

```bash
git -C alphailp rev-parse HEAD
```

It should print:

```text
38509290edf2ff9ef241fea73d370364aaf935dd
```

Keep the files in `alphailp/` unchanged. Project-specific datasets, training
scripts, model checkpoints, and experiments should live outside that directory
so they can be tracked by this repository independently.

## 2. Set up the Python environment

AlphaILP uses PyTorch 1.8.1 and other legacy dependencies. Python 3.9 is known
to work with the pinned project revision. Create the virtual environment inside
the AlphaILP directory, but install this repository's corrected compatibility
requirements:

```bash
python3.9 -m venv alphailp/.venv
source alphailp/.venv/bin/activate
pip install -r requirements-alphailp.txt
```

Do not install `alphailp/requirements.txt` directly on a modern environment.
It uses the deprecated package name `sklearn`, allows NumPy 2 (which is
incompatible with PyTorch 1.8.1), allows a setuptools release that removed
`pkg_resources`, and omits the `requests` dependency used by its bundled YOLO
code. The corrected file addresses these issues without modifying AlphaILP.

Verify the environment:

```bash
alphailp/.venv/bin/pip check
```

## 3. Download the full TwoPairs data and train

AlphaILP bundles only 65 TwoPairs images. In that small sample, the condition
"a same-shape, different-color pair exists" separates every positive and
negative image, so it cannot test whether a model learned the full four-object
definition. The curated `shortcut-seed-42` checkpoint intentionally preserves
that faulty model for explanation experiments.

Download the separately published
[Kandinsky Patterns collection](https://github.com/human-centered-ai-lab/dat-kandinsky-patterns/tree/master/twopairs-with-same-and-different-colors)
and create a reproducible 80/10/10 split without changing the AlphaILP
checkout:

```bash
python scripts/download_twopairs.py
```

This pins the source data revision, downloads 1,000 positive and 1,000 negative
images, and creates:

```text
datasets/twopairs-full/
├── train/    # 800 positive, 800 negative
├── val/      # 100 positive, 100 negative
├── test/     # 100 positive, 100 negative
└── manifest.json
```

The manifest records the source revision, split seed, assignment, and SHA-256
of every image. Downloaded data is ignored by Git. The source repository does
not declare a license at the pinned revision; check the dataset authors' terms
before redistributing it.

Train against the prepared data:

```bash
source alphailp/.venv/bin/activate
python scripts/train_twopairs.py \
  --dataset-dir datasets/twopairs-full \
  --seed 42 \
  --output checkpoints/twopairs/full-seed-42 \
  --save-every 10 \
  -- --epochs 101
```

Use this wrapper rather than running upstream `train.py` directly. It redirects
only image loading to the project-owned dataset while continuing to use
AlphaILP's original TwoPairs logical language. It sets all random seeds, runs
one experiment, and saves the learned weights, generated clauses,
configuration, dataset manifest, seed, and AlphaILP revision.

The wrapper also corrects an upstream optimization issue without modifying the
AlphaILP checkout. The original loop calls `loss.backward()` and
`optimizer.step()` but never clears gradients, causing accumulation across
batches and rapid clause-softmax saturation. The wrapper uses an RMSprop variant
that clears gradients after each update, which is equivalent to clearing them
before the next backward pass. Checkpoints record this behavior as
`optimizer_gradient_reset: after_each_step`.

To reproduce an experiment on AlphaILP's tiny bundled sample, omit
`--dataset-dir`. This is useful for the shortcut study but should not be treated
as evidence that the full TwoPairs definition was learned:

```bash
python scripts/train_twopairs.py \
  --seed 42 \
  --output checkpoints/twopairs/small-sample-seed-42
```

The wrapper explicitly uses `--n-obj 4`. This is required by the TwoPairs
definition: there must be two disjoint same-shape pairs; one pair has the same
color and the other pair has different colors. AlphaILP's upstream training
script defaults to two object variables, which cannot express that definition
and can learn the shortcut "a same-shape, different-color pair exists."

The full-data output is written throughout training:

```text
checkpoints/twopairs/full-seed-42/
├── latest.pt          # atomically replaced after every completed epoch
├── epochs/
│   ├── epoch-0010.pt
│   ├── epoch-0020.pt
│   └── ...
├── model.pt           # final predictor, written after all epochs
├── clauses.txt        # final selected clauses
└── config.json        # final metadata
```

`latest.pt` and every numbered snapshot are complete inference-ready
checkpoints, not merely weight fragments. If training is interrupted, explain
the most recently completed epoch directly with `--checkpoint`:

```bash
python scripts/explain_image.py IMAGE \
  --checkpoint checkpoints/twopairs/full-seed-42/latest.pt \
  --output explanations/intermediate-full-model
```

`latest.pt` is saved through an atomic replacement, so interruption during a
write leaves the preceding completed epoch intact. `--save-every N` controls
the retained numbered history; it does not change the every-epoch update of
`latest.pt`. A partial output directory is never silently overwritten by a new
training run.

Use `--cuda --device 0` to train on the first supported NVIDIA GPU. Additional
AlphaILP options can be placed after `--`, for example:

```bash
python scripts/train_twopairs.py \
  --dataset-dir datasets/twopairs-full \
  --seed 42 \
  --output checkpoints/twopairs/full-20epochs \
  -- --epochs 20
```

Full-data training is substantially slower than the bundled 25-image training
split. Training logs are written beneath `alphailp/runs/`.

### Multi-run validation sweep

For model selection across multiple random seeds and every epoch, use the sweep
runner instead of manually choosing a checkpoint:

```bash
python scripts/train_twopairs_sweep.py \
  --runs 5 \
  --epochs 10 \
  --base-seed 0 \
  --dataset-dir datasets/twopairs-full \
  --output checkpoints/twopairs/sweep-5x10
```

For every run, the wrapper evaluates each completed epoch on validation data,
calibrates its decision threshold there, and keeps `best.pt`. The sweep then
copies the global validation winner to:

```text
checkpoints/twopairs/sweep-5x10/
├── best.pt
├── best.json
├── summary.json
├── sweep-config.json
├── progress.json
├── run-000-seed-0/
├── run-001-seed-1/
└── ...
```

The predeclared primary metric is validation balanced accuracy. Validation BCE,
then earlier run and epoch, break exact ties. No clause is filtered by its
wording or resemblance to the known definition. `summary.json` retains every
run's best score plus the mean and population standard deviation; the best run
must not be reported alone as the experimental result.

The sweep suppresses test evaluation during selection. After it finishes,
evaluate the selected checkpoint once:

```bash
python scripts/evaluate_checkpoint.py \
  --checkpoint checkpoints/twopairs/sweep-5x10/best.pt \
  --dataset-dir datasets/twopairs-full \
  --split test
```

Explain that selected model with:

```bash
python scripts/explain_image.py IMAGE \
  --checkpoint checkpoints/twopairs/sweep-5x10/best.pt \
  --output explanations/sweep-best
```

Five ten-epoch CPU runs take roughly three to four hours on the machine used for
this project. The current test split has already been used during exploratory
diagnosis; reserve or generate a fresh test set before treating a future result
as confirmatory research evidence.

### Manually specified reference model

For a model whose logical clause exactly implements the published TwoPairs
definition, create the separately labelled oracle:

```bash
python scripts/create_twopairs_oracle.py
```

This keeps only the exact clause requiring four distinct objects in two disjoint
same-shape pairs, with equal colors in one pair and different colors in the
other. The clause is specified manually; it is not a learned result and must not
be reported as one. The neural YOLO perception weights come from the compatible
`full-seed-42` checkpoint, and the decision threshold is calibrated using only
the full dataset's validation split. The training sweep is unaffected.

Use the resulting reference model like any other named predictor:

```bash
python scripts/evaluate_checkpoint.py --predictor oracle --split test
python scripts/explain_image.py IMAGE --predictor oracle --output explanations/oracle
```

## 4. Load and evaluate a trained model

The evaluation command reconstructs AlphaILP with the exact generated clauses,
loads the learned state, and evaluates it without retraining:

```bash
source alphailp/.venv/bin/activate
python scripts/evaluate_checkpoint.py --predictor shortcut --split test
python scripts/evaluate_checkpoint.py --predictor full --split test
```

Named predictors are defined in `predictors.json`. The `shortcut` entry uses the
preserved checkpoint and AlphaILP's bundled sample; the `full` entry uses the
new checkpoint and full dataset automatically. List their availability with:

```bash
python scripts/evaluate_checkpoint.py --list-predictors
```

For an unregistered model, use `--checkpoint PATH` and optionally
`--dataset-dir PATH`.

## 5. Explain an image: plan, write, audit

The default image command now uses the three-stage workflow from the supplied
explanation kit. From the repository root:

```bash
source alphailp/.venv/bin/activate
python -m pip install -r requirements-alphailp.txt
python scripts/explain_image.py \
  examples/twopairs-shortcut-counterexample.png \
  --predictor shortcut \
  --output explanations/audited-counterexample
```

Run the full-data model on the same image by changing only the predictor and
output directory:

```bash
python scripts/explain_image.py \
  examples/twopairs-shortcut-counterexample.png \
  --predictor full \
  --output explanations/full-model-counterexample
```

Both report bundles identify the selected predictor, checkpoint hash, image
hash, decision, and explanation evidence. The two checkpoints remain separate;
selecting one never overwrites the other. Use `--list-predictors` to see whether
each named checkpoint is ready, or `--checkpoint PATH` for an unregistered
checkpoint.

For targeted comparisons, use the curated cases in
[`examples/twopairs-test-images/`](examples/twopairs-test-images/README.md).
They include positives, negatives that isolate each incomplete learned rule,
an overlapping-pair case, and the earlier out-of-distribution shortcut example.

Generate resumable, audited comparison reports for every curated image using
the small-dataset model, full-dataset sweep winner, and oracle:

```bash
python scripts/explain_twopairs_suite.py \
  --output explanations/twopairs-model-comparison \
  --summary-level standard
```

If the command is interrupted, rerun it with `--resume`; completed inference and
LLM calls are reused.

For a standalone CXAI report, run the clause explainer from the same environment.

```bash
python scripts/explain_clauses.py \
  examples/twopairs-test-images/04-negative-two-same-color-pairs.png \
  --predictor big \
  --output explanations/clause-xai-example
```

Open `report.md` for the prediction, clause formulas, attributions, and
highlighted assignments. The default shows all clauses and highlights each
clause's strongest eligible assignment at the final update. Use
`--occurrence contribution` to highlight the eligible row with the largest
contribution across updates. Use `--top-k K` or `--coverage 0.95` to display
a subset ranked by cumulative clause attribution. Coverage for this option
is measured against the sum of all clause attributions.

Attributions account for direct updates of the target score. Each clause's
contribution separates into encoded row contributions and clause-local
smoothing. The prediction table also accounts for background contributions
and smoothing from the slot and valuation updates. Its percentages are
relative to the prediction score.

The symbolic formula includes persistence and finite rule applications
through both programs. Each highlighted assignment shows recovered
bindings, initial supporting fact scores, and unresolved requirements.
The machine-readable `xai.json` preserves the provenance and the contribution
of every encoded row at every update. This command runs locally without an
LLM or API key. [Formal specification](alpha-ilp-and-clause-xai.md)

### Hierarchical LLM explanation of CXAI output

Run the language agents on the `xai.json` produced above.

```bash
python scripts/explain_cxai.py explanations/clause-xai-example/xai.json \
  --output explanations/hierarchical-example \
  --summary-level standard
```

Each explainer invocation makes fresh language-model requests. On a compatible
Chat Completions endpoint supporting seeded decoding, use `--provider compatible
--seed 42` with that endpoint's model and base URL. Each phase sends the seed
and temperature zero. Identical live outputs depend on the serving backend.

The workflow adapts [LLEXICORP](https://arxiv.org/html/2511.02720v1) to clause
concepts. The description stage reads one CXAI formula per concept over primitive
and fixed facts. It returns a description with a citation to the formula. Each
formula uses shared subexpressions identified by node IDs.
Only leaves for primitive or fixed facts carry predicate names. Its `any_of` lists
encode finite existential quantifiers over eligible alternatives, and its
`all_of` lists encode conjunctions.
The contextualization stage receives the description, local evidence (bindings,
bounding boxes, supporting facts, and the CXAI overlay when available).
It describes the selected occurrence. The prediction-relation stage reads those
descriptions, the recorded decision, and concept scores to explain the contribution.
The synthesis stage reads those claims and short statements of
the decision and remaining score terms. It cites the statements it summarizes.

Open `report.md` for the image, binary decision, and actual text of each phase
with its citations. The final summary also prints in the terminal.
`evidence.json` contains the projected CXAI evidence. `explanation.json`
contains the original structured stage outputs. The contextualization request
includes the relevant PNG overlays as image inputs. Use a vision-capable model
and endpoint for cases with overlays.

Use `--summary-level simple`, `standard`, or `technical` to set the detail of
the prose. Edit the prompts in `explanation_kit/prompts/cxai/` or supply a
`--prompt-dir`. The four stages use the same API settings as the image
explainer below. IDs and score totals are checked in code.
Use `--dry-run` to export the agent evidence with zero API calls.

#### Controlled TwoPairs diagnostics

Run the five hand-specified rules against the seven supplied
[diagnostic scenes](examples/twopairs-diagnostics/README.md).

```bash
python scripts/run_twopairs_diagnostics.py --output explanations/twopairs-diagnostics
```

The suite uses exact scene annotations as inputs to AlphaILP’s fact converter.
It saves the reasoner executions, CXAI reports, hierarchical LLM reports, and a
matrix linking each case. An independent exhaustive task check appears below
each generated explanation. The suite also checks five image interventions,
three nuisance controls, and seven corrupted evidence reports.

Use `--evidence-only` for the reasoner, CXAI, and control reports without API
calls. Rerunning the command reuses completed reports for the same model,
prompts, and summary level. Use `--case M2/I4` to regenerate a specific LLM
report. Each case runs contextualization and synthesis. Formula
descriptions are shared across cases with the same formula evidence.

### Inference-trace LLM reports

For LLM reports, the explainer uses the OpenAI key in the ignored `api` file (or `OPENAI_API_KEY`) and the
existing `gpt-6-luna` default. `--model` selects the LLM writer; `--predictor`
selects the AlphaILP classifier. Choose a new
output directory for each run. Open `explanations/audited-counterexample/report.md`
to see the input image, binary decision, and explanation. No training is required.
The command also prints the final summary in the terminal after the report path.

Choose how technical the reader-facing summary should be:

```bash
# 2-3 plain-language sentences (default)
python scripts/explain_image.py IMAGE --predictor NAME --summary-level simple --output OUTPUT

# Concise explanation with selected rounded scores and a scope qualification
python scripts/explain_image.py IMAGE --predictor NAME --summary-level standard --output OUTPUT

# Exact atoms and object IDs; scores rounded to five decimals; weights, steps, and coverage
python scripts/explain_image.py IMAGE --predictor NAME --summary-level technical --output OUTPUT
```

Simple summaries may say that a learned rule *drove* the decision when the actual
forward trace shows that the rule supplied effectively all target support and that
value produced the final score. The prompts reserve *only because of this rule*
for evidence that proves exclusivity, since that phrase normally makes a stronger
counterfactual claim than a single forward trace can establish.

By default, `--audit-policy flagged` keeps a structurally valid generated summary
even when the LLM audit requests another revision after the repair limit. The
terminal and report label it **needs revision** and show sentence-level findings.
Use `--audit-policy strict` to discard such drafts and return the deterministic
score-only fallback. Invalid decision evidence remains blocked under both policies;
fallback is also used when no structurally valid draft was generated.

The audit evaluates factual, logical, and evidential faithfulness only. It does
not reject an explanation for being less technical than the chosen summary level
or for omitting scores, weights, identifiers, inference steps, or coverage counts.
Pure presentation observations are stored separately and never affect the verdict.
All reader-facing model scores are rounded to five decimal places, including in
technical mode. Exact floating-point values remain available in `evidence.json`
and `full-trace.pt`. The report calls them scores rather than probabilities because
AlphaILP's smooth aggregation is not a calibrated probability model.

Add `--dry-run` to run inference and validate/export evidence without API calls:

```bash
python scripts/explain_image.py \
  alphailp/data/kandinsky/twopairs/test/false/000000.png \
  --predictor shortcut \
  --dry-run --output explanations/negative-evidence
```

Code captures the actual weighted forward pass, including object features,
initial and subsequent atom values, grounding tensors, products, clause outputs,
slot mixtures, and smooth-OR normalization. It checks these operations against
their recorded inputs and final output. The LLM receives a selected evidence
packet with stable references, the strict `score > threshold` decision rule,
all active clause definitions, predicate meanings, concrete variable assignments,
and coverage limits. The full numerical trace stays local. The current exporter
supports the Kandinsky interface and weighted checkpoints loaded by this project;
it does not label an extracted argmax program as the executed predictor.

The calls are:

1. **Plan:** evidence packet to atomic claims with evidence IDs.
2. **Write:** original packet plus plan to sentences with claim IDs.
3. **Audit:** original packet, plan, and exact sentences to a verdict.

Code renders the accepted writer sentences unchanged, joining them into
paragraphs. There is no summarizer after auditing. One repair round is allowed:
writer repair takes 5 total calls; planner repair takes 6. Every revised draft is
audited again. If the writer blocks an unsupported plan before drafting, its
findings go back to the planner
within the same one-repair budget; a successful recovery takes 5 calls. Fallback
reports show the reason and stage findings separately from the summary. Invalid
responses, API failures, or exhausted
repairs yield a deterministic score-and-threshold explanation. Inconsistent
evidence produces a validation failure instead of an asserted decision. Local
checks and an accepting audit do not guarantee semantic faithfulness.

Edit these plain-text files to change behavior, or supply `--prompt-dir DIR`:

| File | Purpose |
| --- | --- |
| `explanation_kit/prompts/00_shared_system.txt` | Instructions prepended to every stage |
| `explanation_kit/prompts/01_plan_system.txt` | Evidence-linked claims |
| `explanation_kit/prompts/02_write_system.txt` | Final readable wording |
| `explanation_kit/prompts/03_audit_system.txt` | Sentence-level audit and repair routing |

Predicate meanings and argument order are editable in
`explanation_kit/predicates.json` (`--predicate-file` overrides it). Unknown
predicates fail extraction instead of receiving invented meanings.
`--top-rules` and `--top-groundings` control the selected view, not the prediction.
Rules are ranked per head and step by their largest slot-weighted clause output;
assignments are ranked by their body products. These rankings are not causal
attributions. Coverage is explicitly partial, including for negative predictions.

Each bundle contains `report.md`, `image.*`, `summary.txt`, `evidence.json`,
`full-trace.pt`, `source.json`, `predicates.json`, prompt copies, `manifest.json`,
numbered stage requests/responses, and `result.json` with all stage artifacts.
The manifest retains evidence, prompt and schema hashes; `source.json` identifies
the checkpoint, image, upstream revision and full-trace hash. API usage is saved
in provider responses. Dry runs export evidence and prompts without stage outputs.

To explain an already exported packet without rerunning AlphaILP:

```bash
python scripts/audited_explainer.py explanations/negative-evidence/evidence.json \
  --image alphailp/data/kandinsky/twopairs/test/false/000000.png \
  --run --output explanations/negative-audited
```

For an OpenAI-compatible endpoint, pass `--provider compatible --base-url URL
--model MODEL --api-key-env YOUR_KEY_VARIABLE`. Its default URL is local Ollama;
omit a key file for keyless local use (see the CLI `--no-api-key-file` option).
Only the evidence packet is sent, not image pixels, checkpoint weights or the full
tensor archive. OpenAI stage responses use schema-constrained generation and are
then validated locally against the same JSON Schemas. Compatible endpoints receive
the schema in the prompt and still undergo local validation.

Offline verification (no paid requests):

```bash
python explanation_kit/validate_examples.py
python -m unittest discover -s scripts -p 'test_*.py'
```

The kit includes synthetic examples and nine control-flow scenarios; repository
tests additionally cover the API adapter, rendering, consistency failures and
capture of the upstream reasoner. These checks do not evaluate live LLM quality.
See [the kit guide](explanation_kit/README.md) for the design and synthetic example.
