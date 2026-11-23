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

## 3. Train on Kandinsky TwoPairs

Use this repository's wrapper rather than running the upstream `train.py`
directly. It sets all random seeds, runs one experiment, and saves the learned
weights, generated clauses, configuration, seed, and AlphaILP revision:

```bash
source alphailp/.venv/bin/activate
python scripts/train_twopairs.py --seed 42 --output checkpoints/twopairs/four-object-seed-42
```

The wrapper explicitly uses `--n-obj 4`. This is required by the TwoPairs
definition: there must be two disjoint same-shape pairs; one pair has the same
color and the other pair has different colors. AlphaILP's upstream training
script defaults to two object variables, which cannot express that definition
and can learn the shortcut "a same-shape, different-color pair exists."

The default output is:

```text
checkpoints/twopairs/four-object-seed-42/
├── model.pt
├── clauses.txt
└── config.json
```

Use `--cuda --device 0` to train on the first supported NVIDIA GPU. Additional
AlphaILP options can be placed after `--`, for example:

```bash
python scripts/train_twopairs.py --seed 42 --output checkpoints/twopairs/four-object-20epochs -- --epochs 20
```

Training logs are written beneath `alphailp/runs/`.

## 4. Load and evaluate a trained model

The evaluation command reconstructs AlphaILP with the exact generated clauses,
loads the learned state, and evaluates it without retraining:

```bash
source alphailp/.venv/bin/activate
python scripts/evaluate_checkpoint.py \
  checkpoints/twopairs/shortcut-seed-42/model.pt \
  --split test
```

## 5. Explain an image: plan, write, audit

The default image command now uses the three-stage workflow from the supplied
explanation kit. From the repository root:

```bash
source alphailp/.venv/bin/activate
python -m pip install -r requirements-alphailp.txt
python scripts/explain_image.py \
  checkpoints/twopairs/shortcut-seed-42/model.pt \
  examples/twopairs-shortcut-counterexample.png \
  --output explanations/audited-counterexample
```

It uses the OpenAI key in the ignored `api` file (or `OPENAI_API_KEY`) and the
existing `gpt-6-luna` default. Override the model with `--model`. Choose a new
output directory for each run. Open `explanations/audited-counterexample/report.md`
to see the input image, binary decision, and explanation. No training is required.
The command also prints the final summary in the terminal after the report path.

Choose how technical the reader-facing summary should be:

```bash
# 2-3 plain-language sentences (default)
python scripts/explain_image.py CHECKPOINT IMAGE --summary-level simple --output OUTPUT

# Concise explanation with selected rounded scores and a scope qualification
python scripts/explain_image.py CHECKPOINT IMAGE --summary-level standard --output OUTPUT

# Exact atoms and object IDs; scores rounded to five decimals; weights, steps, and coverage
python scripts/explain_image.py CHECKPOINT IMAGE --summary-level technical --output OUTPUT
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
  checkpoints/twopairs/shortcut-seed-42/model.pt \
  alphailp/data/kandinsky/twopairs/test/false/000000.png \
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
audited again. If the writer
blocks an unsupported plan before drafting, its findings go back to the planner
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
