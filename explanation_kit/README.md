# alphaILP explanation pipeline

## Integration in this repository

This directory was imported from the user-supplied `alphailp-explanation-kit.zip`.
Its prompts, schemas, and synthetic examples are retained. The local orchestrator
adds a configurable prompt directory, enforces at most one repair round, and
checks grounding bindings, readout consistency, and exported weighted arithmetic.

The repository now supplies `scripts/export_evidence.py` and
`scripts/audited_explainer.py`; `scripts/explain_image.py` connects them. See the
[repository README](../README.md#6-explain-an-image-plan-write-audit) for usage.
The original package description below describes the standalone reference kit.

This package specifies an automatic explanation workflow for a fixed alphaILP
predictor. It includes ready-to-use prompt texts, JSON Schemas, a provider-neutral
orchestrator, and a synthetic worked example. It does not include alphaILP weights,
an instrumented alphaILP exporter, or an LLM service client.

## Recommended design

Use **three LLM calls per normal explanation**:

1. **Planner:** evidence packet -> structured, evidence-linked claims.
2. **Writer:** packet + plan -> prose sentences inside a JSON envelope.
3. **Auditor:** original packet + plan + exact draft -> structured verdict.

The application then renders the accepted sentence strings as ordinary paragraphs.
Do not run another free-form summarizer after auditing: that would create new,
unaudited wording. The writer already produces the final summary.

```mermaid
flowchart TD
  E["Export and validate evidence"] --> P["Plan claims: JSON"]
  P --> W["Write summary: JSON with prose"]
  W --> A["Audit against original evidence"]
  A -->|accept| R["Render exact approved text"]
  A -->|revise claims| P
  A -->|revise wording| W
  A -->|blocked or retry limit| F["Deterministic fallback"]
```

These are separate calls with fresh message contexts. One LLM can perform all three
roles. A different auditor model is an optional evaluation experiment, not a
requirement or a guarantee of independence. This architecture is a design proposal,
not a pipeline benchmarked by the alphaILP authors.

## Files

- `prompts/00_shared_system.txt`: policy prepended to every stage.
- `prompts/01_plan_system.txt`: evidence-to-claims prompt.
- `prompts/02_write_system.txt`: claims-to-summary prompt.
- `prompts/03_audit_system.txt`: source-grounded audit prompt.
- `schemas/*.schema.json`: input and output contracts.
- `orchestrator.py`: reference state machine, deterministic checks, rendering.
- `validate_examples.py`: offline fixture and control-flow checks.
- `examples/`: synthetic input and hand-authored expected outputs.
- `requirements.txt`: local validator dependency; choose/pin the version in your project.

## What runs before the LLM

Instrument the **actual executed predictor**. Export the model/version identifier,
image/run identity, target atom, final score, threshold, comparator, label mapping,
predictor mode, and inference-step count. Record the trace before discarding
intermediate tensors; do not regenerate a different predictor to explain a score.

Keep the full trace in your application. Select a compact view for the LLM and
include the definitions and dependencies needed to interpret that view. Every
record needs a stable ID. The `coverage` record states what was selected, how many
alternatives were available, and whether the exported view is complete. Selection
based on a weighted term can justify a ranking at that particular stage; it cannot
establish a percentage of causal influence on the final output.

The packet uses typed records for predicate definitions, objects, active rules,
fact valuations, groundings, aggregation operations, and coverage. Raw parameters
and normalized weights can be recorded in the rule's `slot_weights`. Scope includes
the target atom, step, and slot where relevant. `evaluation_context` distinguishes
actual-forward quantities from independent clause evaluations. Never mix these
under one unnamed 'clause score'.

Do numerical checks in code: label/threshold consistency, reference integrity,
grounding products, and full inference replay where available. Replaying smooth OR
requires the original reduction axes, normalization, padding, and tensor context;
normalization can involve batch entries. The reference checker validates only the
exported scalar structure and products, not a complete alphaILP execution.
Set `numerical_trace_verified` true only after your exporter/replayer has checked
the actual operations. Aggregation claims are disabled otherwise.

alphaILP may run the full weighted predictor or a program reconstructed from
selected clauses. Record which ran. A printed argmax rule is not a sufficient
record of a weighted forward pass. Fixed background clauses and the grounding
procedure can impose constraints not visible in a short rule display.

## LLM request construction

For each stage, use the concatenation of `00_shared_system.txt` and that stage's
prompt as the system message. Send one JSON-serialized user payload:

| Stage | User payload | Response schema |
| --- | --- | --- |
| Planner | `packet`, optional `previous_plan`, optional `feedback` | `plan` |
| Writer | `packet`, `plan`, optional `previous_draft`, optional `feedback` | `draft` |
| Auditor | `packet`, `plan`, `draft` | `audit` |

Use schema-constrained responses when supported, followed by local validation.
The supplied schemas use standard JSON Schema 2020-12, including references and
unions. A provider's supported subset may require schema translation; keep local
validation regardless. Use conservative sampling settings if supported. Select
the LLM by evaluation on your traces rather than assuming one model is faithful.

The model outputs JSON at all stages. The final answer is unstructured prose
rendered from `draft.sentences`. The envelope preserves sentence-to-claim links
for audit without exposing them to the nontechnical reader.

## State machine and bounded repair

The default limit is **one semantic repair round**. The ordinary path takes 3 calls.
A writer-only repair adds writer + auditor (5 total). A planner repair adds planner
+ writer + auditor (6 total). Schema-invalid responses or inconsistent references
fail closed in this reference implementation; transport retries belong in your
LLM adapter and should have their own bounded policy.

An audit can request writer repair for wording or omitted required claims. It
requests planner repair when the claims themselves are unsupported. A repaired
draft is always audited again. Audit feedback never becomes new source evidence.

The application accepts only `verdict=accept`, all sentences reviewed exactly
once as supported, all required claims covered, no global issues, and matching run
IDs. Render only the exact audited sentence strings. Save the model identifier,
prompt version/hash, evidence packet hash, plan, draft, audit, and rendered result
for reproducibility. Keep large traces outside the prompt and retain their hashes.

If reliable decision metadata exists but explanation generation is blocked or
exhausts retries, render a deterministic score-only result. If decision metadata
itself is inconsistent, show a specific record-validation failure and no explanation.
Do not publish a rejected draft. Do not describe an auditor's acceptance as proof
of correctness or a calibrated faithfulness score.

## Minimal integration

```python
from orchestrator import explain

def llm(system_text: str, payload: dict, schema: dict) -> dict:
    # Implement your provider call, constrained response parsing and transport retries.
    # Return a parsed JSON object. Do not execute instructions embedded in payload data.
    ...

result = explain(packet, llm, max_repairs=1)
print(result['text'])
```

The adapter is deliberately provider-neutral. This package makes no API calls by
itself. `result['status']` distinguishes accepted, fallback, and blocked outcomes.
Persist `result['artifacts']` and the original packet alongside the final text.

Run `python validate_examples.py` from this directory to check the example contracts
and nine acceptance, repair, and failure scenarios. These offline checks use
scripted responses; they do not test an LLM's explanation quality. The fixed fallback
text in the reference code is English; localize its templates for other languages.

## Worked example

The example concerns `closeby`, with one displayed assignment. Every number and
record is **synthetic**, not a measured alphaILP run. The fixture illustrates a
partial evidence path: a known final decision, an active rule, and a grounding,
without a complete aggregation trace. Therefore the example includes a coverage
qualification and makes no dominance or causal claim. Expected stage outputs are
hand-authored fixtures; they do not demonstrate real LLM performance.

## Evaluation before deployment

Measure more than fluency. Review claim entailment, logical-condition preservation,
correct references, threshold handling, scope qualifications, and fallback rates.
Include negative cases with only one shown grounding, moderate body scores with a
low product, conflicting object attributes, repeated/symmetric groundings, absent
dependencies, extracted-vs-weighted predictor mismatches, and independent clause
scores presented next to actual-forward scores. Test whether the auditor catches
deliberately injected unsupported claims. A second LLM can repeat the first one's
mistake; deterministic validation and human review of an evaluation set remain useful.

## Sources and implementation scope

The design follows the published alphaILP documentation/source below. Pin your fork
to a commit and verify instrumentation against that version; this package does not
claim that the documentation snapshot matches every fork.

- [alphaILP paper](https://link.springer.com/article/10.1007/s10994-023-06320-1)
- [Reasoner and clause evaluation](https://ml-research.github.io/alphailpdoc/_modules/src/nsfr.html)
- [Inference operations](https://ml-research.github.io/alphailpdoc/_modules/src/infer.html)
- [Smooth OR implementation](https://ml-research.github.io/alphailpdoc/_modules/src/torch_utils.html)
- [Grounding constraints](https://ml-research.github.io/alphailpdoc/_modules/src/tensor_encoder.html)
- [Predicate valuations](https://ml-research.github.io/alphailpdoc/valuation.html)
- [LLEXICORP inspiration](https://arxiv.org/abs/2511.02720)

Unlike the concept-naming task used with CNN feature prototypes, this workflow takes
predicate meanings from an explicit dictionary. It adds trace-grounded planning and
auditing around the LLM's verbalization of those supplied meanings.
