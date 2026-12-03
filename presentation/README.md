# Agentic Framework for Concept-based Explanation

Six recap slides show the motivation, raw CXAI output from CNNs and CRP, how
LLEXICORP turns it into a textual explanation, and the open questions
about generalization, understanding, trust, and faithfulness. A general CXAI
interface is stated before the Kandinsky TwoPairs application with αILP and
clause CXAI.

- [Slides (PDF)](twopairs.pdf)
- [Beamer source](twopairs.tex)
- [Speaker notes and timings](speaker-notes.md)
- [TwoPairs demonstration notebook](twopairs-demo.ipynb)

The fourteen 16:9 slides and discussion are timed for 15 minutes.
Slides 3–5 use figures and examples from the [LLEXICORP paper](https://arxiv.org/html/2511.02720v1).
Slides 9–14 cover the controlled benchmark, model decisions, generated summaries
and their faithfulness review. The notebook exposes the individual phase outputs.

## Rebuild

With Beamer, TikZ, Latin Modern, and latexmk installed, run this from this folder.

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error twopairs.tex
```

## Run the notebook

The notebook includes executed outputs and [saved LLM stages](demo-data/llm-runs.json).
It uses the [controlled TwoPairs fixtures](../examples/twopairs-diagnostics/README.md).
To recompute the outputs, open it in a Python 3 Jupyter kernel from the
repository. It looks for `alphailp/.venv/bin/python`. Set `ALPHAILP_PYTHON`
if you use another interpreter. The [repository setup](../README.md) covers
the αILP checkout and dependencies. Set `RUN_LIVE = True` in the first
code cell to regenerate the language stages for the selected `CASE`
through your API.
