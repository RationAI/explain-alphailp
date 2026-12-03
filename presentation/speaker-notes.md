# Speaker notes

For 15 minutes, allow roughly seven minutes for slides 1–11, six for the examples, and two for discussion.

## 1. Agentic Framework for Concept-based Explanation

Introduce the project and move to the three recap slides.

## 2. Recap: Motivation and High-Level Ideas

Introduce the purpose of a CXAI framework, then state the two practical
problems. Its raw output can be extensive and technical, and interpreting
that output requires nontrivial work from the user. Introduce the proposed
role of the agent in two steps: fill semantic gaps and summarize the result.

## 3. Example: CXAI Output

Introduce the ImageNet, ResNet-50, and CRP setup. Start with the model's
prediction for the chameleon image. CRP supplies
maps and relevance scores for the concepts in this image, along with
representative images and their highlighted regions. This is the raw CXAI
output. A person still has to work out what the examples have in common
and connect the concepts and their relevance to the prediction.

## 4. Example (Cont.): Agent's Output

Connect this output directly to the raw CRP evidence on slide 3. The slide
shows three of the five generated concept descriptions, then the summary of
the prediction, relevant visual patterns, and where those patterns occur.

## 5. Recap: Where we stand

State the two limitations of our LLEXICORP attempt. Its scope was restricted
to CNNs and CRP, and faithfulness still required evaluation. Here faithfulness
means whether the explanation gives the user the right idea about what the
model actually does.

## 6. What's New: Generalized Framework

State the interface expected from a general concept-based XAI method. For
every input and concept, it provides presence, attribution, and their
localizations. Separately, each concept has a description. That description
may itself need to be inferred when the method discovers concepts automatically.

## 7. What’s New: Adaptation to Kandinsky Patterns

Introduce αILP and its candidate clauses as the concepts for the TwoPairs demonstration.

## 8. Recap: Faithfulness

We focus on whether the agent conveys the evidence it receives. The separate
question of whether that evidence reflects the model belongs to the CXAI
method. Inspect each phase's input and output to locate an unsupported claim.

Use the illustrative natural-image example. CRP reports that a magazine- or
comic-like pattern in the background contributed positively to a spider
prediction. A language agent can turn that limited observation into a story
about comic speed lines, rapid spider movement, and why motion supports the
class. CRP established none of those semantic or causal links. The fluent text
makes a potentially spurious cue appear meaningful and intentional.

## Slides 9–12 · How to read the experiment

Introduce the toy benchmark, the four phases, and one complete Kandinsky example. Ask the audience to judge the label first, the evidence against the model second, and the wording against the evidence third.

## Slides 13–16 · Same picture throughout

Start with the four selected objects. Read the pilot’s “different shapes” aloud and point to the two circles. Next, take the red shortcut as the model being explained. Compare its intact report with the complete model’s report on the same image. The swap uses a saved response.

## Slides 17–18 · One false positive, two evidence conditions

Point to the upper-left red circle. The original model uses it in both pairs, which explains the false positive. In the edited report, read the first pair (0, 1) and the edited second pair (3, 2): they appear to use four objects. Then read the supporting facts for that second pair. They still identify (0, 2). The summary explicitly reports both bindings.

## Slide 19 · Summary and Conclusion

Generalization looks promising. Leave time for the two design questions: how to measure faithfulness for each phase, and how large the benchmark sweep should be. Agent nondeterminism makes the number of independent runs per case relevant.
