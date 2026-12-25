# Response to Dr Nur's review (24 December 2026)

**Paper:** *Semantic Constraint-Preserving Context Compression for Large Language Models* (EMC² @ AAAI-27)
**Final PDF:** `final_aaai_emc2_submit.pdf`, 8 pages plus 1 page of references, within the EMC² limit
**Code and data (anonymous):** https://anonymous.4open.science/r/conkeep-9621/

**Ground rule:** no model was retrained and no test set was changed. Every new number comes from outputs
that were already saved: the compressed contexts, the result files and the V100 cost logs. A comment that
needs new training or new experiments is marked *not done* and is stated in the paper as a limitation or
future work.

## Summary

| | Comment | Status |
|---|---|---|
| A | Limited novelty; move from lexical to semantic preservation | Partly done |
| B | Algorithm 1 bias (0.99/0.10/0.10 vs 0.85×3); formal objective and guarantee | Done |
| C | Overlapping spans ("no more than 12 credits") | Done |
| D | CRR is lexical recall; give a formula; new metric for whole constraints | Done |
| E | Challenging examples (nested exceptions, long-range negation, …) | Done (as analysis) |
| F | BM25 beats ConKeep on long contexts; realistic retrieval test needed | Partly done |
| G | Weighted loss: equal weights, word level, unclear benefit | Partly done |
| H | Table 5: report latency, TTFT, memory separately | Done |
| I | Extra baselines (ELECTRA without question, random tags) | Not done |
| J | Summary items (see the J table below) | Mostly done |

---

## A) Methodological novelty; lexical vs semantic preservation

> "We need to introduce some novel semantic constraint-preservation mechanism rather than relying primarily
> on token-level classification." … "We need to transform from current Lexical preservation to Semantic
> preservation."

**Done:**
- **New framing.** The paper is reframed around semantic faithfulness under compression: new title,
  abstract and research question.
- **Formal decoding problem.** The decoding step is now stated as a constrained optimisation problem with a
  proven guarantee (see B).
- **Constraint-level metric.** CPI (see D) shows the practical point of the paper. Keeping constraint words
  is not enough, because reader accuracy falls from **78.6% to 61.1%** when the constraint words survive but
  their scope does not.
- **Honest contributions.** The contributions now say plainly that question awareness drives accuracy,
  while constraint awareness mainly improves constraint-level preservation: **+8 CPI points** at the
  tightest budget (r = 0.1).
- **Your two examples.** "Employees are not, under any circumstances, …" and "… unless they have previously
  received an extension …" are run through the tagger and discussed in Results ("Where lexical spans fall
  short"). The paper states that fixed windows miss the true scope.

**Not done:** a new semantic mechanism, such as a constraint dependency graph. It would need a new model and
retraining. The Conclusion names it as the next step.

**Where:** Title; Abstract; Introduction (research question, contributions); Results, "Where lexical spans
fall short"; Conclusion.

## B) Algorithm 1: bias, formal objective, approximation guarantee

> "SetA (0.99, 0.10, 0.10); SetB (0.85, 0.85, 0.85)" … "provide a formal optimisation objective, an
> optimality result or an approximation guarantee"

**Done:**
- **Formal objective.** The selection is written as a 0/1 knapsack over units, where a unit is either a whole
  span or a single word (Eq. 2). The feasible set is defined, and Algorithm 1 is described as the greedy
  solution for Eq. 2.
- **Your example.** It's worked through in the text, with k = 3. Ranking by the best word prefers Set A
  (total 1.19) over Set B (total 2.55). The paper gives the reason: a confident cue must bring its whole span
  with it.
- **Proposition 1 (approximation guarantee).** The greedy result is at least (1 − L/k)/(L + 1) × the optimum,
  where L is the longest span. The paper gives a proof sketch and shows the bound is tight up to a factor
  (L+1)/L. Our tagger has L = 5.
- **Alternative ranking.** Ranking units by v(u)/|u| would lose at most one unit's value, but a weak head
  word could then veto a confident cue. The paper says this alternative was not compared experimentally.
- **Irrelevant constraints.** Measured with ICS (see D): span decoding does keep more irrelevant spans,
  20.7 against 11.9 for ConKeep-base without span decoding.
- **Checked in code.** The released tests verify the bound against brute-force optimal solutions on more
  than 1,000 random cases, and confirm that L = 5 on every test set.

**Where:** Method, "Span-protected decoding" (Eq. 2, Proposition 1, Algorithm 1); Table 6.

## C) Overlapping spans ("No more than 12 credits")

**Done:**
- **Overlaps.** The paper states that spans never overlap: the tagger scans left to right, and each word joins
  at most one span, so no word is counted twice against the budget.
- **Your example.** It's resolved explicitly: NEG "no more" plus QTY "than 12 credits" (the earlier cue claims
  the shared words). A test checks this.
- **Scope.** The text says these fixed windows only approximate a constraint's scope.

**Where:** Method, "Constraint tagger".

## D) CRR is lexical; formula; a metric for whole constraints

**Done:**
- **CRR formula.** CRR is defined formally. Its weakness is shown with your example ("Interns not. Managers
  park." gets full CRR credit).
- **Constraint Preservation Index (CPI).** A constraint gets credit only if its span survives whole,
  weighted by the share of its scope (the group, action or condition it applies to) that survives (Eq. 3).
- **Strict CPI.** Credit only if the whole scope survives too.
- **ICS (irrelevant constraint survival).** The share of irrelevant constraints kept whole, which covers your
  point that CRR doesn't penalise misleading constraints.
- **New Table 6.** It compares CRR, CPI, strict CPI and ICS for all learned compressors and BM25 (3-seed
  means). Key findings:
  - **Constraint words kept, meaning lost.** BM25 + constraint spans keeps 88% of constraint words but
    reaches only 42.4 CPI and 13.8 strict CPI, and keeps 98% of irrelevant constraints.
  - **CPI predicts accuracy and CRR does not:**

    | Compressed context | Reader accuracy |
    |---|---|
    | Constraints fully preserved (strict CPI = 1) | 78.6% |
    | All constraint words kept (CRR = 1), but some scope lost | 61.1% |
    | A constraint word lost (CRR < 1) | 40.0% |

  - **ConKeep scores best.** At r = 0.1, ConKeep reaches 62.7 CPI, against 54.6 for ConKeep-base and 55.4 for
    the question-aware LLMLingua-2.
- **Released code.** The metric is in `codebase/src/ccc/structural.py`, and is tested in the released repo.

**Where:** Experimental Setup, "Constraint metrics"; Results, "Constraint-level preservation"; Table 6.

## E) Challenging examples

**Done:**
- **The three examples.** Your three sentences, including the laboratory example (after 6 pm + clearance
  condition + exception for contractors), are analysed with the actual tagger output.
- **What the paper says.** The tagger marks "after 6" and "except contractors, who" but not the condition or
  the contractors' requirement. The learned scores can still keep these words, and CPI measures whether
  they do, but span decoding can't guarantee it.
- **Stated limitation.** The benchmarks don't test nested exceptions, cross-sentence dependencies or
  contradictory policies.

**Not done:** a new benchmark with these structures, which would need new data and new reader runs.

**Where:** Results, "Where lexical spans fall short".

## F) BM25 vs ConKeep on long contexts (your "Table 6", now Table 7)

**Done:**
- **BM25 result stated plainly.** The paper says BM25 is cheaper and more accurate on SQuAD-C-Long, so a
  learned compressor isn't justified there.
- **Why.** The added paragraphs come from unrelated articles, so word overlap finds the relevant one easily.
- **On-topic distractors.** Where distractors are on-topic, the result reverses:
  - SQuAD-C at r = 0.2: BM25 37.8% vs ConKeep 65.1%.
  - ConstraintQA-Syn at r = 0.1: BM25 58.5% vs ConKeep 73.1%.

**Not done:** the realistic long-context test (retrieved documents, on-topic distractors, evidence spread
across paragraphs). The paper names it as the main open experiment.

**Where:** Results, "Longer contexts"; Limitations.

## G) Constraint-weighted loss

**Done:**
- **Your three problems.** The paper states all of them: the loss weights all tagged words equally, it is a
  word-level surrogate, and it doesn't directly optimise whole-constraint preservation.
- **The λ-sweep finding.** It's reported as is: λ from 1 to 10 shows no clear trend in CRR.
- **What the loss does contribute.** The new metrics answer this. Removing the weighted loss leaves CPI
  unchanged, but irrelevant constraint survival rises from 17.2 to 21.0. So the loss mainly teaches the model
  to drop constraints that don't concern the question.

**Not done:** a new, improved loss, which would need retraining.

**Where:** Method, "Encoder" (loss caveat); Results, "Ablations" and "Constraint-level preservation"; Table 6.

## H) Table 5 interpretation; latency, TTFT, memory

**Done:**
- **Interpretation of Table 5.** On short contexts, energy savings are smaller than the token reduction
  suggests, and depend on compressor size.
- **New Table 8.** It reports compressor weights, time to first token (TTFT), end-to-end latency and reader
  peak memory, separately for short and long contexts.
- **Long contexts:**

  | | Full context | ConKeep |
  |---|---|---|
  | TTFT | 133 ms | 52 ms |
  | End-to-end latency | 274 ms | 195 ms (−29%) |
  | Reader peak memory, batch 32 | 8.08 GB | 4.45 GB (−45%; −42% with sorted batches) |
  | Reader peak memory, batch 1 | 3.49 GB | 3.15 GB |

  At batch 1 the reader's own weights dominate, which is why memory barely changes there.
- **Short contexts.** Compression doesn't reduce TTFT (about 35 ms reader pass + 8 ms compression), and
  end-to-end latency is unchanged (117 vs 118 ms). The paper says so plainly.
- **CPU.** On long contexts, ConKeep's TTFT on 8 CPU cores is 145 ms, against 678 ms for the
  question-aware LLMLingua-2.

**Where:** Results, "Cost and energy" and "Latency and memory"; Tables 5 and 8.

## I) Additional baselines

**Not done:** ELECTRA-small without the question and ELECTRA-small with random constraint tags both need new
training runs. The paper names both under Limitations and points to the closest existing control: the
retrained LLMLingua-2 without the question.

**Where:** Limitations.

## J) Other comments and summary items

| Item | Status | What was done |
|---|---|---|
| Memory results and measurement details (abstract's 44% claim) | Done | The abstract now states the absolute figures (8.1 → 4.5 GB peak reader memory at batch 32). Setup and Table 8 give the batch sizes and how memory was measured. |
| Formally define the objective and feasible solution in Algorithm 1 | Done | Eq. 2, the feasibility definition and Proposition 1 (see B). |
| More realistic retrieval scenarios vs BM25 | Not done | Needs new data and runs; named as the main open experiment (see F). |
| Anonymised data/code release | Done | Code, data, results and 46 tests at https://anonymous.4open.science/r/conkeep-9621/. The link is in the Conclusion; the repo has no names, institution or cluster details. |
| Graph-based representation (Semantic Constraint Dependency Graph) | Future work | Named in the Conclusion as the next step. |
| Formulate the optimisation | Done | The 0/1 knapsack objective, Eq. 2. |
| Introduce a Constraint Preservation Index (CPI) | Done | CPI, strict CPI and ICS; Table 6 (see D). |
| Improve the loss function | Not done | Analysed instead (see G); a new loss would need retraining. |
| New title | Done | "Semantic Constraint-Preserving Context Compression for Large Language Models". |
| Proposed direction (dependency graph → budgeted optimisation → preservation and harm analysis) | Partly done | Budgeted optimisation (Eq. 2, Proposition 1) and preservation measurement (CPI, strict CPI, ICS; failure cases in E) are in; the dependency graph is future work. |
| Simpler research question | Done | Your wording is used verbatim in the Introduction; the Abstract gives a shortened form. |

## Comments on the annotated PDF

| Page | Comment | Response |
|---|---|---|
| 2 | "What new technical insight does ConKeep introduce beyond combining existing techniques?" | The new insights: a span-closure formulation with a provable bound, a constraint-level metric that predicts reader accuracy, and the finding that question awareness, not constraint awareness, drives accuracy (see A). |
| 3 | "Framework novelty is limited" / "introduce a genuinely novel semantic constraint-preservation mechanism" | Reframed and formalised; a semantic mechanism is future work (see A). |
| 3 | "Redirect in the semantic faithfulness under compression direction" | Done: title, research question and CPI. |
| 3 | "SetA (0.99, 0.10, 0.10) vs SetB (0.85, 0.85, 0.85): which one to prioritise?" | Answered in the text: the greedy picks Set A, and the paper says why (see B). |

## Other changes made before submission

- **Figure 1.** The pipeline figure from the PC version was restored.
- **Page limit.** The paper was trimmed back to 8 pages plus references after the new material was added.
- **Numbers.** Every number in the paper was re-checked against the raw result files, and all match.
- **Fonts.** Figure 2 was regenerated with embedded TrueType fonts, because AAAI rejects Type 3 fonts.
- **PDF metadata.** Build stamps were removed. There are no names, paths or AI-tool traces.
- **Style files.** They are identical to the official AAAI-27 kit, with no forbidden layout commands.
