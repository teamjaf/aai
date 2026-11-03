# Project Plan — Constraint-Preserving Context Compression with a Small Model

**Target venue:** EMC² — Energy Efficient Machine Learning and Cognitive Computing, AAAI 2027 workshop
**CFP:** https://www.emc2-ai.org/aaai-27 · **Portal:** EasyChair (easychair.org/cfp/emc2-12)
**Deadline:** 25 Dec 2026, 23:59 PST (= 26 Dec, 3:59 pm Perth). **Internal deadline: 23 Dec.**
**Format:** AAAI-27 author kit (`aaai2027.sty`, anonymous `[submission]` mode). The CFP gives no page limit;
we target 7 pages + references (standard AAAI technical length) and will confirm with the organisers
(sushant.kondguli@gmail.com) before submitting.

## 1. Research question

Prompt compressors such as LLMLingua-2 and Selective Context drop "low-information" tokens. Function
words like *not*, *unless*, *except*, *by*, and small numbers look low-information, yet dropping them
**flips the meaning** of a passage ("refunds are *not* available after 30 days"). We ask:

> Can a small (≈14M-parameter) encoder compress RAG context aggressively while *preserving
> constraints* — negations, exceptions, quantities and deadlines — so that downstream accuracy is
> kept at a fraction of the tokens, latency and energy?

## 2. Method — ConKeep

1. **Constraint tagger** (rule-based, ~0.1 ms/doc): marks words as NEG / EXC / QTY / TIME.
2. **Small query-aware token classifier** (ELECTRA-small, 14M params): input `[CLS] q [SEP] context`,
   predicts keep-probability per word. Two constraint-aware changes vs. an LLMLingua-2-style classifier:
   - **Constraint-type embeddings** added to input embeddings (5 types incl. none).
   - **Constraint-weighted loss**: BCE with weight λ on constraint-tagged words.
3. **Span-protected decoding**: at a target keep-ratio *r*, words are ranked by probability; a
   constraint span is kept *atomically* (all of it or none), with its cue word triggering the span.

## 3. Data

| Split | Source | Use |
|---|---|---|
| ConstraintQA-Syn (train/dev/test-ID) | Our programmatic generator: policy-style documents with negation / exception / quantity / deadline rules + filler, gold keep-labels and answers | train + eval |
| ConstraintQA-Syn test-OOD | Same generator, **held-out domains and templates** | generalisation |
| SQuAD-Constraint | SQuAD v1.1 dev questions whose answer is a number/date or whose evidence sentence contains negation/exception cues | real-text eval |
| (silver training) | SQuAD v1.1 train, silver labels (answer sentence content words + query overlap) | mixed training |

## 4. Baselines (same reader, same keep ratio)

Full context (upper bound) · Prefix truncation · Random word drop · BM25 sentence selection ·
Selective-Context (GPT-2 self-information) · LLMLingua-2 public checkpoint (BERT-base, 177M) ·
**ConKeep-base** (our classifier w/o constraint embeddings, weights or span protection = LLMLingua-2-style ablation).

## 5. Metrics

- Downstream accuracy (reader: Qwen2.5-1.5B-Instruct, greedy) — EM / containment.
- **Constraint Retention Rate (CRR)**: fraction of gold constraint words kept.
- Compression: achieved keep ratio / tokens saved.
- Efficiency: compressor latency, reader prefill latency, end-to-end latency, GPU energy (NVML) per query.
- Ablations: −type-emb, −weighted loss, −span protection, λ sweep, keep-ratio sweep (0.2–0.7).

## 6. Schedule (from 1 Nov 2026)

| Dates | Milestone | Status |
|---|---|---|
| 1–7 Nov | Novelty check, related work, data generator, tagger, baselines | **done** (code + data built 1 Nov) |
| 8–20 Nov | Train ConKeep (8 models), full comparison | **done 2 Nov**: 3 seeds base/full, ablations, λ sweep, full eval grid; full draft in `overleaf/main.tex` |
| 21 Nov–1 Dec | Larger readers (Qwen2.5-3B/7B on a bigger GPU), more seeds, human-written test set (≈200 policy QA items) | TODO |
| 2–12 Dec | Final runs, energy measurements, ablations | v1 done; rerun at scale |
| 13–20 Dec | Error analysis, writing polish, internal review by Prof. Nur | TODO |
| 21–23 Dec | Final checks (anonymity, page count, checklist), submit to EasyChair | TODO |

## 7. Repository layout

```
Prof Nur/
├── PLAN.md                ← this file
├── codebase/              ← all code, data, results (see codebase/README.md)
└── overleaf/              ← upload this folder (zip) to Overleaf; main.tex compiles with pdfLaTeX
```

## 8. Risks & mitigations

- *Synthetic data too easy* → OOD split with unseen domains/templates + real SQuAD subset.
- *Small GPU (6 GB)* → 14M compressor, 1.5B reader in fp16; scripts accept `--reader` for bigger models.
- *Novelty overlap* (LLMLingua-2, CompAct, RECOMP) → our angle is explicit constraint preservation +
  CRR metric + energy accounting; state differences clearly in Related Work.

## 8b. Open issues found in the 2 Nov re-evaluation

- **Generator bias:** every `unless` question in ConstraintQA-Syn has gold answer "no", so evidence-dropping
  compressors score ~100% on that type. Fix `synth.py` (balance yes/no), regenerate, re-run eval.
- **Accuracy gain vs ConKeep-base is not significant** (paired bootstrap CIs include 0); the CRR gain on
  SQuAD-C is (+10.1 at r=0.1, CI [+8.3, +11.9]). Larger readers (3B/7B) are the main test of whether CRR → accuracy.
- Ablations are seed 0 only; differences are within seed noise — add seeds 1–2.
- Prefill latency (batch 1, 20 prompts) was noise-dominated; the paper now reports batched read time instead.

## 9. Pre-submission checklist

- [ ] Anonymous (no names, no acknowledgements, no identifying URLs — code link as "anonymised").
- [ ] Compiles on Overleaf with pdfLaTeX, no forbidden packages (hyperref etc.).
- [ ] All numbers in the paper produced by `codebase/scripts/run_all.*` and copied from `codebase/results/`.
- [ ] Reproducibility checklist filled.
- [ ] Re-check deadline and page limit on EasyChair page.
