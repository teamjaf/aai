# How the paper started and how it was reframed

Target: EMC² (energy-efficient ML) workshop at AAAI 2027.

## In short

| Stage | When (2026) | What the paper claimed |
|---|---|---|
| 0. Idea | 1 Nov | A small compressor that protects constraint words will keep accuracy and save energy |
| 1. First results | 2–3 Nov | It beats a much larger compressor; constraint awareness keeps more constraints, accuracy gain unclear |
| 2. Harder tests | 3 Dec | Still beats generic compressors; constraint awareness adds little, even with bigger readers |
| 3. Fairer baselines | 3–4 Dec | Accuracy comes from reading the question; the small model's advantage is cost |

## 0. Where I started

**Problem:** compressors drop words that look unimportant. Dropping *not*, *unless* or a number can reverse the meaning of a passage.

**Question:** can a 14M-parameter encoder compress RAG context aggressively, keep the constraints, and so keep accuracy at a fraction of the tokens, latency and energy?

**Method (ConKeep):** a rule-based constraint tagger, constraint-type embeddings, a constraint-weighted loss and span-protected decoding.

**Expected story:** *constraint awareness is what makes compression safe.*

## 1. First results (v1)

Setup: synthetic ID and OOD sets plus SQuAD-C, Qwen2.5-1.5B reader, laptop RTX 4050.

| Finding at 20% of words kept | Result |
|---|---|
| ConKeep vs full context, mean accuracy | 74.6% vs 73.4% |
| Public LLMLingua-2 | 43.5% |
| GPU energy | 4.6× less than full context |
| Constraint words kept on real text (10% kept) | +10 points over ConKeep-base |
| Accuracy gain from constraint awareness | within seed noise |

**Problems found on re-checking (2 Nov):**
- Every *unless* question had the answer "no", so a compressor that deleted the evidence could still score about 100% on them.
- The accuracy gain over ConKeep-base was not significant.
- Ablations used one seed only.

**Framing then:** constraint-preserving compression works; judge compressors by what they keep, not only by accuracy.

## 2. Making the tests harder (v2)

**Changes:**
- Balanced the *unless* questions.
- Added minimal pairs (twin questions that differ only in the constraint).
- Added CondaQA as a zero-shot negation test.
- Retrained LLMLingua-2 on my data, so training domain was no longer an excuse.
- Used 600 questions per synthetic set and SQuAD-C, 3-seed ablations, and 3B and 7B readers.

**Results:**
- ConKeep 70.5% vs full context 70.8% mean accuracy. This is not directly comparable with v1, because the test sets changed.
- Retrained LLMLingua-2 reached 57.1%, and the public one 42.4%.
- The constraint-retention gain was 7.9 points.
- Accuracy gain was at most 2.6 points, and none at 20% kept with the 3B and 7B readers.

**Reframing:** the hope that a bigger reader would turn kept constraints into accuracy did not hold. The headline moved to SQuAD-C (65.1% vs 30–32% for LLMLingua-2), with constraint awareness reported as a small effect.

**Remaining weakness:** the retrained LLMLingua-2 did not read the question and ConKeep did. The comparison could not show *why* ConKeep won.

## 3. Fairer baselines and real costs (v3, current)

**Changes:**
- Added a question-aware retrained LLMLingua-2 (3 seeds), LongLLMLingua and BM25 + constraint spans.
- Added a Phi-3.5 reader and long contexts (SQuAD-C-Long).
- Re-measured cost on a V100 with several batch settings and CPU latency.

**Results that changed the story:**

| Earlier belief | What the new results showed |
|---|---|
| ConKeep beats a 13× larger compressor | Only when that compressor cannot read the question. With the question: difference of −0.5 points (not significant) on the 1.5B reader, and it is 1.4–2.0 points ahead on larger readers |
| Keeping constraints protects accuracy | BM25 + constraint spans keeps 99% of constraints on SQuAD-C but scores 46.7% vs 65.1% for ConKeep |
| 4.6× energy saving | 1.16–1.75× on short contexts on a V100; the laptop figure came mostly from padding under memory pressure |
| Compression pays off more on long inputs | True (2.2–2.6×), but BM25 is cheaper and more accurate on this long set |
| A larger loss weight keeps more constraints | The re-run weight sweep showed no clear trend |

**Final framing:** *Don't Drop the Not: What a 14M-Parameter Context Compressor Keeps, and What It Costs*

- Constraint awareness is now something the paper **tests**, not something it **sells**.
- Accuracy comes mainly from reading the question and from the training data.
- The case for the 14M model is cost: 13× smaller, 4–6× faster on CPU, less energy than the other learned compressors.
- The limits are stated: BM25 wins when the right passage is easy to find.

## What stayed the same

- The motivating problem (dropping *not* can flip the meaning).
- The ConKeep method.
- Constraint retention rate (CRR) and ConstraintQA-Syn as evaluation tools.
- The energy-efficiency angle for the venue.

## Still open

- Long contexts with on-topic distractors, where a learned compressor might beat BM25.
- A human-written policy question set (planned, not done).
- `PLAN.md` and `codebase/README.md` still describe the original framing.
