**Subject:** EMC² @ AAAI-27 paper: your 24 Dec review addressed, final version for approval

**Attach:** `final_aaai_emc2_submit.pdf`, `Nur_review_response.md`

---

Dear Dr Nur,

Thank you for your detailed review of 24 December. I have revised the paper and attached the final
version, along with a point-by-point summary of what was changed for each of your comments (A–J and
the notes on the PDF).

**What changed:**

- **Title and question:** the paper now uses your title, "Semantic Constraint-Preserving Context
  Compression for Large Language Models", and your research question.
- **Formal decoding (B):** the decoding step is now a formal 0/1 knapsack objective with a proven
  approximation bound (Proposition 1). Your Set A / Set B example is worked through in the text.
- **Overlapping spans (C):** the text now explains how they are resolved, using your "no more than
  12 credits" example.
- **New metrics (D):** CRR has a proper formula, and there are three new measures: the Constraint
  Preservation Index (CPI), strict CPI and irrelevant constraint survival (ICS). CPI predicts reader
  accuracy where CRR does not. Accuracy is 78.6% when constraints survive with their scope, but 61.1% when
  only the constraint words survive.
- **Your examples (E):** they are analysed with the actual tagger output, showing where fixed spans fall
  short.
- **Latency and memory (H):** a new table reports time to first token, end-to-end latency and reader
  memory. On long contexts, TTFT falls from 133 to 52 ms and peak memory at batch 32 falls from 8.1 to
  4.5 GB.
- **BM25 and the loss (F, G):** both are now discussed more carefully. The new metrics show that the
  weighted loss mainly reduces irrelevant constraints, from 21.0 to 17.2.
- **Code release:** an anonymised release with code, data, results and automated tests is linked in the
  paper: https://anonymous.4open.science/r/conkeep-9621/

**Not done:** a new semantic mechanism (the dependency graph), the extra baselines, an improved loss and the
realistic long-context retrieval test would all need new training or new experiments, which there was no
time for before the deadline. The paper states them as limitations and future work.

The paper is 8 pages plus references, within the EMC² limit. All numbers were re-checked against the
result files.

The submission deadline is 25 December, 23:59 AoE. Could you let me know if you are happy for me to submit
this version, or if there is anything you would like changed?

Kind regards,
[Your name]
