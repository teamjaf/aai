# ConKeep — Constraint-Preserving Context Compression with a Small Model

Code for the EMC² @ AAAI 2027 workshop submission
*"Don't Drop the *Not*: Constraint-Preserving Context Compression with a 14M-Parameter Encoder"*.

## Layout

```
codebase/
├── src/ccc/
│   ├── tagger.py        rule-based constraint tagger (NEG / EXC / QTY / TIME spans)
│   ├── synth.py         ConstraintQA-Syn generator (ID + OOD domains/templates, gold keep-labels)
│   ├── squad.py         SQuAD silver training labels + SQuAD-C constraint test subset
│   ├── prepare_data.py  builds everything into data/
│   ├── model.py         ConKeep: ELECTRA-small token classifier + constraint-type embeddings
│   ├── train.py         training (variants: base / full / noemb / noweight)
│   ├── compressors.py   baselines (truncate, random, BM25, Selective Context, LLMLingua-2) + ConKeep decoding
│   ├── reader.py        Qwen2.5-1.5B-Instruct reader, answer scoring, NVML energy meter
│   ├── evaluate.py      full grid: compressors × keep ratios × test sets  -> results/summary.csv
│   ├── intrinsic.py     reader-free CRR / gold-recall evaluation
│   ├── lam_sweep.py     λ (constraint loss weight) sweep
│   └── make_report.py   LaTeX tables + PDF figures -> ../overleaf
├── scripts/run_all.sh   reproduces every number in the paper
├── data/                generated datasets (jsonl)
├── checkpoints/         trained ConKeep models
└── results/             summary.csv, raw per-example predictions, intrinsic.csv, lam_sweep.csv
```

## Setup (tested: Windows 11, Python 3.12, RTX 4050 Laptop 6 GB, CUDA 12.4)

```bash
python -m venv .venv
.venv/Scripts/pip install torch --index-url https://download.pytorch.org/whl/cu124
.venv/Scripts/pip install -r requirements.txt
bash scripts/run_all.sh          # ≈ 4–5 h on a 6 GB laptop GPU
```

Use `PY=python bash scripts/run_all.sh` on Linux. A bigger reader can be selected with
`python -m ccc.evaluate --reader Qwen/Qwen2.5-7B-Instruct` (needs ≥16 GB GPU).

## Method in one paragraph

A rule-based tagger marks negations, exceptions, quantities and deadlines as short spans. A 14M-parameter
ELECTRA-small encoder reads `[CLS] question [SEP] context` with an extra *constraint-type embedding* added
to every token and predicts a keep-probability per word; it is trained with BCE where constraint words get
weight λ=3. At inference, for a keep ratio *r*, words are selected greedily by probability, but each
constraint span is an atomic unit — kept whole or not at all — so "not allowed" can never become "allowed".
