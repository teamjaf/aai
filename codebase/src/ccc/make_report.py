"""Turn results/summary.csv into LaTeX tables and PDF figures for the paper.

Usage: python -m ccc.make_report ../results ../../overleaf
"""
import os
import re
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SETS = [("syn_test_id", "Syn-ID"), ("syn_test_ood", "Syn-OOD"), ("squad_test_constraint", "SQuAD-C")]
MAIN = [("truncate", "Truncation"), ("random", "Random drop"), ("bm25", "BM25 sentences"),
        ("selective_context", "Selective Context"), ("llmlingua2", "LLMLingua-2 (177M)"),
        ("conkeep_base", "ConKeep-base (14M)"), ("conkeep_full", "ConKeep (14M, ours)")]
COLORS = {"truncate": "#9e9e9e", "random": "#bdbdbd", "bm25": "#8c6d31", "selective_context": "#e6550d",
          "llmlingua2": "#756bb1", "conkeep_base": "#6baed6", "conkeep_full": "#08519c"}


def load(res):
    df = pd.read_csv(os.path.join(res, "summary.csv"))
    df["family"] = df["method"].str.replace(r"_s\d+$", "", regex=True)
    df["seed"] = df["method"].str.extract(r"_s(\d+)$")[0]
    return df


def agg(df, metric):
    """mean and std over seeds per (set, family, ratio)."""
    g = df.groupby(["set", "family", "ratio"])[metric]
    return g.mean(), g.std().fillna(0), g.count()


def fmt(m, s, n, pct=True, bold=False):
    k = 100 if pct else 1
    txt = f"{m*k:.1f}" + (f"$_{{\\pm{s*k:.1f}}}$" if n > 1 else "")
    return f"\\textbf{{{txt}}}" if bold else txt


def main_table(df, ratios=(0.1, 0.2, 0.33)):
    am, asd, an = agg(df, "acc")
    cm, csd, cn = agg(df, "crr")
    cols = len(SETS) * len(ratios)
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\begin{tabular}{l" + "c" * cols + "c}", r"\toprule",
             " & " + " & ".join(f"\\multicolumn{{{len(ratios)}}}{{c}}{{{lab} accuracy (\\%)}}" for _, lab in SETS)
             + r" & CRR (\%) \\",
             "".join(f"\\cmidrule(lr){{{2+i*len(ratios)}-{1+(i+1)*len(ratios)}}}" for i in range(len(SETS))),
             "Keep ratio $r$ & " + " & ".join(f"{r:g}" for _ in SETS for r in ratios) + r" & avg@0.2 \\", r"\midrule"]
    full = [am.get((s, "full", 1.0), float("nan")) for s, _ in SETS]
    lines.append("Full context ($r{=}1$) & " + " & ".join(
        f"\\multicolumn{{{len(ratios)}}}{{c}}{{{f*100:.1f}}}" for f in full) + r" & 100.0 \\")
    lines.append(r"\midrule")
    best = {}
    for s, _ in SETS:
        for r in ratios:
            best[(s, r)] = max(am.get((s, f, r), -1) for f, _ in MAIN)
    for fam, lab in MAIN:
        cells = []
        for s, _ in SETS:
            for r in ratios:
                k = (s, fam, r)
                if k in am:
                    cells.append(fmt(am[k], asd[k], an[k], bold=abs(am[k] - best[(s, r)]) < 1e-9))
                else:
                    cells.append("--")
        crr = [cm[(s, fam, 0.2)] for s, _ in SETS if (s, fam, 0.2) in cm]
        cells.append(f"{100*sum(crr)/len(crr):.1f}" if crr else "--")
        lines.append(f"{lab} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Downstream accuracy of a Qwen2.5-1.5B-Instruct reader on compressed contexts at different "
              r"keep ratios $r$ (fraction of context words kept). ConKeep rows: mean$\pm$std over 3 training seeds. "
              r"CRR: constraint retention rate (share of answer-relevant constraint words kept), averaged over the "
              r"three test sets at $r{=}0.2$. Best compressed result per column in bold.}",
              r"\label{tab:main}", r"\end{table*}"]
    return "\n".join(lines)


def ablation_table(df, ratios=(0.2, 0.33)):
    rows = [("conkeep_full", "ConKeep (full)"), ("abl_full-span", "\\quad $-$ span-protected decoding"),
            ("abl_noemb", "\\quad $-$ constraint-type embeddings"), ("abl_noweight", "\\quad $-$ constraint-weighted loss"),
            ("conkeep_base", "ConKeep-base (none of the three)"), ("abl_base+span", "ConKeep-base $+$ span decoding")]
    d0 = df[df["seed"].isin(["0"])]
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{l" + "cc" * len(ratios) + "}", r"\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{$r{{=}}{r:g}$}}" for r in ratios) + r" \\",
             " & " + " & ".join("Acc & CRR" for _ in ratios) + r" \\", r"\midrule"]
    for fam, lab in rows:
        cells = []
        for r in ratios:
            sub = d0[(d0["family"] == fam) & (d0["ratio"] == r)]
            if len(sub) == len(SETS):
                cells += [f"{100*sub['acc'].mean():.1f}", f"{100*sub['crr'].mean():.1f}"]
            else:
                cells += ["--", "--"]
        lines.append(f"{lab} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Ablations (seed 0), accuracy and CRR (\%) averaged over Syn-ID, Syn-OOD and SQuAD-C.}",
              r"\label{tab:ablation}", r"\end{table}"]
    return "\n".join(lines)


PARAMS = {"truncate": "0", "random": "0", "bm25": "0", "selective_context": "124M", "llmlingua2": "177M",
          "conkeep_base": "14M", "conkeep_full": "14M"}


def efficiency_table(df, r=0.2):
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Method & Params & Tok. & Comp. & Prefill & Energy \\",
             r" & & & (ms) & (ms) & (J/q) \\", r"\midrule"]
    d = df[df["seed"].isna() | (df["seed"] == "0")]

    def row(fam, ratio, lab):
        sub = d[(d["family"] == fam) & (d["ratio"] == ratio)]
        if sub.empty:
            return None
        e = (sub["comp_J"] + sub["read_J"]).mean()
        return (f"{lab} & {PARAMS.get(fam, '--')} & {sub['prompt_tokens'].mean():.0f} & {sub['comp_ms'].mean():.1f} & "
                f"{sub['prefill_ms'].mean():.1f} & {e:.2f} \\\\")

    out = [row("full", 1.0, "Full context")]
    out += [row(f, r, lab) for f, lab in MAIN]
    lines += [x for x in out if x]
    lines += [r"\bottomrule", r"\end{tabular}",
              rf"\caption{{Cost per query at $r{{=}}{r:g}$, averaged over the three test sets (RTX~4050 Laptop GPU, "
              r"6\,GB). Tok.: reader prompt tokens; Comp.: compressor latency; Prefill: reader prefill latency "
              r"(batch 1); Energy: GPU energy for compression + reading (batch 16).}",
              r"\label{tab:efficiency}", r"\end{table}"]
    return "\n".join(lines)


def ratio_figure(df, path):
    am, asd, _ = agg(df, "acc")
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2), sharey=False)
    for ax, (s, lab) in zip(axes, SETS):
        for fam, name in MAIN:
            rs = sorted(r for (ss, f, r) in am.index if ss == s and f == fam)
            if not rs:
                continue
            ys = [am[(s, fam, r)] * 100 for r in rs]
            ax.plot(rs, ys, marker="o", ms=3, lw=1.6 if fam == "conkeep_full" else 1.0,
                    color=COLORS[fam], label=name)
        if (s, "full", 1.0) in am:
            ax.axhline(am[(s, "full", 1.0)] * 100, ls="--", lw=0.8, color="black", label="Full context")
        ax.set_title(lab, fontsize=9)
        ax.set_xlabel("keep ratio $r$", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3, lw=0.5)
    axes[0].set_ylabel("accuracy (%)", fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def kind_figure(df, path, r=0.2, tset="syn_test_ood"):
    kinds = [("acc_neg", "negation"), ("acc_exc", "exception"), ("acc_unless", "unless"), ("acc_qty", "quantity"),
             ("acc_time", "deadline")]
    fams = [("selective_context", "Sel. Context"), ("llmlingua2", "LLMLingua-2"), ("conkeep_base", "ConKeep-base"),
            ("conkeep_full", "ConKeep")]
    d = df[(df["set"] == tset) & (df["ratio"] == r)]
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    w = 0.8 / len(fams)
    for j, (fam, lab) in enumerate(fams):
        sub = d[d["family"] == fam]
        if sub.empty:
            continue
        ys = [sub[k].mean() * 100 for k, _ in kinds]
        ax.bar([i + (j - len(fams) / 2 + 0.5) * w for i in range(len(kinds))], ys, w, color=COLORS[fam], label=lab)
    ax.set_xticks(range(len(kinds)))
    ax.set_xticklabels([k for _, k in kinds], fontsize=7)
    ax.set_ylabel("accuracy (%)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6, ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.25))
    ax.grid(axis="y", alpha=0.3, lw=0.5)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    res, ov = sys.argv[1], sys.argv[2]
    os.makedirs(os.path.join(ov, "tables"), exist_ok=True)
    os.makedirs(os.path.join(ov, "figures"), exist_ok=True)
    df = load(res)
    for name, tex in (("main", main_table(df)), ("ablation", ablation_table(df)), ("efficiency", efficiency_table(df))):
        with open(os.path.join(ov, "tables", f"{name}.tex"), "w") as f:
            f.write(tex + "\n")
    ratio_figure(df, os.path.join(ov, "figures", "acc_vs_ratio.pdf"))
    kind_figure(df, os.path.join(ov, "figures", "acc_by_kind.pdf"))
    print("wrote tables and figures to", ov)
