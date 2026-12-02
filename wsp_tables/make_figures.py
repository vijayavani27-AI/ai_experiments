"""Make all paper figures from the result JSON files."""
import os, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "/home/user/data/runs"; RES = "/home/user/data/results"
OUT = os.path.join(os.path.dirname(__file__), "..", "paper", "figures")
os.makedirs(OUT, exist_ok=True)
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#6a4ce2"
GRID, TXT2 = "#e6e6e6", "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "lines.linewidth": 2, "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
J = lambda p: json.load(open(p)) if os.path.exists(p) else None


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(f"{OUT}/{name}.{ext}")
    plt.close(fig)


# 1. training curves -------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.5, 3.4))
for name, col, lab, ls in [("base_d128", C2, "baseline d=128 (no tables)", "-"),
                           ("table_d128", C1, "tables d=128 (150M-token tables)", "-"),
                           ("table_d128_D19M", C3, "tables d=128 (19M-token tables)", "--"),
                           ("base_d256", C4, "baseline d=256 (3.2x params)", ":")]:
    j = J(f"{R}/{name}.json")
    if not j: continue
    c = j["curve"][1:]
    ax.plot([r["tokens"] / 1e6 for r in c], [r["val"] for r in c], color=col, ls=ls, label=lab)
ax.set_xlabel("training tokens (millions)"); ax.set_ylabel("validation loss (nats / token)")
ax.set_ylim(top=5.6); ax.legend(fontsize=8)
save(fig, "fig1_training_curves")

# 2. scaling: equivalent model size -----------------------------------------------------------
ppl = J(f"{RES}/ppl.json")
if ppl:
    bases = sorted([k for k in ppl if k.startswith("base_")], key=lambda k: ppl[k]["params"])
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    N = [ppl[k]["params"] for k in bases]; P = [ppl[k]["word_ppl"] for k in bases]
    ax.plot(N, P, "o-", color=C2, ms=7, label="baselines, no tables (d = " + ", ".join(k.split("d")[-1] for k in bases) + ")")
    for k, mk, col, lab in [("table_d128", "*", C1, "tables, d=128"), ("table_d192", "*", C1, "tables, d=192"),
                            ("table_d128_D19M", "D", C3, "tables from 19M tokens, d=128")]:
        if k not in ppl: continue
        ax.plot(ppl[k]["params"], ppl[k]["word_ppl"], mk, color=col, ms=13 if mk == "*" else 8, label=None)
        ax.annotate(f"{lab}: {ppl[k]['word_ppl']:.0f}", (ppl[k]["params"], ppl[k]["word_ppl"]), textcoords="offset points",
                    xytext=(9, -3), fontsize=8, color="#191919")
    best = min(P)
    ax.axhline(best, color=C2, lw=1, ls=":")
    ax.text(N[0], best * 1.03, f"best baseline: {best:.0f}", fontsize=8, color=TXT2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("trained parameters"); ax.set_ylabel("word-level perplexity (2,000 docs)")
    ax.legend(fontsize=8, loc="upper right")
    save(fig, "fig2_scaling")

# 3. table size scaling (no retraining) -------------------------------------------------------
eb = J(f"{RES}/exp_b.json")
if eb:
    fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.3), sharey=True)
    for ax in axs: ax.set_xscale("log", base=2)
    pr = sorted([(float(k.split("_")[1]), v["word_ppl"]) for k, v in eb.items() if k.startswith("prune_")]) + [(1.0, eb["full"]["word_ppl"])]
    axs[0].plot([x for x, _ in pr], [y for _, y in pr], "o-", color=C1, ms=6, label="table model, pruned tables")
    cs = {"D19M": 18.75, "D37M": 37.5, "D75M": 75, "D150M": 150, "D300M": 300, "D600M": 600}
    co = sorted([(cs[k.split("_")[1]], v["word_ppl"]) for k, v in eb.items() if k.startswith("corpus_")])
    axs[1].plot([x for x, _ in co], [y for _, y in co], "o-", color=C1, ms=6, label="table model, swapped tables")
    axs[0].set_xticks([1/64, 1/32, 1/16, 1/8, 1/4, 1/2, 1]); axs[0].set_xticklabels(["1/64", "1/32", "1/16", "1/8", "1/4", "1/2", "1"])
    axs[1].set_xticks([18.75, 37.5, 75, 150, 300, 600]); axs[1].set_xticklabels(["19M", "37.5M", "75M", "150M", "300M", "600M"])
    axs[1].axvline(150, color=TXT2, lw=1, ls=":"); axs[1].text(155, axs[1].get_ylim()[1] if False else max(y for _, y in co), " used in\n training", fontsize=8, color=TXT2, va="top")
    for ax in axs:
        if "base_d128" in eb:
            ax.axhline(eb["base_d128"]["word_ppl"], color=C2, lw=1.5, ls="--", label="baseline d=128 (no tables)")
        ax.legend(fontsize=8)
    axs[0].set_xlabel("fraction F of table entries kept (most frequent)"); axs[0].set_ylabel("word-level perplexity")
    axs[1].set_xlabel("tokens the tables were compiled from")
    save(fig, "fig3_table_size")

    # 4. channel ablation
    full = eb["full"]["word_ppl"]
    names = {"ngram": "n-gram (4)", "in_context": "in-context (2)", "skip": "skip-gram (3)", "synonym": "synonym (1)",
             "concept": "concept (1)", "all": "all 11 channels"}
    ab = [(names[k[7:]], 100 * (v["word_ppl"] / full - 1)) for k, v in eb.items() if k.startswith("ablate_")]
    ab.sort(key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(5.5, 2.9))
    ax.barh([a for a, _ in ab], [d for _, d in ab], color=C1, height=0.6)
    for i, (_, d) in enumerate(ab):
        ax.text(d * 1.08, i, f"+{d:,.0f}%", va="center", fontsize=8, color="#191919")
    ax.set_xscale("log"); ax.set_xlim(1, max(d for _, d in ab) * 12)
    ax.set_xlabel("perplexity increase (%) when a channel group is switched off at test time")
    ax.grid(axis="y", visible=False)
    save(fig, "fig4_channel_ablation")

# 5. knowledge editing ------------------------------------------------------------------------
ec = J(f"{RES}/exp_c.json")
tu = J(f"{RES}/exp_c_tune.json") or {}
if ec:
    for k in ["finetune_tuned", "lora_tuned"]:
        if k in tu: ec[k] = tu[k]
    fig, axs = plt.subplots(1, 4, figsize=(12, 3.2))
    for meth, col, lab, ls in [("edit_layer", C1, "edit layer (no training)", "-"), ("finetune", C2, "fine-tuning", "-"),
                               ("finetune_tuned", C2, "fine-tuning, tuned on dev", "--"), ("lora", C3, "LoRA", "-"),
                               ("lora_tuned", C3, "LoRA, tuned on dev", "--")]:
        if meth not in ec: continue
        cv = ec[meth]["curve"]; x = [r["edits"] for r in cv]
        for ax, key in zip(axs, ["update", "rephrase", "loc_keep"]):
            ax.plot(x, [100 * r[key] for r in cv], "o", ls=ls, ms=4, color=col, label=lab)
        axs[3].plot(x, [r["ppl"] for r in cv], "o", ls=ls, ms=4, color=col, label=lab)
    for ax, t in zip(axs, ["edited facts recalled (%)", "paraphrases answered (%)", "unrelated answers unchanged (%)", "word-level perplexity"]):
        ax.set_title(t, fontsize=9); ax.set_xlabel("sequential edits")
    for ax in axs[:3]: ax.set_ylim(-3, 103)
    axs[3].set_yscale("log"); axs[3].axhline(ec["base"]["ppl"], color=TXT2, lw=1, ls=":")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, -0.02), markerscale=0.8)
    save(fig, "fig5_editing")
    sw = ec["tau_sweep"]
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot([s["tau"] for s in sw], [100 * s["rephrase"] for s in sw], "o-", color=C1, ms=5, label="paraphrases answered")
    ax.plot([s["tau"] for s in sw], [100 * s["same_subject_keep"] for s in sw], "o-", color=C2, ms=5, label="same subject, other relation: unchanged")
    ax.plot([s["tau"] for s in sw], [100 * s["update"] for s in sw], "o-", color=C3, ms=5, label="edited prompt answered")
    ax.axvline(ec["tau"], color=TXT2, lw=1, ls=":"); ax.text(ec["tau"], 50, f" chosen τ={ec['tau']}", fontsize=8, color=TXT2)
    ax.set_xlabel("cosine threshold τ"); ax.set_ylabel("%"); ax.legend(fontsize=7.5)
    save(fig, "fig6_tau_sweep")

# 7. where the tables help ---------------------------------------------------------------------
an = J(f"{RES}/analysis.json")
if an:
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.0), gridspec_kw={"width_ratios": [5, 5, 4]})
    for ax, key, t in [(axs[0], "target_frequency", "by target-token frequency"), (axs[1], "position", "by position in window")]:
        rows = an[key]
        ax.bar(range(len(rows)), [-r["delta"] for r in rows], color=C1, width=0.6)
        ax.set_xticks(range(len(rows))); ax.set_xticklabels([r["bucket"] for r in rows], fontsize=7, rotation=15)
        ax.set_title(t, fontsize=9); ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("loss reduction from tables (nats/token)")
    rows = an["repeat"] + an["ng4_hit"]
    axs[2].bar(range(len(rows)), [-r["delta"] for r in rows], color=[C1, C1, C3, C3], width=0.6)
    axs[2].set_xticks(range(len(rows))); axs[2].set_xticklabels(["repeat", "new", "4-gram\nseen", "4-gram\nunseen"], fontsize=7.5)
    axs[2].set_title("by context type", fontsize=9); axs[2].grid(axis="x", visible=False)
    save(fig, "fig7_where_tables_help")
print("figures written to", os.path.abspath(OUT))
