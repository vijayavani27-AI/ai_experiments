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
    N = np.array([ppl[k]["params"] for k in bases]); L = np.array([np.log(ppl[k]["word_ppl"]) for k in bases])
    b, a = np.polyfit(np.log(N), np.log(L), 1)
    xs = np.geomspace(N.min() / 1.3, N.max() * 2.5, 50)
    ax.plot(xs, np.exp(np.exp(a) * xs ** b), color=C2, lw=1, ls="--", alpha=.8, label=f"baseline fit: loss ∝ N^{b:.3f}")
    ax.plot(N, np.exp(L), "o", color=C2, ms=7, label="baselines (no tables)")
    for k, mk, col in [("table_d128", "*", C1), ("table_d192", "*", C1), ("table_d128_D19M", "D", C3)]:
        if k not in ppl: continue
        n, p = ppl[k]["params"], ppl[k]["word_ppl"]
        neq = np.exp((np.log(np.log(p)) - a) / b)
        ax.plot(n, p, mk, color=col, ms=12 if mk == "*" else 7, label=f"{k} (≈{neq/n:.2f}x size-equivalent)")
        ax.annotate("", xy=(neq, p), xytext=(n, p), arrowprops=dict(arrowstyle="->", color=col, lw=1))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("trained parameters"); ax.set_ylabel("word-level perplexity")
    ax.legend(fontsize=7.5)
    save(fig, "fig2_scaling")

# 3. table size scaling (no retraining) -------------------------------------------------------
eb = J(f"{RES}/exp_b.json")
if eb:
    fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.3), sharey=True)
    pr = sorted([(float(k.split("_")[1]), v["word_ppl"]) for k, v in eb.items() if k.startswith("prune_")]) + [(1.0, eb["full"]["word_ppl"])]
    axs[0].plot([x for x, _ in pr], [y for _, y in pr], "o-", color=C1, ms=6, label="table model, pruned tables")
    cs = {"D19M": 18.75, "D37M": 37.5, "D75M": 75, "D150M": 150, "D300M": 300, "D600M": 600}
    co = sorted([(cs[k.split("_")[1]], v["word_ppl"]) for k, v in eb.items() if k.startswith("corpus_")])
    axs[1].plot([x for x, _ in co], [y for _, y in co], "o-", color=C1, ms=6, label="table model, swapped tables")
    axs[1].axvline(150, color=TXT2, lw=1, ls=":"); axs[1].text(155, axs[1].get_ylim()[1] if False else max(y for _, y in co), " used in\n training", fontsize=8, color=TXT2, va="top")
    for ax in axs:
        if "base_d128" in eb:
            ax.axhline(eb["base_d128"]["word_ppl"], color=C2, lw=1.5, ls="--", label="baseline d=128 (no tables)")
        ax.set_xscale("log", base=2); ax.legend(fontsize=8)
    axs[0].set_xlabel("fraction F of table entries kept (most frequent)"); axs[0].set_ylabel("word-level perplexity")
    axs[1].set_xlabel("table corpus (millions of tokens)")
    save(fig, "fig3_table_size")

    # 4. channel ablation
    ab = [(k[7:], v["word_ppl"] - eb["full"]["word_ppl"]) for k, v in eb.items() if k.startswith("ablate_") and k != "ablate_all"]
    ab.sort(key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    ax.barh([a for a, _ in ab], [d for _, d in ab], color=C1, height=0.6)
    for i, (_, d) in enumerate(ab):
        ax.text(d, i, f" +{d:.2f}", va="center", fontsize=8, color="#191919")
    ax.set_xlabel("perplexity increase when the channel group is switched off at test time")
    ax.grid(axis="y", visible=False)
    if "ablate_all" in eb:
        ax.set_title(f"all channels off: +{eb['ablate_all']['word_ppl'] - eb['full']['word_ppl']:.1f} (model relies on tables)", fontsize=9, color=TXT2)
    save(fig, "fig4_channel_ablation")

# 5. knowledge editing ------------------------------------------------------------------------
ec = J(f"{RES}/exp_c.json")
if ec:
    fig, axs = plt.subplots(1, 4, figsize=(12, 3.0))
    for meth, col, lab in [("edit_layer", C1, "edit layer (no training)"), ("finetune", C2, "fine-tuning"), ("lora", C3, "LoRA")]:
        if meth not in ec: continue
        cv = ec[meth]["curve"]; x = [r["edits"] for r in cv]
        for ax, key in zip(axs, ["update", "rephrase", "loc_keep"]):
            ax.plot(x, [100 * r[key] for r in cv], "o-", ms=4, color=col, label=lab)
        axs[3].plot(x, [r["ppl"] for r in cv], "o-", ms=4, color=col, label=lab)
    for ax, t in zip(axs, ["edited facts recalled (%)", "paraphrases answered (%)", "unrelated answers unchanged (%)", "word-level perplexity"]):
        ax.set_title(t, fontsize=9); ax.set_xlabel("sequential edits")
    for ax in axs[:3]: ax.set_ylim(-3, 103)
    axs[3].set_yscale("log"); axs[3].axhline(ec["base"]["ppl"], color=TXT2, lw=1, ls=":")
    axs[0].legend(fontsize=8)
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
