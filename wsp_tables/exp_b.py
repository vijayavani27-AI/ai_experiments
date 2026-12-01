"""Experiment B: change the frozen tables of an already-trained model, with no retraining.

  (1) frequency pruning: keep only the most frequent fraction F of the table entries
  (2) table-corpus swap: replace the tables by ones compiled from 1/8x .. 4x as much text
  (3) channel ablation: switch off one channel group at a time
"""
import os, sys, json, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from evaluate import load_model, windows, evaluate
from channels import TableBank

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="/home/user/data/runs/table_d128.pt")
ap.add_argument("--docs", type=int, default=600)
ap.add_argument("--out", default="/home/user/data/results/exp_b.json")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("THREADS", 4)))
TD = "/home/user/data/tables"
res = json.load(open(a.out)) if os.path.exists(a.out) else {}
def save(): json.dump(res, open(a.out, "w"), indent=1)

model, bank, args = load_model(a.ckpt)
X, M, W = windows(a.docs)
train_tables = args["tables"]

def run(key, b):
    if key in res: print(key, res[key]["word_ppl"], "(cached)"); return
    r = evaluate(model, b, X, M, W); res[key] = r; save()
    print(key, f"{r['word_ppl']:.2f}", flush=True)

# reference: the baseline without tables on the same documents
for base in ["base_d96", "base_d128", "base_d192", "base_d256"]:
    p = f"/home/user/data/runs/{base}.pt"
    if os.path.exists(p) and base not in res:
        bm, _, _ = load_model(p); res[base] = evaluate(bm, None, X, M, W); save()
        print(base, res[base]["word_ppl"], flush=True)

run("full", bank)
# (1) pruning
for F in [1/64, 1/32, 1/16, 1/8, 1/4, 1/2]:
    run(f"prune_{F:.4f}", TableBank(train_tables, keep_frac=F))
# (2) swapping in tables compiled from a different amount of text
for d in ["D19M", "D37M", "D75M", "D150M", "D300M", "D600M"]:
    if os.path.exists(f"{TD}/{d}/syn.npz"):
        run(f"corpus_{d}", TableBank(f"{TD}/{d}"))
# (3) channel ablation (switch a group off at evaluation)
groups = {"ngram": ["ng1", "ng2", "ng3", "ng4"], "skip": ["skA", "skB", "skC"], "synonym": ["syn"],
          "concept": ["con"], "in_context": ["ic1", "ic2"], "all": bank.names}
for g, chans in groups.items():
    run(f"ablate_{g}", TableBank(train_tables, channels=[c for c in bank.names if c not in chans]))
