"""Which hidden-state key separates relations best? (dev facts only; no test data)."""
import sys, os, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from exp_c import build_facts, prompts, enc, Runner, REL
from evaluate import load_model
torch.set_num_threads(1)
model, bank, _ = load_model(sys.argv[1] if len(sys.argv) > 1 else "/home/user/data/runs/table_d128.pt")
_, dev, _ = build_facts()
layers = []
hooks = [b.register_forward_hook(lambda m, i, o: layers.append(o.detach())) for b in model.blocks]
def states(texts):
    seqs = [enc(t) for t in texts]
    layers.clear()
    T = max(map(len, seqs)); x = np.zeros((len(seqs), T), np.int64)
    for i, s in enumerate(seqs): x[i, :len(s)] = s
    tabs = tuple(torch.from_numpy(t) for t in bank.lookup(x)) if bank is not None else None
    with torch.no_grad(): z = model.hidden(torch.from_numpy(x), tabs)
    Ls = list(layers)  # per block outputs (pre-engram for block engram_layer-1)
    out = {}
    last = [len(s) - 1 for s in seqs]
    def at(H, w):
        return torch.stack([H[i, max(0, l - w + 1): l + 1].mean(0) for i, l in enumerate(last)])
    for w in [1, 4, 8]:
        out[f"final_w{w}"] = at(z, w)
        for li, H in enumerate(Ls):
            out[f"L{li+1}_w{w}"] = at(H, w)
        out[f"concat_w{w}"] = torch.cat([F_ / F_.norm(dim=-1, keepdim=True) for F_ in [at(H, w) for H in Ls]], -1)
    out["final_lnf"] = model.lnf(z)[torch.arange(len(seqs)), last]
    return out
# records: canonical prompt; queries: paraphrases (same relation) and other-relation prompts (same subject)
recs = states([prompts(f, "canon")[0] for f in dev])
by_s = {}
for i, f in enumerate(dev): by_s.setdefault(f["s"], []).append(i)
para_q, para_t = [], []
for i, f in enumerate(dev):
    for p in prompts(f, "para"): para_q.append(p); para_t.append(i)
other_q, other_s = [], []
for f in dev[::2]:
    used = {dev[j]["r"] for j in by_s[f["s"]]}
    for r in [x for x in REL if x not in used][:2]:
        other_q.append(prompts({"s": f["s"], "r": r}, "all")[1]); other_s.append(f["s"])
P = states(para_q); O = states(other_q)
res = {}
for k in recs:
    R = recs[k] / recs[k].norm(dim=-1, keepdim=True)
    Pn = P[k] / P[k].norm(dim=-1, keepdim=True); On = O[k] / O[k].norm(dim=-1, keepdim=True)
    correct, pos = 0, []
    for q, t in enumerate(para_t):
        cands = by_s[dev[t]["s"]]; sims = R[cands] @ Pn[q]
        correct += int(cands[int(sims.argmax())] == t); pos.append(float(sims.max()))
    neg = [float((R[by_s[s]] @ On[q]).max()) for q, s in enumerate(other_s)]
    pos, neg = np.array(pos), np.array(neg)
    # best achievable: threshold that maximises (paraphrase recall + other-relation keep)/2
    best = max(((pos >= t).mean() * 0 + ((pos >= t) & True).mean() + (neg < t).mean()) / 2 for t in np.linspace(0, 1, 201))
    auc = float((pos[:, None] > neg[None, :]).mean())
    res[k] = {"pick_correct_relation": correct / len(para_t), "auc_para_vs_other": auc, "best_balanced": best}
for k, v in sorted(res.items(), key=lambda kv: -kv[1]["auc_para_vs_other"])[:12]:
    print(f"{k:12s} pick {v['pick_correct_relation']:.3f}  auc {v['auc_para_vs_other']:.3f}  balanced {v['best_balanced']:.3f}")
print("paper key (final_w1):", res["final_w1"])
name = os.path.basename(sys.argv[1] if len(sys.argv) > 1 else "table_d128.pt")[:-3]
allr = json.load(open("/home/user/data/results/key_probe.json")) if os.path.exists("/home/user/data/results/key_probe.json") else {}
allr[name] = res
json.dump(allr, open("/home/user/data/results/key_probe.json", "w"), indent=1)
