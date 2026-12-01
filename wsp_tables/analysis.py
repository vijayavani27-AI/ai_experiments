"""Where do the tables help, and which channels does the network trust?

Compares per-token loss of the baseline and the table model on held-out documents, bucketed by
target-token frequency, position in the window, repeated vs. new tokens and 4-gram table hits, and
reads the learned channel gates."""
import os, sys, json, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from evaluate import load_model, windows

torch.set_num_threads(int(os.environ.get("THREADS", 4)))
R = "/home/user/data/runs"
OUT = "/home/user/data/results/analysis.json"
X, M, W = windows(400)
base, _, _ = load_model(f"{R}/base_d128.pt")
tab, bank, _ = load_model(f"{R}/table_d128.pt")
freq = np.bincount(np.fromfile("/home/user/data/tok/train.bin", dtype=np.uint16), minlength=4096)

gate_vals, mix_vals = [], []
tab.lgate.register_forward_hook(lambda m, i, o: gate_vals.append(o.detach().reshape(-1, o.shape[-1])))
tab.engram.mix.register_forward_hook(lambda m, i, o: mix_vals.append(torch.softmax(o.detach(), -1).reshape(-1, o.shape[-1])))

nb, nt, rows = [], [], []
with torch.no_grad():
    for i in range(0, len(X), 32):
        x = X[i:i + 32]; m = M[i:i + 32]
        tabs_np = bank.lookup(x[:, :-1]); tabs = tuple(torch.from_numpy(t) for t in tabs_np)
        xt = torch.from_numpy(x); y = xt[:, 1:]
        lb = F.cross_entropy(base(xt[:, :-1]).flatten(0, 1), y.flatten(), reduction="none").view(y.shape)
        lt = F.cross_entropy(tab(xt[:, :-1], tabs).flatten(0, 1), y.flatten(), reduction="none").view(y.shape)
        yy = x[:, 1:]
        seen = np.array([[yy[b, t] in set(x[b, :t + 1]) for t in range(yy.shape[1])] for b in range(len(x))])
        a, e = bank.slices["ng4"]
        ng4hit = tabs_np[1][:, :, a:e].sum(-1) > 0
        pos = np.broadcast_to(np.arange(yy.shape[1]), yy.shape)
        nb.append(lb.numpy()[m]); nt.append(lt.numpy()[m])
        rows.append(np.stack([freq[yy][m], pos[m], seen[m], ng4hit[m]], 1))
nb, nt, rows = np.concatenate(nb), np.concatenate(nt), np.concatenate(rows)
res = {"overall": {"base": float(nb.mean()), "table": float(nt.mean())}}

def bucket(name, keys, labels):
    out = []
    for k, lab in zip(keys, labels):
        sel = k
        out.append({"bucket": lab, "share": float(sel.mean()), "base_nll": float(nb[sel].mean()),
                    "table_nll": float(nt[sel].mean()), "delta": float(nt[sel].mean() - nb[sel].mean())})
    res[name] = out

f = rows[:, 0]
qs = np.quantile(f, [0.2, 0.4, 0.6, 0.8])
edges = [-1] + list(qs) + [f.max() + 1]
bucket("target_frequency", [(f > edges[i]) & (f <= edges[i + 1]) for i in range(5)],
       ["rarest 20%", "20-40%", "40-60%", "60-80%", "most frequent 20%"])
p = rows[:, 1]
pe = [0, 4, 16, 64, 128, 256]
bucket("position", [(p >= pe[i]) & (p < pe[i + 1]) for i in range(5)], [f"{pe[i]}-{pe[i+1]-1}" for i in range(5)])
bucket("repeat", [rows[:, 2] == 1, rows[:, 2] == 0], ["target seen earlier in window", "new token"])
bucket("ng4_hit", [rows[:, 3] == 1, rows[:, 3] == 0], ["4-gram context in table", "4-gram context unseen"])
g = torch.cat(gate_vals).numpy(); mx = torch.cat(mix_vals).numpy()
res["logit_gate"] = {n: {"mean": float(g[:, i].mean()), "std": float(g[:, i].std())} for i, n in enumerate(bank.names)}
res["engram_mix"] = {n: float(mx[:, i].mean()) for i, n in enumerate(bank.names)}
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps(res, indent=1))
