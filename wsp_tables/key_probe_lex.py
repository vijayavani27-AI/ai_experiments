"""Lexical (IDF bag-of-tokens) keys vs hidden-state keys, dev facts only."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from exp_c import build_facts, prompts, enc, REL
_, dev, _ = build_facts()
cnt = np.bincount(np.fromfile("/home/user/data/tok/table.bin", dtype=np.uint16)[:150_000_000], minlength=4096)
idf = np.log(cnt.sum() / (cnt + 1.0))
def key(text, subj):
    ids = [t for t in enc(text.replace(subj, " ")) ][-12:]
    v = np.zeros(4096); np.add.at(v, ids, idf[ids]); return v / (np.linalg.norm(v) + 1e-9)
by_s = {}
for i, f in enumerate(dev): by_s.setdefault(f["s"], []).append(i)
R = np.stack([key(prompts(f, "canon")[0], f["s"]) for f in dev])
pos, correct, n = [], 0, 0
for i, f in enumerate(dev):
    for p in prompts(f, "para"):
        q = key(p, f["s"]); c = by_s[f["s"]]; s = R[c] @ q
        correct += c[int(s.argmax())] == i; n += 1; pos.append(s.max())
neg = []
for f in dev[::2]:
    used = {dev[j]["r"] for j in by_s[f["s"]]}
    for r in [x for x in REL if x not in used][:2]:
        neg.append((R[by_s[f["s"]]] @ key(prompts({"s": f["s"], "r": r}, "all")[1], f["s"])).max())
pos, neg = np.array(pos), np.array(neg)
print("pick", correct / n, "auc", (pos[:, None] > neg[None, :]).mean())
for t in [0.2, 0.3, 0.4, 0.5, 0.6]: print(t, "para recall", (pos >= t).mean(), "other keep", (neg < t).mean())
