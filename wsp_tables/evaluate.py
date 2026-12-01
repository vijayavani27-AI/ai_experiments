"""Word-level perplexity on the held-out validation documents.

Every validation document (prefixed with <|eot|>) is cut into windows of T+1 tokens that overlap by
one token, so every token after the separator is predicted exactly once with up to T tokens of
in-document context. Word-level perplexity = exp(sum token NLL / sum whitespace words).

The table bank used at evaluation can differ from the one used in training (swap / prune /
ablate channels), with no retraining.
"""
import os, sys, json, argparse, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from model import LM
from channels import TableBank

DATA = "/home/user/data/tok"


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    tables = a.get("tables")
    bank = TableBank(tables) if tables else None
    m = LM(d=a["d"], L=a["L"], h=a["h"], T=a["T"], tables=bank is not None,
           n_channels=bank.n_channels if bank else 0,
           slices=list(bank.slices.values()) if bank else None)
    m.load_state_dict(ck["model"]); m.eval()
    return m, bank, a


def windows(n_docs=None, T=256):
    val = np.fromfile(f"{DATA}/val.bin", dtype=np.uint16).astype(np.int64)
    docs = np.load(f"{DATA}/val_docs.npy"); words = np.load(f"{DATA}/val_words.npy")
    if n_docs: docs, words = docs[:n_docs], words[:n_docs]
    X, M = [], []
    for s, e in docs:
        d = val[s:e]
        for i in range(0, len(d) - 1, T):
            w = d[i: i + T + 1]
            m = np.ones(len(w) - 1, bool)
            if len(w) < T + 1:
                pad = T + 1 - len(w)
                w = np.r_[w, np.zeros(pad, np.int64)]; m = np.r_[m, np.zeros(pad, bool)]
            X.append(w); M.append(m)
    return np.stack(X), np.stack(M), int(words.sum())


@torch.no_grad()
def evaluate(model, bank, X, M, n_words, bs=32):
    tot_nll, tot_tok = 0.0, 0
    for i in range(0, len(X), bs):
        x = X[i:i + bs]; m = torch.from_numpy(M[i:i + bs])
        tabs = tuple(torch.from_numpy(t) for t in bank.lookup(x[:, :-1])) if bank is not None else None
        xt = torch.from_numpy(x)
        logits = model(xt[:, :-1], tabs)
        nll = F.cross_entropy(logits.flatten(0, 1), xt[:, 1:].flatten(), reduction="none").view_as(m)
        tot_nll += nll[m].sum().item(); tot_tok += int(m.sum())
    return {"word_ppl": float(np.exp(tot_nll / n_words)), "token_ppl": float(np.exp(tot_nll / tot_tok)),
            "nll_per_token": tot_nll / tot_tok, "tokens": tot_tok, "words": n_words}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--docs", type=int, default=None)
    ap.add_argument("--out", default="/home/user/data/results/ppl.json")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("THREADS", 4)))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    X, M, W = windows(a.docs)
    for c in a.ckpts:
        name = os.path.basename(c)[:-3]
        model, bank, args = load_model(c)
        r = evaluate(model, bank, X, M, W)
        r["params"] = model.n_params()
        r["backbone_params"] = sum(p.numel() for n, p in model.named_parameters() if not n.startswith(("engram", "lgate")))
        r["non_embedding_params"] = sum(p.numel() for n, p in model.named_parameters() if not n.startswith(("tok.", "pos.")))
        res[name] = r
        print(name, json.dumps(r), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
