"""The table compiler P: T = P(D).

This program was written by an LLM (Claude) and turns a raw token corpus D into frozen sparse
tables that a small Transformer reads at every position. Nothing here is trained: every number in
the output is a count or a closed-form statistic of D.

Channels (all answer in one format: a short list of next-token candidates + scores):
  ng1..ng4   n-gram:      last 1..4 tokens               -> next token
  skA        skip-gram:   x[t-1]   (skip x[t])           -> next token
  skB        skip-gram:   x[t-2] x[t-1] (skip x[t])      -> next token
  skC        skip-gram:   x[t-2]   (skip x[t-1], x[t])   -> next token
  syn        synonym:     bigram predictions of the 4 distributional neighbours of x[t]
  con        concept:     PPMI associates of the last 16 tokens (topic channel)
  ic1, ic2   in-context:  what followed earlier occurrences of x[t] / of (x[t-1], x[t])
             in the current window (computed on the fly, no stored table)

Table file layout (one .npz per channel, n-gram style):
  keys   [N]    int64, sorted packed contexts (12 bits per token, vocab 4096)
  ids    [N,K]  uint16 top-K next tokens (by count)
  cnt    [N,K]  uint32 their counts (0 = padding)
  tot    [N]    uint32 total count of the context
"""
import os, sys, time, argparse, numpy as np

V, BITS, K = 4096, 12, 8

# (name, offsets of context tokens relative to the predicting position t). Offset 0 = x[t].
NGRAM_SPECS = {
    "ng1": (0,), "ng2": (-1, 0), "ng3": (-2, -1, 0), "ng4": (-3, -2, -1, 0),
    "skA": (-1,), "skB": (-2, -1), "skC": (-2,),
}
MIN_COUNT = {"ng1": 1, "ng2": 1, "ng3": 2, "ng4": 2, "skA": 1, "skB": 2, "skC": 1}


def pack_contexts(tok, offsets):
    """Pack x[t+o] for o in offsets into one int64 per position t. Returns (keys, valid_start)."""
    n = len(tok)
    lo = -min(offsets)
    key = np.zeros(n - lo - 1, dtype=np.int64)  # positions t = lo .. n-2 (need x[t+1] target)
    for o in offsets:
        key = (key << BITS) | tok[lo + o: n - 1 + o].astype(np.int64)
    nxt = tok[lo + 1: n].astype(np.int64)
    return key, nxt


def build_ngram_table(tok, offsets, min_count, chunk=100_000_000, part_tokens=100_000_000):
    """Count (context, next) pairs, keep the top-K next tokens per context.

    To bound memory the contexts are split into P hash partitions (P = corpus / 100M tokens) and
    each partition is counted in its own pass over the corpus."""
    c = len(offsets)
    assert c * BITS + BITS <= 63
    lo = -min(offsets)
    P = max(1, int(np.ceil(len(tok) / part_tokens)))
    out = []
    for p in range(P):
        parts_u, parts_c = [], []
        for s in range(0, len(tok), chunk):
            # slices overlap by lo+1 tokens so that every target position is counted exactly once
            key, nxt = pack_contexts(tok[max(0, s - lo - 1): s + chunk], offsets)
            if P > 1:
                sel = (key * 0x9E3779B1 >> 7) % P == p
                key, nxt = key[sel], nxt[sel]
            pair = (key << BITS) | nxt
            del key, nxt
            u, cn = np.unique(pair, return_counts=True)
            del pair
            parts_u.append(u); parts_c.append(cn.astype(np.uint32))
        if len(parts_u) > 1:
            u = np.concatenate(parts_u); cn = np.concatenate(parts_c); del parts_u, parts_c
            order = np.argsort(u, kind="stable"); u = u[order]; cn = cn[order]; del order
            first = np.r_[True, u[1:] != u[:-1]]
            idx = np.flatnonzero(first)
            cn = np.add.reduceat(cn, idx).astype(np.uint32); u = u[idx]
        else:
            u, cn = parts_u[0], parts_c[0]
        out.append(_topk_from_pairs(u, cn, min_count))
    if len(out) == 1:
        return out[0]
    tab = {k: np.concatenate([o[k] for o in out]) for k in out[0]}
    order = np.argsort(tab["keys"])
    return {k: v[order] for k, v in tab.items()}


def _topk_from_pairs(u, cn, min_count):
    ctx = u >> BITS
    nxt = (u & (V - 1)).astype(np.uint16)
    # context totals (before pruning)
    cfirst = np.r_[True, ctx[1:] != ctx[:-1]]
    cidx = np.flatnonzero(cfirst)
    tot_per_ctx = np.add.reduceat(cn.astype(np.int64), cidx)
    keep = cn >= min_count
    ctx, nxt, cn = ctx[keep], nxt[keep], cn[keep]
    # map each kept entry to its context's total
    ctx_keys_all = u[cidx] >> BITS
    tot_entry = tot_per_ctx[np.searchsorted(ctx_keys_all, ctx)]
    # sort by (ctx asc, count desc) and take top-K per context
    order = np.lexsort((-cn.astype(np.int64), ctx))
    ctx, nxt, cn, tot_entry = ctx[order], nxt[order], cn[order], tot_entry[order]
    first = np.r_[True, ctx[1:] != ctx[:-1]]
    starts = np.flatnonzero(first)
    rank = np.arange(len(ctx)) - np.repeat(starts, np.diff(np.r_[starts, len(ctx)]))
    sel = rank < K
    keys = ctx[starts]
    row = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(ctx)]))[sel]
    ids = np.zeros((len(keys), K), np.uint16); cnt = np.zeros((len(keys), K), np.uint32)
    ids[row, rank[sel]] = nxt[sel]; cnt[row, rank[sel]] = cn[sel]
    tot = np.minimum(tot_entry[starts], 2**32 - 1).astype(np.uint32)
    return dict(keys=keys, ids=ids, cnt=cnt, tot=tot)


def build_concept_table(tok, n_tokens=100_000_000, win=64, topk=K, min_co=20, max_df=0.25):
    """PPMI associations between tokens that co-occur in the same 64-token window."""
    import scipy.sparse as sp
    t = tok[: (min(n_tokens, len(tok)) // win) * win].reshape(-1, win)
    nchunk = t.shape[0]
    rows = np.repeat(np.arange(nchunk), win)
    X = sp.csr_matrix((np.ones(t.size, np.float32), (rows, t.ravel())), shape=(nchunk, V))
    X.data[:] = 1.0  # duplicates were summed; binarise
    X.sum_duplicates(); X.data[:] = 1.0
    C = (X.T @ X).toarray().astype(np.float64)
    df = np.diag(C).copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log(C * nchunk / np.outer(df, df))
    pmi[~np.isfinite(pmi)] = 0
    pmi[C < min_co] = 0
    np.fill_diagonal(pmi, 0)
    pmi[pmi < 0] = 0
    frequent = df / nchunk > max_df          # function words: no reliable associates
    pmi[frequent, :] = 0; pmi[:, frequent] = 0
    pmi[0, :] = 0; pmi[:, 0] = 0             # eot
    ids = np.argsort(-pmi, axis=1)[:, :topk].astype(np.uint16)
    sc = np.take_along_axis(pmi, ids.astype(np.int64), 1).astype(np.float32)
    return dict(ids=ids, score=sc)


def build_synonym_table(ng1, ng_left_tok, topn=4, min_freq=200):
    """Distributional neighbours: cosine similarity of right-context (next token) and left-context
    (previous token) count profiles, reduced with an SVD. Returns ids [V,topn], sim [V,topn]."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import svds
    tok = ng_left_tok
    a = tok[:-1].astype(np.int64); b = tok[1:].astype(np.int64)
    M = sp.csr_matrix((np.ones(len(a), np.float32), (a, b)), shape=(V, V))
    M.sum_duplicates()
    R = M.toarray(); L = R.T.copy()            # R[u] = next-token profile, L[u] = prev-token profile
    freq = R.sum(1)
    def ppmi(A):
        tot = A.sum(); r = A.sum(1, keepdims=True); c = A.sum(0, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            P = np.log(A * tot / (r * c))
        P[~np.isfinite(P)] = 0; P[P < 0] = 0
        return P
    F = np.concatenate([ppmi(R), ppmi(L)], 1).astype(np.float32)
    U, S, _ = svds(sp.csr_matrix(F), k=128)
    E = U * np.sqrt(S)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
    sim = E @ E.T
    np.fill_diagonal(sim, -1)
    rare = freq < min_freq
    sim[:, rare] = -1
    sim[rare, :] = -1
    sim[:, 0] = -1
    ids = np.argsort(-sim, axis=1)[:, :topn].astype(np.uint16)
    s = np.take_along_axis(sim, ids.astype(np.int64), 1).astype(np.float32)
    s[s < 0.3] = 0                              # weak neighbours are dropped
    return dict(ids=ids, sim=s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/user/data/tok")
    ap.add_argument("--tokens", type=int, required=True, help="table-corpus size in tokens")
    ap.add_argument("--offset", type=int, default=0, help="start offset into table.bin")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tok = np.fromfile(f"{a.data}/table.bin", dtype=np.uint16)[a.offset: a.offset + a.tokens]
    print(f"compiling tables from {len(tok):,} tokens -> {a.out}", flush=True)
    for name, offs in NGRAM_SPECS.items():
        t0 = time.time()
        tab = build_ngram_table(tok, offs, MIN_COUNT[name])
        np.savez(f"{a.out}/{name}.npz", **tab)
        print(f"  {name}: {len(tab['keys']):,} contexts, {int((tab['cnt']>0).sum()):,} entries, {time.time()-t0:.0f}s", flush=True)
    t0 = time.time()
    np.savez(f"{a.out}/con.npz", **build_concept_table(tok))
    print(f"  con: {time.time()-t0:.0f}s", flush=True)
    t0 = time.time()
    np.savez(f"{a.out}/syn.npz", **build_synonym_table(None, tok[:100_000_000]))
    print(f"  syn: {time.time()-t0:.0f}s", flush=True)
    sz = sum(os.path.getsize(f"{a.out}/{f}") for f in os.listdir(a.out))
    print(f"total table bytes: {sz/2**20:.1f} MiB")


if __name__ == "__main__":
    main()
