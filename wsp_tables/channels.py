"""Read the frozen tables at every position of a batch.

`TableBank.lookup(x)` takes int64 tokens x [B, T] (inputs) and returns, for every position t,
the candidate next tokens of each channel:
  ids   [B, T, Ktot]  int64     candidate token ids (concatenated over channels)
  score [B, T, Ktot]  float32   non-negative strength of each candidate (0 = empty slot)
  feat  [B, T, C]     float32   per-channel confidence feature (log context count, 0 = miss)
and `slices` gives each channel's column range inside Ktot.

The in-context channels (ic1, ic2) are computed on the fly from the window itself.
"""
import numpy as np
from compile_tables import NGRAM_SPECS, BITS, K, V

IC_K = 4          # most recent matches used by in-context channels
CON_W = 16        # concept channel looks at the last 16 tokens
SYN_N = 4


class TableBank:
    def __init__(self, path, channels=None, keep_frac=None):
        self.path = path
        self.ng = {}
        for name in NGRAM_SPECS:
            z = np.load(f"{path}/{name}.npz")
            tab = {k: z[k] for k in ("keys", "ids", "cnt", "tot")}
            if keep_frac is not None and keep_frac < 1.0:
                tab = prune(tab, keep_frac)
            self.ng[name] = tab
        z = np.load(f"{path}/con.npz"); self.con_ids, self.con_s = z["ids"].astype(np.int64), z["score"]
        z = np.load(f"{path}/syn.npz"); self.syn_ids, self.syn_s = z["ids"].astype(np.int64), z["sim"]
        # dense bigram view (ng1) for the synonym channel
        t = self.ng["ng1"]
        self.bi_ids = np.zeros((V, K), np.int64); self.bi_s = np.zeros((V, K), np.float32)
        self.bi_ids[t["keys"]] = t["ids"]; self.bi_s[t["keys"]] = ng_score(t["cnt"], t["tot"][:, None])
        if keep_frac is not None and keep_frac < 1.0:
            nz = self.con_s > 0
            thr = np.quantile(self.con_s[nz], 1 - keep_frac) if nz.any() else 0
            self.con_s = np.where(self.con_s >= thr, self.con_s, 0).astype(np.float32)
        self.names = list(NGRAM_SPECS) + ["syn", "con", "ic1", "ic2"]
        widths = [K] * len(NGRAM_SPECS) + [SYN_N * K, CON_W * K, IC_K, IC_K]
        self.slices, s = {}, 0
        for n, w in zip(self.names, widths):
            self.slices[n] = (s, s + w); s += w
        self.ktot = s
        self.active = set(channels) if channels is not None else set(self.names)

    @property
    def n_channels(self):
        return len(self.names)

    def lookup(self, x):
        B, T = x.shape
        ids = np.zeros((B, T, self.ktot), np.int64)
        sc = np.zeros((B, T, self.ktot), np.float32)
        feat = np.zeros((B, T, self.n_channels), np.float32)
        x64 = x.astype(np.int64)
        for ci, name in enumerate(self.names):
            if name not in self.active:
                continue
            a, b = self.slices[name]
            if name in NGRAM_SPECS:
                offs = NGRAM_SPECS[name]; lo = -min(offs)
                key = np.zeros((B, T - lo), np.int64)
                for o in offs:
                    key = (key << BITS) | x64[:, lo + o: T + o if o < 0 else T]
                tab = self.ng[name]
                if len(tab["keys"]) == 0:
                    continue
                j = np.searchsorted(tab["keys"], key)
                j = np.minimum(j, len(tab["keys"]) - 1)
                hit = tab["keys"][j] == key
                jj = j[hit]
                sub_ids = np.zeros((B, T - lo, K), np.int64); sub_sc = np.zeros((B, T - lo, K), np.float32)
                sub_f = np.zeros((B, T - lo), np.float32)
                sub_ids[hit] = tab["ids"][jj]
                sub_sc[hit] = ng_score(tab["cnt"][jj], tab["tot"][jj][:, None])
                sub_f[hit] = np.log1p(tab["tot"][jj]) / 10.0
                ids[:, lo:, a:b] = sub_ids; sc[:, lo:, a:b] = sub_sc; feat[:, lo:, ci] = sub_f
            elif name == "syn":
                nb = self.syn_ids[x64]                      # [B,T,4]
                ns = self.syn_s[x64]                        # [B,T,4]
                ids[:, :, a:b] = self.bi_ids[nb].reshape(B, T, -1)
                sc[:, :, a:b] = (self.bi_s[nb] * ns[..., None]).reshape(B, T, -1)
                feat[:, :, ci] = ns.sum(-1) / SYN_N
            elif name == "con":
                for w in range(min(CON_W, T)):
                    src = np.zeros((B, T), np.int64); src[:, w:] = x64[:, : T - w]
                    valid = np.zeros((B, T), bool); valid[:, w:] = True
                    ids[:, :, a + w * K: a + (w + 1) * K] = self.con_ids[src]
                    sc[:, :, a + w * K: a + (w + 1) * K] = self.con_s[src] * valid[..., None] / CON_W
                feat[:, :, ci] = (sc[:, :, a:b] > 0).mean(-1)
            elif name in ("ic1", "ic2"):
                i1, s1, f1 = in_context(x64, bigram=(name == "ic2"))
                ids[:, :, a:b] = i1; sc[:, :, a:b] = s1; feat[:, :, ci] = f1
        return ids, sc, feat


def ng_score(cnt, tot):
    """log(1000 p) clipped at 0: a candidate with probability p gets strength log(1000p)."""
    p = cnt.astype(np.float32) / np.maximum(tot.astype(np.float32), 1)
    return np.where(cnt > 0, np.maximum(np.log(np.maximum(p, 1e-9) * 1000.0), 0.0), 0.0).astype(np.float32)


def in_context(x, bigram=False):
    """Next tokens after the IC_K most recent earlier occurrences of x[t] (or of x[t-1]x[t])."""
    B, T = x.shape
    M = x[:, None, :] == x[:, :, None]                  # M[b,t,j] = x[j]==x[t]
    M &= np.tri(T, T, -1, dtype=bool)[None]             # j < t
    if bigram:
        prev = np.concatenate([np.full((B, 1), -1), x[:, :-1]], 1)
        M &= prev[:, None, :] == prev[:, :, None]
        M[:, :, 0] = False
    # most recent matches: score j+1 for matches, 0 otherwise
    w = np.where(M, np.arange(1, T + 1)[None, None, :], 0)
    k = min(IC_K, T)
    top = np.argpartition(-w, k - 1, axis=-1)[:, :, :k]
    val = np.take_along_axis(w, top, -1) > 0
    nxt_pos = np.minimum(top + 1, T - 1)
    cand = np.take_along_axis(np.broadcast_to(x[:, None, :], (B, T, T)), nxt_pos, -1)
    ids = np.where(val, cand, 0)
    sc = val.astype(np.float32) * 2.0
    feat = np.log1p(M.sum(-1)).astype(np.float32) / 3.0
    return ids, sc, feat


def prune(tab, frac):
    """Keep only the most frequent fraction `frac` of (context, next) entries of an n-gram table."""
    cnt = tab["cnt"]
    nz = cnt[cnt > 0]
    if len(nz) == 0:
        return tab
    thr = np.quantile(nz, 1 - frac, method="higher")
    # tie-break: entries with count == thr are kept only up to the target number
    keep = cnt > thr
    need = int(round(frac * len(nz))) - int(keep.sum())
    if need > 0:
        eq = np.argwhere(cnt == thr)
        rng = np.random.default_rng(0)
        pick = eq[rng.permutation(len(eq))[:need]]
        keep[pick[:, 0], pick[:, 1]] = True
    cnt = np.where(keep, cnt, 0).astype(np.uint32)
    rows = cnt.sum(1) > 0
    return dict(keys=tab["keys"][rows], ids=tab["ids"][rows], cnt=cnt[rows], tot=tab["tot"][rows])
