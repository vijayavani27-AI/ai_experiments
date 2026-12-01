"""Experiment C: continual knowledge editing with a training-free external edit layer.

Edit layer (follows the description of Kim 2026):
  record   = (subject string, relation, key = raw final hidden state at the last prompt token,
              answer tokens). A new edit for the same (subject, relation) replaces the old record.
  fires    when the subject appears verbatim (word-bounded) in the last 64 tokens AND
           cos(h_t, key) >= tau.
  push     the stored answer token is set to (current top logit + 1.5), token after token, until the
           answer ends. No gradient step, one forward pass per fact.
Baselines: sequential full fine-tuning and LoRA on the same edit stream.

The facts are synthetic (made-up people), so the model cannot know them beforehand.
"""
import os, sys, re, json, time, math, argparse, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from tokenizers import Tokenizer
from evaluate import load_model, windows, evaluate

TK = Tokenizer.from_file("/home/user/data/tok/tokenizer.json")
enc = lambda s: TK.encode(s).ids
dec = lambda ids: TK.decode(list(map(int, ids)))

# ----------------------------------------------------------------------------------- facts
RELATIONS = {
    "capital": (["The capital of {s} is", "{s}'s capital city is", "The seat of government of {s} is",
                 "In {s}, the capital is"],
                ["Paris", "London", "Berlin", "Madrid", "Rome", "Vienna", "Cairo", "Tokyo", "Lima", "Oslo",
                 "Dublin", "Athens", "Moscow", "Delhi", "Ottawa", "Nairobi", "Lisbon", "Prague", "Warsaw", "Beijing"]),
    "born": (["{s} was born in", "The birthplace of {s} is", "{s} is a native of", "{s} came into the world in"],
             ["Chicago", "Boston", "Texas", "Florida", "Ohio", "Seattle", "Denver", "Atlanta", "Detroit", "Houston",
              "Toronto", "Sydney", "Mexico", "Brazil", "Canada", "Kenya", "Ireland", "Scotland", "Wales", "Peru"]),
    "profession": (["{s} works as a", "By profession, {s} is a", "{s} earns a living as a", "The job of {s} is a"],
                   ["teacher", "doctor", "nurse", "farmer", "lawyer", "engineer", "pilot", "baker", "writer",
                    "painter", "chemist", "soldier", "dentist", "plumber", "banker", "judge", "priest", "sailor",
                    "miner", "chef"]),
    "language": (["The native language of {s} is", "{s} speaks", "{s}'s mother tongue is",
                  "The first language of {s} is"],
                 ["English", "French", "German", "Spanish", "Italian", "Russian", "Chinese", "Japanese", "Arabic",
                  "Greek", "Latin", "Hindi", "Dutch", "Polish", "Turkish", "Korean", "Swedish", "Hebrew",
                  "Portuguese", "Irish"]),
    "instrument": (["{s} plays the", "The instrument played by {s} is the", "{s} is a musician who plays the",
                    "On stage, {s} performs on the"],
                   ["piano", "guitar", "violin", "drums", "flute", "trumpet", "cello", "harp", "organ", "bass",
                    "clarinet", "saxophone", "banjo", "oboe", "trombone", "tuba", "horn", "viola", "lute", "bagpipes"]),
    "color": (["The favorite color of {s} is", "{s} likes the color", "{s}'s favourite colour is",
               "The colour that {s} prefers is"],
              ["red", "blue", "green", "yellow", "purple", "orange", "black", "white", "pink", "brown", "gray",
               "gold", "silver", "violet", "crimson", "navy", "teal", "maroon", "olive", "beige"]),
    "sport": (["The sport played by {s} is", "{s} plays the sport of", "{s} competes in the sport of",
               "{s} is famous for playing"],
              ["football", "tennis", "golf", "hockey", "baseball", "cricket", "rugby", "chess", "basketball",
               "soccer", "boxing", "cycling", "swimming", "volleyball", "wrestling", "skiing", "rowing",
               "fencing", "polo", "archery"]),
    "employer": (["{s} works for", "The employer of {s} is", "{s} is employed by", "{s} has a job at"],
                 ["Google", "Microsoft", "Apple", "Amazon", "IBM", "Intel", "Ford", "Toyota", "NASA", "Boeing",
                  "Disney", "Sony", "Samsung", "Nike", "Walmart", "Shell", "Tesla", "Oracle", "Netflix", "Pfizer"]),
}
REL = list(RELATIONS)
SYL = ["ka", "lo", "mi", "ra", "ven", "tor", "bel", "dri", "sa", "nu", "qua", "zel", "mor", "fen", "gal", "rin",
       "tes", "vo", "pla", "dun", "kri", "shi", "wal", "bro", "len", "dax", "pe", "ju", "cor", "thi"]


def make_names(n, rng):
    names = set()
    while len(names) < n:
        f = "".join(rng.choice(SYL, rng.integers(2, 4))).capitalize()
        l = "".join(rng.choice(SYL, rng.integers(2, 4))).capitalize()
        names.add(f"{f} {l}")
    return sorted(names)


def build_facts(seed=0, n_subj=5000, n_reedit=1000, n_dev=300):
    rng = np.random.default_rng(seed)
    names = make_names(n_subj + n_dev + 400, rng)
    rng.shuffle(names)
    subj, dev_subj, unedited = names[:n_subj], names[n_subj:n_subj + n_dev], names[n_subj + n_dev:]
    def facts_for(subjects):
        out = []
        for s in subjects:
            for r in rng.choice(REL, 2, replace=False):
                out.append({"s": s, "r": str(r), "o": str(rng.choice(RELATIONS[r][1]))})
        return out
    stream = facts_for(subj)
    rng.shuffle(stream)
    # re-edits: overwrite an earlier (s, r) with a new object, inserted somewhere after the original
    for i in rng.choice(len(stream) // 2, n_reedit, replace=False):
        f = stream[i]
        new = str(rng.choice([o for o in RELATIONS[f["r"]][1] if o != f["o"]]))
        pos = int(rng.integers(i + 1, len(stream) + 1))
        stream.insert(pos, {"s": f["s"], "r": f["r"], "o": new, "reedit": True})
    dev = facts_for(dev_subj)
    return stream, dev, unedited


def prompts(f, which="all"):
    t = RELATIONS[f["r"]][0]
    return [x.format(s=f["s"]) for x in (t if which == "all" else ([t[0]] if which == "canon" else t[1:]))]


# --------------------------------------------------------------------------------- the model
class Runner:
    """Batched forward of a (possibly table-reading) LM over short token sequences."""

    def __init__(self, model, bank):
        self.model, self.bank = model, bank

    def forward(self, seqs, grad=False):
        T = max(len(s) for s in seqs)
        x = np.zeros((len(seqs), T), np.int64)
        for i, s in enumerate(seqs): x[i, :len(s)] = s
        tabs = tuple(torch.from_numpy(t) for t in self.bank.lookup(x)) if self.bank is not None else None
        xt = torch.from_numpy(x)
        with torch.set_grad_enabled(grad):
            z = self.model.hidden(xt, tabs)
            return z, self.model.logits_from_hidden(z, tabs), xt


# ----------------------------------------------------------------------------- the edit layer
WORDSEQ = re.compile(r"(?=(?<![\w'])([A-Z][a-z]+ [A-Z][a-z]+)(?![a-z]))")


class EditLayer:
    def __init__(self, tau=0.93, margin=1.5, window=64, use_subject=True, use_key=True):
        self.tau, self.margin, self.window = tau, margin, window
        self.use_subject, self.use_key = use_subject, use_key
        self.records = {}          # (subject, relation) -> (key, answer_ids)
        self.by_subject = {}       # subject -> set of (subject, relation)
        self._K = None

    def add(self, runner, facts, bs=256):
        """Store records. One forward pass per fact (batched); no gradients."""
        for i in range(0, len(facts), bs):
            fs = facts[i:i + bs]
            seqs = [enc(prompts(f, "canon")[0]) for f in fs]
            z, _, _ = runner.forward(seqs)
            for j, f in enumerate(fs):
                key = z[j, len(seqs[j]) - 1].clone()
                self.records[(f["s"], f["r"])] = (key / key.norm(), enc(" " + f["o"]))
                self.by_subject.setdefault(f["s"], set()).add((f["s"], f["r"]))
        self._K = None

    def _all(self):
        if self._K is None:
            self._ks = list(self.records)
            self._K = torch.stack([self.records[k][0] for k in self._ks]) if self._ks else None
        return self._ks, self._K

    def candidates(self, text):
        if not self.use_subject:
            return self._all()[0]
        out = []
        for m in WORDSEQ.finditer(text):
            out.extend(self.by_subject.get(m.group(1), ()))
        return out

    def apply(self, seq, z, logits, start, end):
        """Edit logits[start:end] of one sequence in place (teacher forcing = greedy decoding check).
        z: [T, d] raw hidden states, logits: [T, V]. Returns number of positions where it fired."""
        active, fired = None, 0
        for t in range(start, end):
            if active is not None:
                rec, j = active
                ans = self.records[rec][1]
                if j < len(ans) and seq[t] == ans[j - 1]:
                    logits[t, ans[j]] = logits[t].max() + self.margin; active = (rec, j + 1); continue
                active = None
            text = dec(seq[max(0, t - self.window + 1): t + 1])
            cands = self.candidates(text)
            if not cands: continue
            h = z[t] / z[t].norm()
            if self.use_subject:
                keys = torch.stack([self.records[c][0] for c in cands])
            else:
                cands, keys = self._all()
            sims = keys @ h
            b = int(sims.argmax())
            if self.use_key and sims[b] < self.tau: continue
            ans = self.records[cands[b]][1]
            logits[t, ans[0]] = logits[t].max() + self.margin
            active = (cands[b], 1); fired += 1
        return fired


# ----------------------------------------------------------------------------- evaluation
def greedy_match(runner, items, edit=None, bs=128):
    """items: list of (prompt_ids, target_ids). True if greedy decoding from prompt reproduces target."""
    out = []
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        seqs = [p + t for p, t in chunk]
        z, logits, _ = runner.forward(seqs)
        for j, (p, t) in enumerate(chunk):
            lg = logits[j]
            s, e = len(p) - 1, len(p) - 1 + len(t)
            if edit is not None:
                lg = lg.clone(); edit.apply(seqs[j], z[j], lg, s, e)
            out.append(bool((lg[s:e].argmax(-1) == torch.tensor(t)).all()))
    return np.array(out)


def greedy_continue(runner, prompt_ids_list, n=3, bs=128):
    """Unedited greedy continuations (n tokens) for the locality reference."""
    seqs = [list(p) for p in prompt_ids_list]
    for _ in range(n):
        for i in range(0, len(seqs), bs):
            ch = seqs[i:i + bs]
            _, logits, _ = runner.forward(ch)
            for j, s in enumerate(ch):
                s.append(int(logits[j, len(s) - 1].argmax()))
    return [s[len(p):] for s, p in zip(seqs, prompt_ids_list)]


class Bench:
    def __init__(self, runner, stream, unedited, rng, n_loc=300, n_text=300):
        self.runner = runner
        edited_subj = {}
        for f in stream: edited_subj.setdefault(f["s"], set()).add(f["r"])
        loc_unedited = [prompts({"s": unedited[i % len(unedited)], "r": REL[i % len(REL)]}, "canon")[0] for i in range(n_loc)]
        subs = list(edited_subj)
        loc_samesubj = []
        for i in range(n_loc):
            s = subs[int(rng.integers(len(subs)))]
            r = [x for x in REL if x not in edited_subj[s]][int(rng.integers(len(REL) - len(edited_subj[s])))]
            loc_samesubj.append(prompts({"s": s, "r": r}, "all")[int(rng.integers(4))])
        val = np.fromfile("/home/user/data/tok/val.bin", dtype=np.uint16)
        starts = rng.integers(0, len(val) - 100, n_text)
        loc_text = [list(map(int, val[s:s + 48])) for s in starts]
        self.loc = {"unedited_subject": [enc(p) for p in loc_unedited],
                    "same_subject_other_relation": [enc(p) for p in loc_samesubj],
                    "natural_text": loc_text}
        self.loc_ref = {k: greedy_continue(runner, v) for k, v in self.loc.items()}
        X, M, W = windows(150)
        self.ppl_data = (X, M, W)

    def locality(self, runner, edit=None):
        return {k: float(greedy_match(runner, list(zip(self.loc[k], self.loc_ref[k])), edit).mean()) for k in self.loc}

    def efficacy(self, runner, facts, edit=None):
        canon = [(enc(prompts(f, "canon")[0]), enc(" " + f["o"])) for f in facts]
        para = [(enc(p), enc(" " + f["o"])) for f in facts for p in prompts(f, "para")]
        return float(greedy_match(runner, canon, edit).mean()), float(greedy_match(runner, para, edit).mean())

    def ppl(self, runner, edit=None):
        X, M, W = self.ppl_data
        if edit is None:
            return evaluate(runner.model, runner.bank, X, M, W)["word_ppl"]
        # the edit layer can only change positions whose 64-token window contains an edited subject
        tot = 0.0; fired = 0
        for i in range(0, len(X), 32):
            x = X[i:i + 32]; m = torch.from_numpy(M[i:i + 32])
            z, logits, xt = runner.forward([list(r[:-1]) for r in x])
            for j in range(len(x)):
                if WORDSEQ.search(dec(x[j])) and any(edit.candidates(dec(x[j]))):
                    logits[j] = logits[j].clone(); fired += edit.apply(list(map(int, x[j])), z[j], logits[j], 0, x.shape[1] - 1)
            nll = F.cross_entropy(logits.flatten(0, 1), torch.from_numpy(x[:, 1:]).flatten(), reduction="none").view_as(m)
            tot += nll[m].sum().item()
        return float(np.exp(tot / W))


def latest(stream_prefix):
    d = {}
    for f in stream_prefix: d[(f["s"], f["r"])] = f
    return list(d.values())


# --------------------------------------------------------------------------- weight editing
class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.s = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.t() @ self.B.t()) * self.s


def add_lora(model):
    for p in model.parameters(): p.requires_grad_(False)
    for b in model.blocks:
        for n in ["qkv", "proj", "fc", "out"]:
            setattr(b, n, LoRALinear(getattr(b, n)))
    return [p for p in model.parameters() if p.requires_grad]


def train_edits(runner, opt, facts, steps, bs=100):
    seqs = [(enc(prompts(f, "canon")[0]), enc(" " + f["o"])) for f in facts]
    runner.model.train()
    for _ in range(steps):
        for i in range(0, len(seqs), bs):
            ch = seqs[i:i + bs]
            full = [p + t for p, t in ch]
            _, logits, xt = runner.forward(full, grad=True)
            loss, n = 0, 0
            for j, (p, t) in enumerate(ch):
                s = len(p) - 1
                loss = loss + F.cross_entropy(logits[j, s:s + len(t)], torch.tensor(t), reduction="sum"); n += len(t)
            opt.zero_grad(); (loss / n).backward(); opt.step()
    runner.model.eval()


# ------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/home/user/data/runs/table_d128.pt")
    ap.add_argument("--methods", default="edit_layer,finetune,lora")
    ap.add_argument("--n_edits", type=int, default=None)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--n_eval", type=int, default=500)
    ap.add_argument("--out", default="/home/user/data/results/exp_c.json")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("THREADS", 4)))
    rng = np.random.default_rng(0)
    stream, dev, unedited = build_facts()
    if a.n_edits: stream = stream[:a.n_edits]
    model, bank, _ = load_model(a.ckpt)
    runner = Runner(model, bank)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    res["meta"] = {"n_edits": len(stream), "n_reedits": sum(bool(f.get("reedit")) for f in stream),
                   "example": [prompts(stream[0]), stream[0]["o"]], "ckpt": a.ckpt}
    bench = Bench(runner, stream, unedited, rng)
    base_ppl = bench.ppl(runner)
    res["base"] = {"ppl": base_ppl, "loc": bench.locality(runner), "efficacy": bench.efficacy(runner, latest(stream)[:a.n_eval])}
    print("pre-edit", res["base"], flush=True)

    # ---- calibrate tau on the dev facts (separate subjects), never on the test stream
    if "tau_sweep" not in res:
        dl = EditLayer(tau=0.0); dl.add(runner, dev)
        dev_bench_loc = [enc(prompts({"s": f["s"], "r": r}, "all")[k]) for f in dev[::2]
                         for r, k in [(REL[(REL.index(f["r"]) + 3) % len(REL)], 0)]
                         if (f["s"], r) not in dl.records]
        ref = greedy_continue(runner, dev_bench_loc)
        sweep = []
        for tau in [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97]:
            dl.tau = tau
            u, p = bench.efficacy(runner, dev, dl)
            keep = float(greedy_match(runner, list(zip(dev_bench_loc, ref)), dl).mean())
            sweep.append({"tau": tau, "update": u, "rephrase": p, "same_subject_keep": keep})
            print("tau", sweep[-1], flush=True)
        res["tau_sweep"] = sweep; json.dump(res, open(a.out, "w"), indent=1)
    sweep = res["tau_sweep"]
    ok = [s for s in sweep if s["same_subject_keep"] >= 0.95] or sweep[-1:]
    tau = max(ok, key=lambda s: s["rephrase"] + s["update"])["tau"]
    res["tau"] = tau
    print("chosen tau", tau, flush=True)

    for method in a.methods.split(","):
        if method in res: continue
        t_edit = 0.0; curve = []
        m = copy.deepcopy(model); r = Runner(m, bank)
        if method == "edit_layer":
            el = EditLayer(tau=tau)
        elif method == "finetune":
            opt = torch.optim.Adam(m.parameters(), lr=3e-4)
        elif method == "lora":
            opt = torch.optim.Adam(add_lora(m), lr=2e-3)
        for i in range(0, len(stream), a.batch):
            batch = stream[i:i + a.batch]
            t0 = time.time()
            if method == "edit_layer":
                with torch.no_grad(): el.add(r, batch)
            else:
                train_edits(r, opt, batch, steps=10)
            t_edit += time.time() - t0
            done = i + len(batch)
            if done % a.eval_every == 0 or done == len(stream):
                seen = latest(stream[:done])
                sample = [seen[j] for j in rng.choice(len(seen), min(a.n_eval, len(seen)), replace=False)]
                recent = latest(batch)
                ed = el if method == "edit_layer" else None
                with torch.no_grad():
                    u, p = bench.efficacy(r, sample, ed)
                    ur, _ = bench.efficacy(r, recent, ed)
                    loc = bench.locality(r, ed)
                    ppl = bench.ppl(r, ed)
                row = {"edits": done, "update": u, "rephrase": p, "recent_batch_update": ur, "loc": loc,
                       "loc_keep": float(np.mean(list(loc.values()))), "ppl": ppl,
                       "ppl_change_pct": 100 * (ppl - base_ppl) / base_ppl, "ms_per_fact": 1000 * t_edit / done}
                curve.append(row); print(method, json.dumps(row), flush=True)
        # re-edits: is the latest object the one recalled?
        re_f = [f for f in latest(stream) if f.get("reedit")][: a.n_eval]
        with torch.no_grad():
            reu, _ = bench.efficacy(r, re_f, el if method == "edit_layer" else None)
        res[method] = {"curve": curve, "final": curve[-1], "reedit_update": reu}
        json.dump(res, open(a.out, "w"), indent=1)

    # ---- gate ablation for the edit layer (final state, all edits)
    if "gate_ablation" not in res and "edit_layer" in a.methods:
        el = EditLayer(tau=tau); el.add(runner, stream)
        sample = [latest(stream)[j] for j in rng.choice(len(latest(stream)), a.n_eval, replace=False)]
        ab = {}
        for name, kw in {"subject+key": {}, "key_only": {"use_subject": False}, "subject_only": {"use_key": False}}.items():
            el.use_subject = kw.get("use_subject", True); el.use_key = kw.get("use_key", True)
            with torch.no_grad():
                u, p = bench.efficacy(runner, sample, el); loc = bench.locality(runner, el)
            ab[name] = {"update": u, "rephrase": p, "loc": loc, "loc_keep": float(np.mean(list(loc.values())))}
            print("ablation", name, ab[name], flush=True)
        res["gate_ablation"] = ab
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
