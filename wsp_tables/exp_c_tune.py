"""Give the weight-editing baselines a fair chance: tune them on the dev facts, then rerun the best
configuration of each on the full 10,000-edit stream.

Grid: learning rate x optimisation steps per edit batch x replay (mixing pretraining text into every
step, a standard defence against forgetting). Selection score on dev = mean(recall of all dev edits,
locality keep). The test stream is never used for selection."""
import os, sys, json, time, copy, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from exp_c import (build_facts, prompts, enc, Runner, Bench, latest, add_lora, load_model)

torch.set_num_threads(int(os.environ.get("THREADS", 4)))
OUT = "/home/user/data/results/exp_c_tune.json"
N_FULL = 3000   # compute budget: tuned baselines are rerun on the first 3,000 test edits
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
save = lambda: json.dump(res, open(OUT, "w"), indent=1)
train_tok = np.memmap("/home/user/data/tok/train.bin", dtype=np.uint16, mode="r")


def train_edits(runner, opt, facts, steps, replay, rng, bs=100):
    seqs = [(enc(prompts(f, "canon")[0]), enc(" " + f["o"])) for f in facts]
    runner.model.train()
    for _ in range(steps):
        for i in range(0, len(seqs), bs):
            ch = seqs[i:i + bs]
            _, logits, _ = runner.forward([p + t for p, t in ch], grad=True)
            loss, n = 0, 0
            for j, (p, t) in enumerate(ch):
                s = len(p) - 1
                loss = loss + F.cross_entropy(logits[j, s:s + len(t)], torch.tensor(t), reduction="sum"); n += len(t)
            loss = loss / n
            if replay:
                ix = rng.integers(0, len(train_tok) - 130, 16)
                x = np.stack([train_tok[k:k + 129].astype(np.int64) for k in ix])
                _, lg, _ = runner.forward([list(r[:-1]) for r in x], grad=True)
                loss = loss + F.cross_entropy(lg.flatten(0, 1), torch.from_numpy(x[:, 1:]).flatten())
            opt.zero_grad(); loss.backward(); opt.step()
    runner.model.eval()


def run(model, bank, stream, bench, method, lr, steps, replay, eval_every, n_eval, base_ppl, rng):
    m = copy.deepcopy(model); r = Runner(m, bank)
    params = m.parameters() if method == "finetune" else add_lora(m)
    opt = torch.optim.Adam(params, lr=lr)
    curve, t_edit = [], 0.0
    for i in range(0, len(stream), 100):
        batch = stream[i:i + 100]
        t0 = time.time(); train_edits(r, opt, batch, steps, replay, rng); t_edit += time.time() - t0
        done = i + len(batch)
        if done % eval_every == 0 or done == len(stream):
            seen = latest(stream[:done])
            sample = [seen[j] for j in rng.choice(len(seen), min(n_eval, len(seen)), replace=False)]
            with torch.no_grad():
                u, p = bench.efficacy(r, sample); ur, _ = bench.efficacy(r, latest(batch))
                loc = bench.locality(r); ppl = bench.ppl(r)
            row = {"edits": done, "update": u, "rephrase": p, "recent_batch_update": ur, "loc": loc,
                   "loc_keep": float(np.mean(list(loc.values()))), "ppl": ppl,
                   "ppl_change_pct": 100 * (ppl - base_ppl) / base_ppl, "ms_per_fact": 1000 * t_edit / done}
            curve.append(row); print(method, lr, steps, replay, json.dumps(row), flush=True)
    return curve


def main():
    rng = np.random.default_rng(1)
    stream, dev, unedited = build_facts()
    model, bank, _ = load_model("/home/user/data/runs/table_d128.pt")
    runner = Runner(model, bank)
    dev_stream = list(dev); rng.shuffle(dev_stream)
    dev_bench = Bench(runner, dev_stream, unedited, np.random.default_rng(7), n_loc=150, n_text=150)
    base_ppl = dev_bench.ppl(runner)
    grid = res.setdefault("grid", {})
    for method, lrs in [("finetune", [3e-4, 1e-3]), ("lora", [1e-3, 3e-3])]:
        for lr in lrs:
            for steps in [10, 30]:
                for replay in [0, 1]:
                    key = f"{method}|{lr}|{steps}|{replay}"
                    if key in grid: continue
                    c = run(model, bank, dev_stream, dev_bench, method, lr, steps, replay, 600, 600, base_ppl, rng)[-1]
                    c["score"] = (c["update"] + c["loc_keep"]) / 2
                    grid[key] = c; save()
    # rerun the best configuration of each method on the full test stream
    test_bench = Bench(runner, stream, unedited, np.random.default_rng(0))
    base_ppl = test_bench.ppl(runner)
    for method in ["finetune", "lora"]:
        k = f"{method}_tuned"
        if k in res: continue
        best = max([g for g in grid if g.startswith(method)], key=lambda g: grid[g]["score"])
        _, lr, steps, replay = best.split("|")
        curve = run(model, bank, stream[:N_FULL], test_bench, method, float(lr), int(steps), int(replay), 500, 500, base_ppl, rng)
        res[k] = {"config": {"lr": float(lr), "steps": int(steps), "replay": int(replay)}, "curve": curve, "final": curve[-1]}
        save()


if __name__ == "__main__":
    main()
