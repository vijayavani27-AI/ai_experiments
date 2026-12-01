"""Train the backbone (with or without frozen tables) on the training split."""
import os, sys, json, time, math, argparse, threading, queue
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from model import LM
from channels import TableBank

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--tables", default=None, help="table directory (omit for the baseline)")
ap.add_argument("--d", type=int, default=128)
ap.add_argument("--L", type=int, default=4)
ap.add_argument("--h", type=int, default=4)
ap.add_argument("--T", type=int, default=256)
ap.add_argument("--B", type=int, default=32)
ap.add_argument("--tokens", type=float, default=20e6)
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--data", default="/home/user/data/tok")
ap.add_argument("--out", default="/home/user/data/runs")
ap.add_argument("--bench", type=int, default=0)
a = ap.parse_args()

torch.manual_seed(a.seed); np.random.seed(a.seed)
torch.set_num_threads(int(os.environ.get("THREADS", 4)))
os.makedirs(a.out, exist_ok=True)
train = np.memmap(f"{a.data}/train.bin", dtype=np.uint16, mode="r")
val = np.memmap(f"{a.data}/val.bin", dtype=np.uint16, mode="r")
bank = TableBank(a.tables) if a.tables else None
model = LM(d=a.d, L=a.L, h=a.h, T=a.T, tables=bank is not None,
           n_channels=bank.n_channels if bank else 0,
           slices=list(bank.slices.values()) if bank else None)
n_par = model.n_params()
n_backbone = sum(p.numel() for n, p in model.named_parameters() if not n.startswith(("engram", "lgate")))
print(f"{a.name}: params {n_par:,} (backbone {n_backbone:,})", flush=True)

steps = int(a.tokens // (a.B * a.T))
warm = max(100, steps // 50)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
rng = np.random.default_rng(a.seed)


def make_batch(src, rng, B):
    ix = rng.integers(0, len(src) - a.T - 1, B)
    x = np.stack([src[i: i + a.T + 1].astype(np.int64) for i in ix])
    tabs = bank.lookup(x[:, :-1]) if bank else None
    return x, tabs


def to_t(x, tabs):
    xt = torch.from_numpy(x)
    tt = tuple(torch.from_numpy(t) for t in tabs) if tabs is not None else None
    return xt[:, :-1], xt[:, 1:], tt


q = queue.Queue(maxsize=4)
def producer():
    r = np.random.default_rng(a.seed + 1)
    while True:
        q.put(make_batch(train, r, a.B))
threading.Thread(target=producer, daemon=True).start()

vr = np.random.default_rng(1234)
val_batches = [make_batch(val, vr, 32) for _ in range(8)]


@torch.no_grad()
def val_loss():
    model.eval(); tot = 0
    for x, tabs in val_batches:
        xi, y, tt = to_t(x, tabs)
        tot += F.cross_entropy(model(xi, tt).flatten(0, 1), y.flatten()).item()
    model.train(); return tot / len(val_batches)


log = {"args": vars(a), "params": n_par, "backbone_params": n_backbone, "steps": steps, "curve": []}
t0 = time.time(); ema = None
for step in range(steps if not a.bench else a.bench):
    lr = a.lr * (step + 1) / warm if step < warm else a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm))))
    for g in opt.param_groups: g["lr"] = lr
    x, tabs = q.get()
    xi, y, tt = to_t(x, tabs)
    loss = F.cross_entropy(model(xi, tt).flatten(0, 1), y.flatten())
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
    if a.bench and step % 5 == 0:
        print(step, f"{(time.time()-t0)/(step+1):.3f}s/step", f"{ema:.3f}", flush=True)
    if not a.bench and (step % max(1, steps // 40) == 0 or step == steps - 1):
        vl = val_loss()
        tok_seen = (step + 1) * a.B * a.T
        log["curve"].append({"step": step, "tokens": tok_seen, "train": ema, "val": vl})
        el = time.time() - t0
        print(f"step {step}/{steps} tok {tok_seen/1e6:.1f}M train {ema:.3f} val {vl:.3f} "
              f"lr {lr:.2e} {el/60:.1f}min eta {el/(step+1)*(steps-step-1)/60:.1f}min", flush=True)
if not a.bench:
    log["train_minutes"] = (time.time() - t0) / 60
    torch.save({"model": model.state_dict(), "args": vars(a)}, f"{a.out}/{a.name}.pt")
    json.dump(log, open(f"{a.out}/{a.name}.json", "w"), indent=1)
