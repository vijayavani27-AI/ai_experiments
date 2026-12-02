"""Build the HTML report (paper/report.html) with all result data embedded."""
import os, json
RES = "/home/user/data/results"; R = "/home/user/data/runs"
HERE = os.path.dirname(os.path.abspath(__file__))
J = lambda p: json.load(open(p)) if os.path.exists(p) else None

data = {"ppl": J(f"{RES}/ppl.json"), "exp_b": J(f"{RES}/exp_b.json"), "analysis": J(f"{RES}/analysis.json"),
        "key_probe": J(f"{RES}/key_probe.json"), "curves": {}}
ec = J(f"{RES}/exp_c.json"); tu = J(f"{RES}/exp_c_tune.json") or {}
data["exp_c"] = {k: ec[k] for k in ["base", "tau", "tau_sweep", "gate_ablation", "meta"]}
for m in ["edit_layer", "finetune", "lora"]:
    data["exp_c"][m] = ec[m]
for m in ["finetune_tuned", "lora_tuned"]:
    if m in tu: data["exp_c"][m] = tu[m]
data["exp_c"]["grid"] = tu.get("grid", {})
for n in ["base_d128", "table_d128", "table_d128_D19M", "base_d256", "base_d192", "table_d192", "base_d96", "base_d384"]:
    j = J(f"{R}/{n}.json")
    if j: data["curves"][n] = [[c["tokens"], c["val"]] for c in j["curve"][1:]]
tpl = open(os.path.join(HERE, "report_template.html")).read()
out = tpl.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
os.makedirs(os.path.join(HERE, "..", "paper"), exist_ok=True)
open(os.path.join(HERE, "..", "paper", "report.html"), "w").write(out)
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
for f in os.listdir(RES):
    if f.endswith(".json") or f.endswith(".log"):
        open(os.path.join(HERE, "results", f), "w").write(open(f"{RES}/{f}").read())
for n in os.listdir(R):
    if n.endswith(".json") or n.endswith(".log"):
        open(os.path.join(HERE, "results", "runs_" + n), "w").write(open(f"{R}/{n}").read())
print("report written", len(out) // 1024, "KB")
