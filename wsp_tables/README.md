# Weights as code, at CPU scale

A small-scale replication and extension of Kim (2026), *A Language Model Architecture Whose Initial
Weights an LLM Can Write as Code* ([site](https://weights-as-code.pages.dev/)).

An LLM (here: Claude) writes a program `P` (`compile_tables.py`) that compiles a raw text corpus `D`
into frozen sparse tables `T = P(D)`. A small Transformer reads the tables at every position (an
Engram block in the middle of the network plus gated fusion with the output logits). Only the
Transformer is trained. An external edit layer adds facts after pretraining without any training.

The write-up is in [`../paper/paper.md`](../paper/paper.md) ([PDF](../paper/paper.pdf)); an interactive report is in `../paper/report.html`.

## Files

| file | what it does |
|---|---|
| `prepare_data.py` | tokenises one FineWeb-Edu shard (BPE, vocab 4096) into disjoint validation / train / table-corpus splits |
| `compile_tables.py` | **the program P**: n-gram, skip-gram, synonym and concept tables (counts and closed-form statistics only) |
| `channels.py` | reads the tables (and computes the in-context channels) for every position of a batch |
| `model.py` | GPT backbone, Engram block, gated logit fusion |
| `train.py` | trains a backbone with or without tables |
| `evaluate.py` | word-level perplexity on 2,000 held-out documents |
| `exp_b.py` | Experiment B: prune / swap / ablate tables of a trained model, no retraining |
| `exp_c.py` | Experiment C: 10,000 sequential knowledge edits (edit layer vs fine-tuning vs LoRA) |
| `exp_c_tune.py` | tunes fine-tuning / LoRA on dev facts and reruns the best on the test stream |
| `key_probe.py`, `key_probe_lex.py` | can a hidden-state (or lexical) key separate paraphrases from other relations? |
| `build_report.py`, `report_template.html` | the interactive HTML report |
| `analysis.py` | per-token breakdown of where the tables help; learned channel gates |
| `make_figures.py` | all figures |
| `run_all.sh` | the full experiment queue |

## Reproduce

```bash
pip install torch numpy scipy tokenizers pyarrow huggingface_hub matplotlib
python -c "from huggingface_hub import hf_hub_download as h; h('HuggingFaceFW/fineweb-edu','sample/10BT/000_00000.parquet',repo_type='dataset',local_dir='/home/user/data')"
python prepare_data.py
for n in 18750000:D19M 37500000:D37M 75000000:D75M 150000000:D150M; do
  python compile_tables.py --tokens ${n%%:*} --out /home/user/data/tables/${n##*:}; done
./run_all.sh          # trains all models, runs Experiments A-C, tuning, analysis, probes (about 7 h on 4 CPU cores)
python make_figures.py && python build_report.py
```

Results land in `/home/user/data/results/*.json`. Copies of every result file are in `results/`.
