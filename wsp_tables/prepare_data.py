"""Tokenize a FineWeb-Edu shard and split it into disjoint validation / train / table-corpus sets.

Output (in DATA_DIR/tok):
  tokenizer.json         byte-level BPE, vocab 4096 (id 0 = <|eot|> document separator)
  val.bin, train.bin, table.bin   flat uint16 token streams, every document prefixed by <|eot|>
  val_docs.npy           [n_docs, 2] (start, end) offsets into val.bin
  val_words.npy          whitespace word count per validation document
"""
import os, sys, numpy as np, pyarrow.parquet as pq
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

DATA = os.environ.get("DATA_DIR", "/home/user/data")
SHARD = f"{DATA}/sample/10BT/000_00000.parquet"
OUT = f"{DATA}/tok"
VOCAB = 4096
N_VAL_DOCS = 2000
TRAIN_TOK = 80_000_000
TABLE_TOK = 600_000_000

def texts():
    pf = pq.ParquetFile(SHARD)
    for rg in range(pf.num_row_groups):
        for t in pf.read_row_group(rg, columns=["text"]).column("text").to_pylist():
            yield t

def main():
    os.makedirs(OUT, exist_ok=True)
    tk_path = f"{OUT}/tokenizer.json"
    if not os.path.exists(tk_path):
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tr = trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=["<|eot|>"],
                                 initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
        # train BPE on docs that will end up in the table corpus region (skip val/train region)
        def it():
            for i, t in enumerate(texts()):
                if i < 100_000: continue
                if i >= 160_000: break
                yield t
        tok.train_from_iterator(it(), tr)
        tok.save(tk_path)
    tok = Tokenizer.from_file(tk_path)
    assert tok.token_to_id("<|eot|>") == 0 and tok.get_vocab_size() == VOCAB

    split, bufs, ntok = "val", {"val": [], "train": [], "table": []}, {"val": 0, "train": 0, "table": 0}
    val_docs, val_words, ndoc = [], [], 0
    batch = []
    def flush(batch):
        nonlocal split, ndoc
        encs = tok.encode_batch(batch)
        for t, e in zip(batch, encs):
            ids = np.array([0] + e.ids, dtype=np.uint16)
            if split == "val":
                val_docs.append((ntok["val"], ntok["val"] + len(ids))); val_words.append(len(t.split()))
            bufs[split].append(ids); ntok[split] += len(ids); ndoc += 1
            if split == "val" and ndoc >= N_VAL_DOCS: split = "train"
            elif split == "train" and ntok["train"] >= TRAIN_TOK: split = "table"
            elif split == "table" and ntok["table"] >= TABLE_TOK: return True
        return False
    for t in texts():
        batch.append(t)
        if len(batch) == (64 if split == "val" else 4096):
            if flush(batch): break
            batch = []; print(ntok, flush=True)
    for s in bufs:
        np.concatenate(bufs[s]).tofile(f"{OUT}/{s}.bin")
    np.save(f"{OUT}/val_docs.npy", np.array(val_docs)); np.save(f"{OUT}/val_words.npy", np.array(val_words))
    print("done", ntok, "docs", ndoc)

if __name__ == "__main__":
    main()
