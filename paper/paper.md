# Weights as Code at Small Scale: Replicating and Stress-Testing LLM-Compiled Frozen Tables for Language Modelling

*An independent small-scale replication of Kim (2026), "A Language Model Architecture Whose Initial
Weights an LLM Can Write as Code". All experiments run on a 4-core CPU with no GPU. Code:
`wsp_tables/`.*

---

## Abstract

Kim (2026) proposes a language model whose initial weights are mostly written as code. A frontier
LLM writes a program that compiles a text corpus into frozen sparse tables of next-token statistics.
A small Transformer, the only trained part, learns to read them, and an external edit layer adds
facts after training with no gradient step. We replicate the three experiments at about 1/76 of the
model size and 1/333 of the training data, on a 4-core CPU. The table compiler was itself written by
an LLM (Claude), and its tables make up 99.5% of the model's stored bytes.

At an equal trained size (1.35M-parameter backbone, 30M FineWeb-Edu tokens), the tables lower
word-level perplexity by **64%** (1,949 → 696), against 11% in the original at 103M parameters. The
gain shrinks with backbone width (−53% at 2.6M parameters). Three new controls qualify the
original's "≈1.5× larger network" framing:

* a measured baseline sweep saturates at this data budget, and the table model has half the
  perplexity of the best baseline at any size;
* tables compiled from **fewer tokens than the network trains on** still deliver three quarters of
  the gain;
* the table model reaches the baseline's final loss with **10× less** training data.

Table size keeps helping with no retraining, both when pruning and when the trained model's tables
are **recompiled from 2× and 4× more text** than it ever saw (−9%, −17% perplexity). Ablations show
the network relies on n-gram and in-context channels.

On a harder synthetic editing benchmark (11,000 sequential edits, two edited relations per subject),
the training-free edit layer reproduces the original's recall (100%), locality (97.4% unchanged)
and cost (0.28 ms per fact). Fine-tuning and LoRA, even tuned with replay, recall ≤ 12.4%. Paraphrase
generalisation does not replicate (12.4% vs 97.4%). A probe shows that no hidden-state key in
models of 0.9–4.3M parameters, with or without tables, separates paraphrases from other relations
(AUC 0.47–0.57). The edit layer generalises only as well as the backbone's representations, which
the tables do not supply.

---

## 1. Introduction

Kim (2026) proposes *weight-space programming* (WSP) for language models. A frontier LLM writes a
program **P** that compiles a raw text corpus **D** into frozen sparse tables **T = P(D)**. The
tables hold corpus statistics such as n-gram continuations, skip-grams, synonyms, concept
associations and explicit rules, and they make up about 97% of the model's stored bytes. Gradient
descent trains only a 103M-parameter Transformer that learns how much to trust each table at each
position. An external edit layer then adds new facts after pretraining with no gradient step. The
paper reports three headline results:

1. **Same network, lower perplexity.** At equal trained parameters and 10B training tokens, the
   table model reaches 11% lower word-level perplexity than a baseline without tables (46.4 vs
   52.1). Under the Kaplan et al. (2020) exponent this is about a 1.5× larger network.
2. **Table size keeps helping.** Keeping more table entries improves perplexity, with no sign of
   saturating.
3. **Cheap, durable knowledge edits.** Over 10,000 sequential WikiBigEdit edits, the edit layer
   recalls 99.9% of edited facts and 97.4% of paraphrases, keeps 98.2% of unrelated answers and
   changes perplexity by 0.003%. Fine-tuning and LoRA recall at most 36.3% and push perplexity
   above 1,000.

We ask how much of this survives at a much smaller scale: a 1.35M-parameter backbone, 30M training
tokens and a 4-core CPU. We also add controls the original page does not report:

* **A measured, not extrapolated, size-equivalence.** We train a sweep of baselines (0.9M–4.3M
  parameters) on the same data and check whether any baseline size matches the table model. We do
  not rely on a published scaling exponent.
* **A data-budget control.** The paper's tables are compiled from 31.8B tokens, 3× its training
  set. We also train a table model whose tables come from *fewer* tokens than the network itself
  sees, to separate the effect of the architecture from that of the extra data.
* **Table swap-in with no retraining**, both by pruning and by recompiling the tables from 1/8× to
  4× as much text, including corpora larger than any seen during training.
* **Channel ablations and gate readouts**, to see which statistics the network uses.
* **A harder editing benchmark.** Each subject receives *two* edited relations, so the edit
  layer's key-matching gate must tell relations apart rather than subjects. The weight-editing
  baselines are tuned on held-out dev facts.

In the spirit of the original work, the compiler **P** in this study (`compile_tables.py`) was
itself written by an LLM (Claude). Every number in the tables is a count or a closed-form
statistic; nothing in them is trained.

## 2. Method

### 2.1 The compiler P and the table channels

P reads the table corpus and emits eleven channels. Each answers in the same format: for the
current position *t*, a short list of next-token candidates with non-negative scores, plus a scalar
confidence (the log count of the matched context).

| group | channels | context read at position *t* | candidates |
|---|---|---|---|
| n-gram | ng1–ng4 | last 1–4 tokens | top-8 continuations by count |
| skip-gram | skA, skB, skC | x[t−1] (skip x[t]); x[t−2]x[t−1] (skip x[t]); x[t−2] (skip 2) | top-8 continuations |
| synonym | syn | the 4 distributional neighbours of x[t] (SVD of left/right PPMI profiles) | bigram continuations of each neighbour, scaled by similarity |
| concept | con | the last 16 tokens | top-8 PPMI associates (64-token co-occurrence windows) of each |
| in-context | ic1, ic2 | the current window | tokens that followed the 4 most recent earlier occurrences of x[t] / of x[t−1]x[t] |

The n-gram score of a candidate with probability *p* = count/context-count is max(0, log 1000*p*).
Contexts are packed into 64-bit integers (12 bits per token, vocabulary 4,096) and looked up by
binary search. Higher-order tables drop (context, next) pairs seen only once. Compiling the
150M-token bank takes about 2 minutes on one core and produces 1.08 GB of tables. That is **99.5%
of the stored bytes** of the 1.39M-parameter model (5.6 MB in fp32), versus about 97% in the
original.

Compared with the original's 18 channels, we have no explicit *rule* channels (phrase and fact
rules) and one concept channel instead of two. The 5-gram channel is replaced by a skip-gram
because of the 64-bit packing.

### 2.2 Reading the tables

The backbone is a pre-LayerNorm GPT: 4 layers, d = 128, 4 heads, context 256, learned positions,
and tied input/output embeddings **E**. It reads the tables in two places, as in the original.

**Engram block (after layer 2).** For each channel *c* the candidates are pooled into one vector,
m_c = Σ_k ŝ_k E[id_k] (ŝ = candidate scores normalised to sum to 1). A position-dependent softmax
a(h, f) over channels mixes them. A sigmoid-gated projection adds the mix to the residual stream:
z ← z + σ(W_g h) ⊙ W_o Σ_c a_c m_c + W_f f.

**Gated logit fusion.** A linear gate on the final hidden state and the confidence features gives
one weight g_c per channel and position. Each channel's candidate scores, times g_c, are
scatter-added into the output logits.

The reader adds 37,896 trainable parameters (2.8% of the backbone). The tables themselves are
frozen. The candidate vectors are looked up in the backbone's own token embeddings, which train as
usual, so the network learns how to *use* table entries but never changes them.

### 2.3 The edit layer

We implement the edit layer as the original paper describes it. An edit (subject *s*, relation *r*,
object *o*) becomes a record (*s*, *r*, **k**, tokens(*o*)). The key **k** is the raw (pre-final-LN)
hidden state at the last token of a canonical prompt for (*s*, *r*), from one forward pass with no
gradient step. A record with the same (*s*, *r*) replaces the old one.

At inference a record **fires** at position *t* only if two conditions hold:

1. *s* appears verbatim and word-bounded in the last 64 tokens;
2. cos(h_t, **k**) ≥ τ, where only the best-matching record among those for *s* is considered.

When a record fires, the first answer token is set to the current top logit + 1.5. Each following
answer token gets the same push as long as the previous answer token was produced. τ is calibrated
on separate dev facts (§5).

## 3. Experimental setup

**Data.** One shard of FineWeb-Edu (sample-10BT, shard 000) is tokenised with a byte-level BPE
(vocabulary 4,096, trained on table-corpus documents only) and split by document into three
disjoint parts:

| split | size | use |
|---|---|---|
| validation | 2,000 documents (2.92M tokens, 1.61M words) | all perplexities |
| network training | 80M tokens (30M used per run) | gradient descent |
| table corpus | 600M tokens | input of P (nested prefixes of 19M, 37.5M, 75M, 150M, 300M, 600M) |

**Training.** Every run uses 30M tokens (3,662 steps × 32 × 256), AdamW (β = 0.9/0.95, weight decay
0.1), peak learning rate 3e-3 with linear warm-up and cosine decay to 10%, gradient clipping 1.0,
and seed 0. One run takes 34 minutes (baseline, d = 128) or 37.5 minutes (table model) on 4 CPU
cores.

**Metric.** Word-level perplexity is exp(Σ token NLL / Σ whitespace words), as in the original.
Each validation document is cut into 257-token windows that overlap by one token, so every token
is predicted exactly once with up to 256 tokens of in-document context. The tokenizer averages
1.81 tokens per word, so word-level perplexity ≈ token-level perplexity^1.81.

## 4. Experiment A: same network, lower perplexity

### 4.1 Main comparison

Table 1 gives word-level perplexity on all 2,000 validation documents. Figure 1 shows validation
loss during training.

**Table 1.** Word-level perplexity (2,000 held-out FineWeb-Edu documents). All networks are trained
on the same 30M tokens.

| model | trained params | table corpus | word ppl | token ppl | vs. same-width baseline |
|---|---:|---:|---:|---:|---:|
| baseline d=96 | 0.87M | – | 2,856 | 81.8 | |
| baseline d=128 | 1.35M | – | 1,949 | 66.2 | |
| baseline d=192 | 2.62M | – | 1,408 | 55.3 | |
| baseline d=256 | 4.27M | – | 1,441 | 56.0 | |
| **tables d=128** | 1.39M | 150M tokens | **696** | **37.4** | **−64.3%** |
| tables d=128 (control) | 1.39M | 19M tokens | 910 | 43.4 | −53.3% |
| **tables d=192** | 2.70M | 150M tokens | **663** | **36.4** | **−52.9%** |

![Figure 1](figures/fig1_training_curves.png)

*Figure 1. Validation loss during training (quick 8-batch validation set). The table model passes
the baseline's final 30M-token loss after 3.0M tokens. The control, whose tables come from only 19M
tokens, does so after 4.5M tokens.*

At the same backbone (d = 128), the tables cut word-level perplexity from 1,949 to 696, which is
**64% lower**, or 0.57 nats per token. They add 2.8% trainable parameters. The direction matches the
original paper, which reports 11% lower at 103M parameters and 10B tokens. The effect is much
larger here, and we expect that. A 1.35M-parameter network trained on 30M tokens can store very few
of the corpus statistics that the frozen tables provide exactly. The original backbone is 76×
larger and sees 333× more training tokens, so it already holds much of that information itself.
The gain shrinks as the backbone grows within our own range too: −64% at d = 128, −53% at d = 192.

### 4.2 Equivalent model size: measured, and not well defined at this budget

The original paper turns its gain into "a network about 1.5× larger" using Kaplan et al.'s exponent
(loss ∝ N^−0.076). The same formula on our numbers gives **6.8×** (d = 128) and **4.2×** (d = 192).
Our measured baseline sweep (Figure 2) shows why such a number should be read with care. At a fixed
budget of 30M tokens the baselines stop improving past 2.6M parameters: d = 256 (4.27M) is no better
than d = 192 (2.62M), at 1,441 vs 1,408. The 1.39M-parameter table model reaches
696, **half the perplexity of the best baseline at any size we trained**. At this data budget no
amount of extra parameters buys the gain, so a parameter-count equivalence does not exist.

![Figure 2](figures/fig2_scaling.png)

*Figure 2. Word-level perplexity against trained parameters. The baselines (orange) saturate at a
30M-token budget. Every table model (blue stars, green diamond) lies below the best baseline.*

A measurable alternative is **data-equivalence**. The table model reaches the baseline's final loss
after 3.0M of its 30M training tokens, so it is ≥10× more data-efficient. The 19M-token control is
6.7× more data-efficient. Both numbers are bounded by the evaluation interval of 0.75M tokens.

### 4.3 Is it the architecture or the extra data?

The original's tables come from 3.2× more text than the network's training set, so a
parameter-matched comparison is not data-matched. Our control compiles the tables from **19M
tokens, fewer than the 30M** the network trains on. It still cuts perplexity by 53% (1,949 → 910).
About three quarters of the full gain in log-perplexity (0.42 of 0.57 nats per token) therefore
comes **without any extra data**. It comes from representing exact corpus statistics as
retrievable memory instead of asking 1.35M weights to absorb them. The remaining quarter comes from
the larger table corpus. One caveat: the control's tables come from different documents than the
training set, so this measures the architecture's value at an equal *count* of tokens, not on
identical tokens.

## 5. Experiment B: table size keeps helping, with no retraining

All Experiment B numbers come from the trained d = 128 table model on the first 600 validation
documents (0.9M tokens). On these documents the baselines score 1,818 (d = 128) and 1,310 (d = 192),
and the table model 651. Nothing is retrained: we only change the frozen tables the model reads.

![Figure 3](figures/fig3_table_size.png)

*Figure 3. Left: keeping only the most frequent fraction F of entries in each table. Right:
replacing the tables by ones compiled from 1/8× to 4× as much text as the tables used in training
(dotted line).*

**Pruning (as in the original).** Perplexity improves with every doubling of the entries kept: 3,343
→ 2,219 → 1,520 → 1,102 → 849 → 715 → 651 for F = 1/64 … 1. The step from F = 1/2 to 1 still gives
−9%. Below F ≈ 1/32 the model is worse than the baseline: it has learned to rely on its tables.

**Recompiling from more text (new).** The original page varies only how much of a fixed table is
kept. Because P is a program, we can rerun it on any amount of text and swap the result into the
trained model. Tables from 19M, 37.5M, 75M and 150M tokens give 972, 821, 728 and 651. Tables from
**300M and 600M tokens, more text than any table the network saw during training, keep improving it
to 592 (−9%) and 542 (−17%)**, with no retraining. Each doubling of the table corpus is worth about
9–16% perplexity, falling slowly (log-ppl gains per doubling: 0.17, 0.12, 0.11, 0.10, 0.09). This is
the clearest practical argument for the design. Model quality can be raised after training by
re-running a cheap compiler (about 15 minutes for 600M tokens on one core) instead of more gradient
descent.

**Channel ablation (new).** Figure 4 switches off one channel group at a time at test time.

![Figure 4](figures/fig4_channel_ablation.png)

*Figure 4. Perplexity increase when a channel group is switched off at test time (log scale).*

The n-gram channels carry most of the value: switching them off raises perplexity 38-fold (+3,762%).
The in-context channels come next (+36%), then skip-grams (+7%), synonyms (+4%) and concepts (+3%).
Switching off every channel is catastrophic (+28,000%), because the backbone was trained to defer to
the tables. In the original, the largest downstream gains are on tasks that reward common
associations between words and events. At our scale the association channels (synonym, concept)
help perplexity, but only a little, and the n-gram channels dominate.

### 5.1 Where do the tables help?

We compare per-token loss of the d = 128 baseline and table model on 400 validation documents (0.57
nats per token mean gain on this subset).

| bucket | share of tokens | baseline NLL | table NLL | gain (nats) |
|---|---:|---:|---:|---:|
| target frequency: rarest 20% | 20% | 5.98 | 5.33 | 0.66 |
| 20–40% | 20% | 5.08 | 4.40 | 0.67 |
| 40–60% | 20% | 4.05 | 3.43 | 0.62 |
| 60–80% | 20% | 3.45 | 2.84 | 0.61 |
| most frequent 20% | 20% | 2.29 | 1.99 | 0.30 |
| 4-gram context present in table | 37% | 4.10 | 3.27 | **0.83** |
| 4-gram context unseen | 63% | 4.22 | 3.80 | 0.42 |
| target already seen in the window | 38% | 3.06 | 2.54 | 0.51 |
| new token | 62% | 4.86 | 4.25 | 0.61 |

![Figure 7](figures/fig7_where_tables_help.png)

The gain is nearly uniform across the frequency range, except for the most frequent fifth of
tokens (mostly function words), where the backbone alone already does well. It is twice as large
when the exact 4-gram context is in the table. It stays between 0.51 and 0.64 nats across all position buckets in the window
(0.57 at positions 128–255), so the tables are not just a crutch for short contexts. The Engram block's learned channel mixture puts 57% of its weight on the 2–4-gram
channels and 28% on the in-context channels. The skip-gram, synonym and concept channels together
get 10%, which matches the ablation.

## 6. Experiment C: knowledge editing

### 6.1 Benchmark

WikiBigEdit concerns real-world facts that a 1.4M-parameter model cannot represent, so we build a
synthetic benchmark with the same structure:

* **8 relations** (capital, birthplace, profession, native language, instrument, favourite colour,
  sport, employer). Each has one canonical prompt ("The capital of {s} is") and three held-out
  paraphrases ("{s}'s capital city is", "The seat of government of {s} is", "In {s}, the capital
  is"). Each relation has 20 real-word objects.
* **5,000 made-up subjects** (e.g. "Kridri Shilenshi"), each with **two** edited relations, which
  gives 10,000 facts. Then **1,000 re-edits** overwrite an earlier fact with a new object, for an
  ordered stream of **11,000 edits** applied in batches of 100 and never undone.
* **Separate dev facts**: 300 other subjects (600 facts), used only to choose τ and to tune the
  baselines.

**Metrics** (all exact match of greedy decoding, as SQuAD-style EM on the answer tokens):

* **Update**: recall on a random sample of 500 of the edits applied so far (latest object per
  (s, r)).
* **Rephrase**: the three paraphrase prompts of those edits.
* **Loc keep**: the share of 900 probe prompts whose 3-token greedy continuation is unchanged
  relative to the unedited model. The probes are 300 each of: unedited subjects; edited subjects
  asked about a relation that was *not* edited; and natural FineWeb-Edu text.
* **Perplexity**: word level, on 150 validation documents.

Having two relations per subject is deliberately harder than one fact per subject. The subject
gate always passes on "other relation" probes and on paraphrases of the sibling relation, so only
the hidden-state key can make the decision.

### 6.2 Choosing τ

Figure 6 shows the τ sweep on the dev facts. With the paper's τ = 0.93, 24% of paraphrases are
answered and 41% of other-relation prompts are left unchanged. No τ gets both high. Our selection
rule picks the τ with the best update + rephrase among those that keep ≥ 95% of other-relation
prompts. No τ meets that bar, so the rule falls back to the strictest value, τ = 0.97.

![Figure 6](figures/fig6_tau_sweep.png)

### 6.3 Results

**Table 2.** Final state of each method. The edit layer and the untuned baselines see all 11,000
edits. The tuned baselines see the first 3,000, because of the CPU budget. Untuned: lr 3e-4 (full
fine-tuning) or 2e-3 (LoRA rank 8 on all attention and MLP matrices), 10 steps per batch of 100.
Tuned: best of a grid over learning rate, steps per batch {10, 30} and replay of pretraining text
{off, on}, chosen on the dev facts by mean(update, loc keep).

| method | edits | update | rephrase | loc keep | ppl change | time per fact |
|---|---:|---:|---:|---:|---:|---:|
| **edit layer** (τ = 0.97) | 11,000 | **100.0%** | 12.4% | **97.4%** | **0.0%** | **0.28 ms** |
| fine-tuning (untuned) | 11,000 | 5.8% | 2.9% | 1.0% | +14,112% | 54 ms |
| LoRA (untuned) | 11,000 | 5.0% | 2.2% | 5.3% | +1,275% | 51 ms |
| fine-tuning (tuned)¹ | 3,000 | 12.4% | 3.5% | 17.2% | +43.9% | 224 ms |
| LoRA (tuned)² | 3,000 | 8.6% | 1.8% | 18.4% | +26.8% | 178 ms |

¹ lr 1e-3, 30 steps per batch, replay. ² lr 3e-3, 30 steps per batch, replay.

![Figure 5](figures/fig5_editing.png)

*Figure 5. Sequential editing. The edit layer's recall and locality stay flat over 11,000 edits.
Weight editing remembers the last batch but loses earlier ones and damages the model.*

**What replicates.**

* The edit layer recalls **100% of edited facts** after 11,000 sequential edits, including the
  latest value for all of the re-edited facts.
* It leaves **97.4% of unrelated answers unchanged**: 100% for unedited subjects, 100% on natural
  text and 92.3% for other relations of edited subjects.
* It costs **0.28 ms per fact** (one batched forward pass, no gradient).

These numbers match the paper's 99.9% recall and 98.2% locality. Weight editing fails as the paper
says. Even tuned on dev facts, with pretraining-text replay to protect the model, fine-tuning
recalls only 12.4% of 3,000 edits and LoRA 8.6% (the paper: at most 36.3%). Both reproduce the batch
they just trained on (fine-tuning 100%, LoRA 65%), but recall of earlier edits decays steadily: for
fine-tuning it is 35% after 500 edits, 24% after 1,000, 13% after 2,000 and 12% after 3,000. Replay
holds perplexity to +27–44%, but only 17–18% of unrelated answers survive. Weight editing keeps
learning the new facts and forgets the old ones. The untuned settings collapse outright: perplexity rises 13× to 140×, and
greedy continuations of natural text change almost everywhere. Exact match on a 3-token continuation
is a strict locality test, but it is the same test for every method.

**What does not replicate: paraphrases.** The edit layer answers only **12.4%** of paraphrased
prompts, against 97.4% in the paper. The perplexity change is 0.0%, but that is structural: the
made-up subjects never occur in validation text, so the subject gate never opens there. The paper's
0.003% may partly reflect the same effect.

### 6.4 Why paraphrases fail: the key is only as good as the representation

A record fires only if the current hidden state is close to the stored key. That works for
paraphrases only if the network maps "The capital of X is" and "The seat of government of X is" to
nearby states, and "The native language of X is" to a distant one. We probe this on the dev facts
(no test data). For every model we try 22 key definitions: each layer's output, the final pre- and
post-LayerNorm states, means over the last 1/4/8 positions, and layer concatenations. For each we
compute the AUC for separating *paraphrase of the edited relation* from *other relation of the same
subject*.

| model | params | AUC, paper's key (final state) | best of 22 keys | correct relation picked among the subject's two |
|---|---:|---:|---:|---:|
| baseline d=96 | 0.87M | 0.47 | 0.51 (layer 1) | 84% |
| baseline d=128 | 1.35M | 0.56 | 0.56 (final) | 81% |
| baseline d=192 | 2.62M | 0.47 | 0.51 (layer 1) | 80% |
| baseline d=256 | 4.27M | 0.48 | 0.53 (layer 1) | 83% |
| tables d=128, 19M-token tables | 1.39M | 0.52 | 0.55 (layer 1) | 79% |
| tables d=128 | 1.39M | 0.52 | 0.57 (layer 1) | 79% |
| tables d=192 | 2.70M | 0.54 | 0.56 (layer 2) | 79% |

No model and no key separates the two cases much better than chance (AUC 0.47–0.57), and there is no
trend from 0.87M to 4.3M parameters. The tables neither help nor hurt. Choosing between a subject's
two records by maximum cosine is right about 80% of the time, which suggests some relation signal,
probably carried by surface tokens shared with the canonical prompt. But the absolute similarity
does not separate paraphrases from other relations, so any τ
high enough to reject other relations therefore also rejects paraphrases (Figure 6).

The gate ablation (all 11,000 edits applied) shows what each gate contributes:

| gates | update | rephrase | unedited subject kept | other relation kept | natural text kept |
|---|---:|---:|---:|---:|---:|
| subject + key (paper) | 100% | 10.4% | 100% | 92.3% | 100% |
| subject only | 100% | 81.4% | 100% | 0.0% | 100% |
| key only | 100% | 5.1% | 0.0% | 57.7% | 100% |

The subject gate does the heavy lifting for locality across subjects. The key gate is the only
thing that separates relations, and at this scale it does so only by being so strict that it also
rejects paraphrases. A lexical key (an IDF-weighted bag of prompt tokens, i.e. a key written as code
rather than read from activations) does only slightly better (AUC 0.60), because our paraphrases
deliberately share few content words with the canonical prompt.

## 7. Discussion

**The architecture's claims hold at small scale, with a larger effect.** Frozen, LLM-compiled
tables cut perplexity at the same trained size. The gain persists when the tables hold less text
than the training set, and it keeps growing with table size, both for pruning and for recompiling
from more text after training. The ablation shows that the network learns to rely on the
tables, mainly on n-gram and in-context matches.

**Size-equivalence numbers depend on regime.** The original's 1.5× comes from a single scaling
exponent applied to a single comparison. Here the same formula gives 4–7×, yet our measured sweep
says no baseline size matches the table model at this data budget. The quantity that transfers
better is data-efficiency (≥10× here), or the gain per doubling of the table (9–16% perplexity per
doubling of the table corpus here). The relative gain shrinks as the backbone grows (−64% at
d = 128, −53% at d = 192), consistent with the original's −11% at 103M. Extrapolating that trend is
beyond what two points support.

**Recompilable knowledge is the most practical property.** A 600M-token table bank compiles on one
CPU core in about 15 minutes and improves a trained model by 17% with no gradient step. It also
lets knowledge be versioned, diffed and audited as data.

**Editing needs representations, not just tables.** The external edit layer reproduces the
original's recall, locality and cost, but its generalisation rides on the backbone's hidden
states. From 0.9M to 4.3M parameters those states do not encode relations in a paraphrase-invariant
way, and the tables do not change that. The original's 97.4% paraphrase recall at 103M parameters
suggests the property appears at larger scale; we could not test where.

## 8. Limitations

* **Scale.** 1.4–2.7M trained parameters and 30M training tokens, against 103M and 10B in the
  original. All conclusions are about this regime.
* **One seed** per configuration, one FineWeb-Edu shard, a 4,096-token BPE vocabulary, and a
  context of 256 (vs 1,024).
* **Fewer channel types**: no rule channels, one concept channel, no 5-gram.
* **No downstream zero-shot evaluation.** Models this small score at chance on standard
  benchmarks, so we report perplexity only.
* **Synthetic editing benchmark** instead of WikiBigEdit. The perplexity change of the edit layer
  is zero by construction. Tuned weight-editing baselines cover the first 3,000 of the 11,000 edits.
* **Word-level perplexities are large** (hundreds to thousands) because of the small vocabulary and
  model. Relative comparisons are what matter.
* **The equal-token control uses different documents** than the training set, so it measures the
  value of the architecture at an equal token count, not on identical tokens.

## 9. Reproducibility

Everything runs on 4 CPU cores and 15 GB RAM in about 7 hours: data 5 min, tables about 30 min for
all sizes, training 4.5 h, experiments about 2 h. `wsp_tables/README.md` lists the commands, and
`wsp_tables/results/` holds every JSON result and training log behind the numbers in this paper.

## References

* Y. Kim (2026). *A Language Model Architecture Whose Initial Weights an LLM Can Write as Code.*
  Preprints 202611.3172. https://weights-as-code.pages.dev/
* J. Kaplan et al. (2020). *Scaling Laws for Neural Language Models.* arXiv:2001.08361.
* A. Lozhkov et al. (2024). *FineWeb-Edu.* HuggingFaceFW/fineweb-edu.
