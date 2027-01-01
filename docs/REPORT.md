# Word Embeddings and Character-Level Name Generation: Review, Reproducibility and Evaluation Validity

**Project report** · Kathan Zula (B23CM1063) · December 2026
Repository: `kathanCodes/NLU_Project_Word2Vec` · Coursework: Natural Language Understanding

---

## Abstract

This report reviews a two-part submission. Question 1 trains CBOW and Skip-gram Word2Vec on text scraped from the IIT Jodhpur website and regulation PDFs. Question 2 trains character-level recurrent generators on 10,000 Indian names.

The submitted notebooks and their outputs are kept unchanged. The work reported here had three parts:

1. **Engineering.** Both questions now live in an installable package, `nlu`, with two seeded experiment scripts, 19 tests and CI. The scripts work from the committed corpus and name list, so no scraping or Colab is needed. The from-scratch PyTorch Word2Vec now uses negative sampling over the full corpus (449,024 Skip-gram pairs, 26 s on CPU). The submitted version used full softmax over 3,000 examples, and its models were never evaluated.
2. **Defects.** The review found eleven defects: six in Question 1 (W-1 to W-6) and five in Question 2 (N-1 to N-5). All are resolved or documented.
3. **Evaluation review.** Two headline findings do not hold.
   - The analogy *ug : btech :: pg → pursues* is produced by nine hand-written seed sentences that were injected "to guarantee analogy relationships exist". Without them, no model returns "pursues".
   - The bidirectional LSTM's 87.8 % novelty comes from a model that reads the character it is asked to predict (training loss 0.0000). Its samples are degenerate.

   The robust results are the degree cluster in the embeddings (phd ≈ mtech ≈ btech ≈ mba) and the causal models' name statistics, which are re-measured in §6.

## 1. Introduction

### 1.1 Background

Word2Vec [1, 2] learns word vectors by predicting a word from its context (CBOW) or the context from the word (Skip-gram). Negative sampling replaces the full softmax with a few binary decisions against words drawn from a smoothed unigram distribution [2]. The usual quick evaluations are nearest neighbours and vector-offset analogies, *a : b :: c : ?* answered by argmax cos(b − a + c, x) [3].

Character-level recurrent language models [4] generate names one character at a time. A generator must be **causal**: the prediction at position *t* may depend only on characters 0..*t*. Sample quality is usually reported as novelty (the share not copied from training data) and diversity (the share of distinct samples).

### 1.2 Objectives

- Keep the submitted notebooks and outputs as the record of what was submitted.
- Make both questions reproducible from committed data with fixed seeds, on CPU, in minutes.
- Fix the implementation defects and test the properties that matter, including causality.
- Re-measure the results and state which submitted conclusions survive.

### 1.3 Scope

In scope: the two notebooks, `corpus.txt` and `TrainingNames.txt`. Out of scope: re-scraping the website, whose content has changed since submission, and rebuilding the name dataset.

## 2. System Overview

### 2.1 Architecture

```mermaid
flowchart LR
  subgraph Q1 [Question 1]
    W[24 web pages + 9 PDFs] -->|nlu.text: clean, tokenise, stop words| C[corpus.txt]
    C --> G[gensim CBOW / Skip-gram<br/>dim 100, window 5, 20 epochs]
    C -->|nlu.word2vec| P[PyTorch CBOW-NS / SG-NS<br/>dim 100, window 2, 5 negatives]
    G & P --> E[neighbours · 3CosAdd analogies · t-SNE]
  end
  subgraph Q2 [Question 2]
    N[TrainingNames.txt] -->|nlu.names| M[five generators<br/>embed 128, hidden 256, 2 layers]
    M --> S[sampler: random first letter, EOS banned before 4 chars] --> V[metrics]
  end
```

### 2.2 Technology

Python 3.12, PyTorch 2, gensim 4.4, NLTK (tokeniser and stop words), scikit-learn (t-SNE), Matplotlib. The scraping stack (requests, BeautifulSoup, pypdf) is an optional extra. Tooling: pytest, Ruff, GitHub Actions.

## 3. Features and Current Status

| Feature | Submitted | Now |
|---------|-----------|-----|
| Corpus collection | Notebook: 21 effective URLs (W-1) and 9 local PDFs | Fixed URL list in `nlu.text.SOURCE_URLS`; the submitted corpus is committed and verified |
| Cleaning | Lower-case, strip non-letters, NLTK stop words, drop sentences under 3 tokens | Same rules in `clean_sentences`, with injectable tokenisers; tested |
| gensim CBOW / Skip-gram | Trained with gensim's default 3 worker threads (W-6) | Seeded, `workers=1`, deterministic |
| PyTorch CBOW | Full softmax, batch size 1, first 3,000 windows only; not evaluated (W-3) | Negative sampling, batched, all 112,256 windows, evaluated |
| PyTorch Skip-gram | Uniform negatives that can include the context word (W-4); not evaluated | Unigram^0.75 negatives [2]; all 449,024 pairs; evaluated |
| Neighbours, analogies, t-SNE | gensim Skip-gram only | All four models; ablation without the seed sentences |
| Name dataset | 530 Faker names plus 9,470 procedural ones (N-5) | Unchanged and documented |
| Vanilla RNN | Causal | Unchanged |
| BLSTM | Not causal (N-1) | Kept for comparison; causal `LSTMGenerator` added |
| RNN + attention | Leaks the future, no context vector (N-2) | Kept for comparison; `CausalAttentionRNN` added |
| Metrics | Novelty formula mixes unique and total counts (N-3) | Submitted formulas kept; corrected and extra metrics added |

## 4. Issues Identified and Resolutions

| ID | Issue | Evidence | Resolution |
|----|-------|----------|------------|
| W-1 | Four Electrical Engineering URLs lack separating commas, so Python concatenates them into one invalid URL. The comment above the list says "Fixed the missing commas". | Notebook cell 1 | Listed separately in `SOURCE_URLS`; a test asserts that every URL is unique and well-formed |
| W-2 | Nine synthetic sentences are prepended to the corpus "to guarantee analogy relationships exist" (e.g. line 5: *ug student pursues btech pg student pursues mtech phd*). These sentences decide the headline analogy. | `corpus.txt` lines 1–9; "pursues" occurs only on line 5 | Kept in the data, as submitted. The script runs an ablation without them (§6.3), and the result is reported as an artefact |
| W-3 | The PyTorch CBOW uses a full softmax over 12,731 words, one example per step, on only the first 3,000 windows (2.7 % of the data). Neither PyTorch model is ever evaluated. | Notebook cell 2 | `CBOWNS` / `SkipGramNS` with negative sampling, batches of 1,024, the full data and the same evaluation as gensim |
| W-4 | The Skip-gram negatives are drawn uniformly and exclude the target rather than the context, so the true context can be sampled as a negative | Notebook cell 2 | Multinomial sampling from unigram^0.75 [2] |
| W-5 | The code sets `EPOCHS = 100`, but the printed log reaches epoch 198 | Notebook cell 2 code vs output | The scripts log their real settings into `results.json` |
| W-6 | gensim runs with its default 3 worker threads, whose scheduling makes training non-deterministic, so results change between runs | Notebook cell 2 | `seed=42, workers=1`; the PyTorch runs are seeded too |
| N-1 | The BLSTM predicts character *t + 1* from a backward pass that has already read it. Training loss reaches 0.0000 by epoch 50, and generation (which has no future) produces samples such as "Wwww". Its "87.8 % novelty" is a symptom of this, not quality. | Notebook cell 11 log and cell 15 samples; `test_causality` | `LSTMGenerator`, a unidirectional LSTM. The BLSTM is kept and flagged (`causal = False`) |
| N-2 | `RNNAttention` takes a softmax over *all* time steps and multiplies the hidden states element-wise, with no weighted-sum context. So position *t* attends to future states. | Notebook cell 9; `test_causality` | `CausalAttentionRNN`: masked scaled dot-product attention over states 0..*t*, with a concatenated context [5] |
| N-3 | Novelty is computed as \|unique novel\| / N, which mixes a count of distinct items with a count of samples. When the samples repeat, novelty is understated. | Notebook cell 15 | Both are reported: the submitted formula, and novelty = share of *samples* not in training |
| N-4 | The markdown text contradicts the code: it says 1,000 names (the code uses 10,000), "3000 epochs" and "30,000 epochs" (the code uses 200) | Cells 3, 4, 10, 14 | Documented here. The notebooks are left unchanged |
| N-5 | Faker `en_IN` produced only 530 unique names. The other 9,470 come from a syllable generator, and some Faker names are Western (Charles, Jackson, Xavier). The data are mostly procedural, so "Indian names" is an overstatement. Faker is unseeded, so the file cannot be regenerated. | Notebook cell 5 output; `TrainingNames.txt` | `TrainingNames.txt` is committed and treated as the dataset; a test checks it against the notebook |

## 5. Industry Expectations and Improvements Implemented

| Expectation | Before | After |
|-------------|--------|-------|
| Reproducible runs | Unseeded, Colab-only, scraping at run time | Seeded scripts over committed data, deterministic gensim |
| Code structure | Two notebooks | `nlu` package (`text`, `word2vec`, `names`) with type hints and docstrings |
| Tests | None | 19 pytest tests, including a causality test |
| CI | None | GitHub Actions: Ruff, pytest, 1-epoch smoke runs of both scripts |
| Dependency management | `pip install` cells | `pyproject.toml` with extras (`word2vec`, `scrape`, `dev`) |
| Results as data | Printed cell output | `results/*/results.json` with settings, losses, metrics and samples |
| Honest evaluation | Chosen analogies; leaky models | Ablation, causality check, corrected metrics |
| Documentation | One-line README | README, SETUP, this report |

## 6. Testing and Evaluation

### 6.1 Method

The unit tests use small synthetic inputs: a two-topic toy corpus for Word2Vec and a few names for the generators. The **causality test** builds two inputs that differ only at position *t* + 1 and asserts that the logits at positions ≤ *t* are identical. The experiments use the committed data and seed 42 on CPU (8 cores).

### 6.2 Coverage

| Area | Tests |
|------|-------|
| Text | Corpus statistics match the notebook; cleaning rules; NLTK path; URL list (4) |
| Word2Vec | Vocabulary order and noise distribution; context windows; CBOW-NS and SG-NS learn topic structure; analogy search and OOV (5) |
| Names | Committed data; encoding and collation; causality for all five models; forward shapes; training and seeded generation; metrics (10) |

### 6.3 Results

**Tests.** `pytest`: 19 passed. `ruff check` and `ruff format --check`: clean.

**Word2Vec** (`results/word2vec/results.json`). The PyTorch losses fell from 3.08 to 1.15 (CBOW-NS, 8 s) and from 2.52 to 1.02 (SG-NS, 26 s) over 5 epochs. Top-1 analogy answers:

| Model | ug : btech :: pg | teaching : faculty :: student | iitj : institute :: phd |
|-------|------------------|-------------------------------|-------------------------|
| Submitted (gensim SG, multi-threaded) | pursues | either | mtech |
| gensim Skip-gram | revamped (pursues 2nd) | join | mtech |
| gensim CBOW | mba (mtech 2nd) | placements | tech |
| PyTorch CBOW-NS | pursues | achievements | objec |
| PyTorch SG-NS | pursues | faqs | mtech |
| gensim Skip-gram, no seed sentences | dcs | positions | mtech |
| gensim CBOW, no seed sentences | mba | corporate | tech |

Reading:

- "pursues" is the answer only when seed sentence 5 is present (W-2). Without it, the answers are unrelated (dcs, prob, sse).
- *teaching : faculty :: student* has no sensible answer for any model.
- *iitj : institute :: phd → mtech* holds for both Skip-gram models with and without the seed text. It is better explained by phd and mtech being close neighbours than by an analogy.
- The neighbours of "phd" are degree names for every model (mtech, btech, tech, mba). "exam" → "quiz" holds for both Skip-gram models. This is the clearest real semantic signal.

**Name generation** (`results/names/results.json`):

| Model | Causal | Final loss | Novelty | Diversity | Plausible | Samples |
|-------|:------:|-----------:|--------:|----------:|----------:|---------|
| Submitted notebook: Vanilla RNN | ✅ | – | 7.4 %\* | 76.0 % | – | Hareshinn, Meeraanakl, Charan |
| Submitted notebook: BLSTM | ❌ | 0.0000 | 87.8 %\* | 87.8 % | – | gibberish (e.g. "Wwww") |
| Submitted notebook: RNN + Attention | ❌ | – | 6.6 %\* | 69.6 % | – | |
| Vanilla RNN (re-run) | ✅ | 0.955 | 6.4 % | 81.4 % | 99.8 % | Charan, Urmi, Ekani, Yashiavth |
| BLSTM (re-run) | ❌ | 0.0000 | 100.0 % | 91.0 % | 61.4 % | Ccoo, Uyyy, Vivm, Wwwwwwwa |
| RNN + Attention (re-run) | ❌ | 0.685 | 8.2 % | 67.0 % | 100.0 % | Caleb, Urvashi, Darpan, Nachiket |
| LSTM (causal fix) | ✅ | 0.946 | 2.6 % | 79.6 % | 99.8 % | Chandresh, Omaja, Jagdish, Zarna |
| RNN + causal attention (fix) | ✅ | 0.962 | 7.2 % | 75.4 % | 99.6 % | Urishilla, Tanyeeakm, Gaurendraeshwar |

\* The submitted novelty formula is |unique novel| / N (issue N-3). The re-runs report the share of the 500 samples that are not training names. *Plausible* is the share of samples whose every character bigram occurs in the training names. All re-run rows come from `python scripts/name_generation.py` (200 epochs, 500 samples per model; about 2 h on an 8-core CPU), which writes `results/names/results.json`.

Reading:

- **N-1 confirmed by measurement.** The re-run BLSTM reaches a training loss of 0.0000, as in the submission. Its samples are 100 % "novel" but only 61.4 % bigram-plausible, against 99.8 % for the vanilla RNN, and degenerate ("Ccoo", "Wwwwwwwa"). The submitted 87.8 % novelty therefore measures leakage, not creativity.
- **N-2 confirmed by measurement.** The submitted RNN + attention ends at a loss of 0.685, well below the 0.955 of the causal vanilla RNN. Masking the attention to past positions (`CausalAttentionRNN`) brings the loss back to 0.962, level with the vanilla RNN, so the gap was future leakage, not a better model. The leakage is partial: the unmasked model still generates plausible names (100 %), but its diversity is the lowest of all models (67.0 %).
- The causal vanilla RNN is well-formed but conservative: 93.6 % of its samples are training names at temperature 0.7.
- The causal corrections (`LSTMGenerator`, `CausalAttentionRNN`) pass the causality test and produce well-formed names (99.8 % and 99.6 % plausible). The LSTM is the most conservative (2.6 % novel); causal attention is the most novel of the honest models (7.2 %), with longer compositions such as "Gaurendraeshwar". All three causal models end between 0.946 and 0.962, so at this model size the remaining loss reflects the data rather than the architecture.

## 7. Deployment

Not deployed. The deliverable is a set of trained-and-measured results, not a service. A demo would need a server holding PyTorch, which fits the free Vercel tier badly (serverless size limits) and the free Render tier badly (512 MB RAM, cold starts). It would also show the models' samples, which `results/names/results.json` already lists.

## 8. Limitations and Future Work

- **Embedding evaluation.** Three hand-picked analogies on a 148k-token corpus cannot measure embedding quality. A small domain test set (degree, department and role relations) fixed before training would.
- **Corpus.** The website has changed since submission. `corpus.txt` is the only faithful copy, and the URL fix (W-1) only affects future scrapes.
- **Name data.** Mostly procedural (N-5), so the models learn a syllable generator more than real names. A curated, licensed list would make novelty meaningful.
- **Metrics.** Novelty and diversity reward random strings. Bigram plausibility is a crude guard; held-out perplexity and human judgement would be better.
- **Single seed.** All measurements use seed 42. Several seeds with intervals would show how stable the analogy answers are, and the gensim Skip-gram top-2 suggests they are fragile.

## References

1. T. Mikolov, K. Chen, G. Corrado, J. Dean, "Efficient Estimation of Word Representations in Vector Space," *ICLR Workshop*, 2013.
2. T. Mikolov, I. Sutskever, K. Chen, G. Corrado, J. Dean, "Distributed Representations of Words and Phrases and their Compositionality," *NeurIPS*, 2013.
3. O. Levy, Y. Goldberg, "Linguistic Regularities in Sparse and Explicit Word Representations," *CoNLL*, 2014.
4. A. Karpathy, J. Johnson, L. Fei-Fei, "Visualizing and Understanding Recurrent Networks," *ICLR Workshop*, 2016.
5. M.-T. Luong, H. Pham, C. D. Manning, "Effective Approaches to Attention-based Neural Machine Translation," *EMNLP*, 2015.
6. R. Řehůřek, P. Sojka, "Software Framework for Topic Modelling with Large Corpora," *LREC Workshop*, 2010 (gensim).
7. L. van der Maaten, G. Hinton, "Visualizing Data using t-SNE," *JMLR*, 9, 2008.
