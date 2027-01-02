# Word2Vec on IIT Jodhpur Text and Character-Level Name Generation

[![CI](https://github.com/kathanCodes/NLU_Project_Word2Vec/actions/workflows/ci.yml/badge.svg)](https://github.com/kathanCodes/NLU_Project_Word2Vec/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-3776ab)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Coursework](https://img.shields.io/badge/type-coursework-6c757d)

Natural Language Understanding coursework (Kathan Zula, B23CM1063), in two parts:

1. **Question 1: word embeddings.** Scrape and clean text from iitj.ac.in and academic-regulation PDFs. Train CBOW and Skip-gram Word2Vec with gensim and from scratch in PyTorch, then study nearest neighbours, analogies and t-SNE plots.
2. **Question 2: name generation.** Train character-level generators (vanilla RNN, bidirectional LSTM, RNN with attention) on 10,000 Indian names and compare novelty and diversity.

> **About this repository.** The submitted notebooks, [`NLU_Question_1.ipynb`](NLU_Question_1.ipynb) and [`NLU_Question_2.ipynb`](NLU_Question_2.ipynb), **are kept exactly as submitted, outputs included**. The repository adds `nlu`, a tested package that reimplements both questions from the committed data (`corpus.txt`, `TrainingNames.txt`), and two seeded experiment scripts. These fix the defects found in review and re-measure the results. [docs/REPORT.md](docs/REPORT.md) explains which submitted findings still hold. Two do not: the headline analogy *ug : btech :: pg → pursues* comes from hand-written seed sentences, and the BLSTM's 87.8 % novelty comes from a model that sees the future.

## Features

| Area | What it does | Status |
|------|--------------|--------|
| Corpus | 24 iitj.ac.in pages (four of which were merged into one invalid URL in the submitted run) and 9 PDFs → 9,548 sentences, 148,499 tokens, 12,731 types (`corpus.txt`) | ✅ committed; `nlu.text` rebuilds it, with the notebook's URL list fixed |
| gensim Word2Vec | CBOW and Skip-gram (dim 100, window 5, 5 negatives, 20 epochs), seeded and deterministic | ✅ `scripts/word2vec_experiments.py` |
| PyTorch Word2Vec | CBOW and Skip-gram with negative sampling (unigram^0.75 noise), batched, over the **full** corpus | ✅ `nlu.word2vec`, trains in 8 s and 26 s on CPU |
| Semantic analysis | Top-5 neighbours, 3CosAdd analogies for every model, t-SNE plots | ✅ `results/word2vec/` |
| Seed-text ablation | Retrains gensim without the 9 hand-written seed sentences | ✅ shows "pursues" depends on them |
| Name models | Vanilla RNN, BLSTM and RNN + attention as submitted, plus causal LSTM and causal-attention corrections | ✅ `nlu.names` |
| Evaluation | Submitted novelty/diversity formulas, plus corrected novelty, novel-unique, mean length and bigram plausibility | ✅ `scripts/name_generation.py` → `results/names/` |
| Causality check | A test proves which models can see future characters | ✅ `tests/test_names.py` |

## Results at a glance

**Word2Vec.** The analogy *ug : btech :: pg : ?* (3CosAdd, top-1) for each model:

| Model | Full corpus | Without the 9 seed sentences |
|-------|-------------|------------------------------|
| Submitted notebook (gensim Skip-gram, multi-threaded) | pursues (0.823) | – |
| gensim Skip-gram (seed 42) | revamped, then **pursues** | dcs, prob, sse |
| gensim CBOW (seed 42) | mba, then mtech, phd | mba, applicant, years |
| PyTorch CBOW-NS | **pursues** | – |
| PyTorch Skip-gram-NS | **pursues** | – |

In the submission, "pursues" appears in exactly one corpus line: seed sentence 5, which was written to make the analogy work. Once the seed sentences are removed, it is no longer an answer for any model. The robust semantic finding is the degree cluster (phd ≈ mtech ≈ btech ≈ mba), which every model recovers.

**Name generation** (200 epochs, 500 samples, seed 42; `results/names/results.json`):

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

The BLSTM's "novelty" is an artefact. It trains to a loss of exactly 0 because it reads the answer, and at generation time, with no future to read, it produces strings such as "Wwwwwwwa", of which only 61 % are even bigram-plausible. The vanilla RNN is causal and well-formed, but it mostly reproduces training names (6 % novel).

## Tech stack

Python · PyTorch · gensim · NLTK · scikit-learn (t-SNE) · Matplotlib · requests / BeautifulSoup / pypdf (corpus building) · pytest · Ruff · GitHub Actions

## Architecture

```mermaid
flowchart LR
  subgraph Q1 [Question 1: Word2Vec]
    W[iitj.ac.in pages + PDFs] -->|nlu.text| C[corpus.txt<br/>9,548 sentences]
    C --> G[gensim CBOW / Skip-gram]
    C -->|nlu.word2vec| P[PyTorch CBOW-NS / SG-NS]
    G --> E[neighbours · analogies · t-SNE]
    P --> E
    C -->|drop seed lines 1-9| A[ablation]
  end
  subgraph Q2 [Question 2: names]
    N[TrainingNames.txt<br/>10,000 names] -->|nlu.names| M[RNN · BLSTM · RNN+Attn<br/>LSTM · causal attention]
    M --> S[seeded sampler] --> V[novelty · diversity · plausibility]
  end
```

## Quick start

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,word2vec]"
python -m nltk.downloader punkt_tab stopwords
pytest                                              # 19 tests

python scripts/word2vec_experiments.py --plots      # about 1 min
python scripts/name_generation.py --epochs 20       # quick run; 200 epochs takes 1–2 h on an 8-core CPU
```

All options, the notebooks and troubleshooting are covered in [SETUP.md](SETUP.md).

## Project structure

```
.
├── NLU_Question_1.ipynb          # submitted: scraping, cleaning, Word2Vec, analysis (outputs unchanged)
├── NLU_Question_2.ipynb          # submitted: dataset, three generators, evaluation (outputs unchanged)
├── corpus.txt                    # cleaned corpus of the submitted run (lines 1-9: seed sentences)
├── TrainingNames.txt             # the 10,000 training names
├── src/nlu/
│   ├── text.py                   # source URLs, cleaning, corpus loading and statistics
│   ├── word2vec.py               # vocabulary, noise distribution, CBOW-NS / SG-NS, analogies
│   └── names.py                  # char vocabulary, five generators, training, sampler, metrics
├── scripts/
│   ├── word2vec_experiments.py   # → results/word2vec/results.json, tsne_*.png
│   └── name_generation.py        # → results/names/results.json
├── results/                      # measured outputs of the scripts (seed 42)
├── tests/                        # 19 tests
├── docs/REPORT.md                # academic review report
├── SETUP.md                      # how to run
├── pyproject.toml                # package, extras, Ruff and pytest config
└── .github/workflows/ci.yml
```

## Testing

- **Data parity:** the committed corpus and names match the statistics printed in the notebooks (9,548 / 148,499 / 12,731; 10,000 names).
- **Word2Vec:** frequency-ordered vocabulary, a noise distribution that sums to 1, context windows identical to the notebook's definition, both models separating two topics on a toy corpus, and analogy search that excludes inputs and handles unknown words.
- **Names:** encoding and padding, forward shapes for all five models, loss decreasing, seeded sampling being reproducible, metric formulas, and a **causality test**. Changing character *t + 1* must not change the prediction at position *t*. The submitted BLSTM and RNN + attention fail this test (it is expected to fail for them); the corrections pass it.

CI runs Ruff, pytest and 1-epoch smoke runs of both scripts on Python 3.12 with CPU PyTorch.

## Deployment

Not deployed. This is an offline training and analysis project, and its output is the measured results and figures. A web demo would need a server holding PyTorch, which does not fit the free Vercel or Render tiers well, and would add nothing to the assessment. See [docs/REPORT.md §7](docs/REPORT.md#7-deployment).

## Roadmap

- Evaluate embeddings on a held-out analogy and similarity set built *before* training, rather than on a few chosen analogies.
- Rebuild the name dataset from a curated source of Indian names with a documented licence, instead of mostly procedural names.
- Report held-out per-character perplexity for the name models, alongside the sample-based metrics.

## Documentation

- [SETUP.md](SETUP.md): installation, scripts and options, notebooks, troubleshooting
- [docs/REPORT.md](docs/REPORT.md) ([PDF](docs/REPORT.pdf)): features, issues and resolutions, industry expectations, testing, limitations

## Licence and use

This is university coursework, submitted for Natural Language Understanding. No open-source licence is granted. The corpus was scraped from public iitj.ac.in pages and documents, and their copyright stays with IIT Jodhpur.

## Author

Kathan Zula (B23CM1063) · GitHub [@kathanCodes](https://github.com/kathanCodes)
