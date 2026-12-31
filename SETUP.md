# Setup and running

## Prerequisites

| Requirement | Notes |
|-------------|-------|
| Python 3.10 – 3.13 | gensim 4.4 has no Python 3.14 wheel yet. The submitted notebooks ran on Python 3.12 (Colab / Kaggle) |
| PyTorch 2.x | CPU is enough: Word2Vec takes about a minute; the five name models take 1–2 h together at 200 epochs |
| Disk | Under 1 GB including PyTorch (CPU build) |

## Install

```bash
git clone https://github.com/kathanCodes/NLU_Project_Word2Vec.git
cd NLU_Project_Word2Vec
python3.12 -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build
pip install -e ".[dev,word2vec]"
python -m nltk.downloader punkt_tab stopwords                 # only for nlu.text.clean_sentences
```

Optional extras: `pip install -e ".[scrape]"` adds BeautifulSoup, pypdf and wordcloud, which you need only to rebuild the corpus.

## Run the experiments

The scripts start from the committed data, so no scraping or PDFs are needed.

```bash
# Question 1: gensim CBOW/Skip-gram + PyTorch CBOW-NS/Skip-gram-NS, neighbours, analogies,
#             and the ablation without the 9 seed sentences (about 1 min on CPU)
python scripts/word2vec_experiments.py --plots          # → results/word2vec/results.json, tsne_*.png

# Question 2: 5 character-level models × 200 epochs, 500 samples each (1–2 h on an 8-core CPU; the BLSTM is the slowest)
python scripts/name_generation.py                       # → results/names/results.json
python scripts/name_generation.py --epochs 20 --models "Vanilla RNN" "LSTM (causal)"   # quick run
```

| Option | Script | Default | Meaning |
|--------|--------|---------|---------|
| `--corpus`, `--names` | both | `corpus.txt`, `TrainingNames.txt` | Input data |
| `--out` | both | `results/word2vec`, `results/names` | Output folder |
| `--epochs` | both | 5 (PyTorch Word2Vec), 200 (names) | Training epochs |
| `--seed` | both | 42 | Seeds PyTorch, the data order, negative sampling and the sampler; gensim uses `workers=1` so runs are deterministic |
| `--dim` | word2vec | 100 | Embedding size of the PyTorch models |
| `--skip-gensim`, `--plots` | word2vec | off | Skip gensim; save t-SNE plots |
| `--samples`, `--models` | names | 500, all five | Samples per model; which models to train |

## Notebooks

`NLU_Question_1.ipynb` and `NLU_Question_2.ipynb` are the submitted notebooks, with their outputs. To rerun them:

- **Question 1** scrapes iitj.ac.in and reads nine PDFs from `/content/` that are not in this repository. Its result therefore depends on the website's state on the day it runs. Use `corpus.txt`, the exact cleaned corpus of the submitted run, through the script instead.
- **Question 2** regenerates `TrainingNames.txt` with Faker, which is unseeded. Skip cell 5 to keep the committed file.

## Library

```python
from nlu.text import load_corpus
from nlu.word2vec import Vocab, context_windows, skipgram_pairs, SkipGramNS, train_ns, most_similar

sents = load_corpus("corpus.txt")
vocab = Vocab.build(sents)
ctx, tgt = context_windows(sents, vocab, window=2)
centres, contexts = skipgram_pairs(ctx, tgt)
model = SkipGramNS(len(vocab), 100)
train_ns(model, centres, contexts, vocab.noise_distribution(), epochs=5)
most_similar(model.vectors, vocab, ["btech", "pg"], ["ug"], topn=3)
```

## Tests and lint

```bash
pytest                         # 19 tests, about 5 s
ruff check . && ruff format --check .
```

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `Failed to build gensim` | Use Python 3.12 or 3.13 (no 3.14 wheel yet) |
| `LookupError: Resource punkt_tab not found` | `python -m nltk.downloader punkt_tab stopwords` |
| Name training is slow | Use `--epochs 20`, `--models …`, or a GPU (picked up automatically) |
| Results differ slightly from `results/` | Different PyTorch versions or a GPU change the floating-point order; the seeds fix everything else |
