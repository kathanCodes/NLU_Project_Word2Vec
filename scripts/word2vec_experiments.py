"""Question 1: train gensim and from-scratch Word2Vec on corpus.txt and run the semantic probes.

Writes ``results/word2vec/results.json`` (and t-SNE plots with ``--plots``).
Also runs an ablation without the 9 hand-written seed sentences that the
notebook prepended "to guarantee analogy relationships exist" (issue W-2).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from nlu.text import corpus_stats, load_corpus
from nlu.word2vec import CBOWNS, SkipGramNS, Vocab, context_windows, most_similar, skipgram_pairs, train_ns

SEED_LINES = 9  # corpus.txt lines 1-9 are the notebook's synthetic base text
PROBE_WORDS = ["research", "student", "phd", "exam"]
ANALOGIES = [  # (a, b, c): a : b :: c : ?   ->  b - a + c
    ("ug", "btech", "pg"),
    ("teaching", "faculty", "student"),
    ("iitj", "institute", "phd"),
]


def gensim_models(sentences, seed):
    from gensim.models import Word2Vec

    common = dict(vector_size=100, window=5, min_count=1, negative=5, epochs=20, seed=seed, workers=1)
    return {
        "gensim CBOW": Word2Vec(sentences, sg=0, **common),
        "gensim Skip-gram": Word2Vec(sentences, sg=1, **common),
    }


def probe_gensim(model):
    out = {"neighbours": {}, "analogies": {}}
    for w in PROBE_WORDS:
        out["neighbours"][w] = (
            [(x, round(s, 4)) for x, s in model.wv.most_similar(w, topn=5)] if w in model.wv else None
        )
    for a, b, c in ANALOGIES:
        key = f"{a} : {b} :: {c} : ?"
        try:
            out["analogies"][key] = [(x, round(s, 4)) for x, s in model.wv.most_similar([b, c], [a], topn=3)]
        except KeyError:
            out["analogies"][key] = None
    return out


def probe_vectors(vectors, vocab):
    out = {"neighbours": {}, "analogies": {}}
    for w in PROBE_WORDS:
        res = most_similar(vectors, vocab, [w], topn=5)
        out["neighbours"][w] = [(x, round(s, 4)) for x, s in res] if res else None
    for a, b, c in ANALOGIES:
        res = most_similar(vectors, vocab, [b, c], [a], topn=3)
        out["analogies"][f"{a} : {b} :: {c} : ?"] = [(x, round(s, 4)) for x, s in res] if res else None
    return out


def tsne_plot(words, vectors, title, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    xy = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(np.asarray(vectors))
    plt.figure(figsize=(14, 10))
    plt.scatter(xy[:, 0], xy[:, 1], edgecolors="k", c="skyblue", s=50)
    for w, (x, y) in zip(words, xy, strict=True):
        plt.text(x + 0.5, y + 0.5, w, fontsize=9, alpha=0.75)
    plt.title(title)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.savefig(path, dpi=110, bbox_inches="tight")
    plt.close()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", default="corpus.txt")
    p.add_argument("--out", default="results/word2vec")
    p.add_argument("--epochs", type=int, default=5, help="epochs for the PyTorch models")
    p.add_argument("--dim", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-gensim", action="store_true")
    p.add_argument("--plots", action="store_true", help="save t-SNE plots of the 150 most frequent words")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sentences = load_corpus(args.corpus)
    stats = corpus_stats(sentences)
    results = {"corpus": stats.__dict__, "models": {}, "ablation_without_seed_sentences": {}}
    print(f"Corpus: {stats.sentences} sentences, {stats.tokens} tokens, {stats.vocabulary} types")

    if not args.skip_gensim:
        for name, model in gensim_models(sentences, args.seed).items():
            results["models"][name] = probe_gensim(model)
            if args.plots:
                words = model.wv.index_to_key[:150]
                tsne_plot(words, [model.wv[w] for w in words], f"t-SNE {name}", out / f"tsne_{name.split()[-1]}.png")
        for name, model in gensim_models(sentences[SEED_LINES:], args.seed).items():
            results["ablation_without_seed_sentences"][name] = probe_gensim(model)["analogies"]
        print("gensim models trained (full corpus and without seed sentences)")

    vocab = Vocab.build(sentences)
    contexts, targets = context_windows(sentences, vocab, window=2)
    centres, ctx_words = skipgram_pairs(contexts, targets)
    noise = vocab.noise_distribution()
    print(f"PyTorch data: {len(targets)} CBOW windows, {len(centres)} skip-gram pairs")
    for name, cls, x, y in [
        ("PyTorch CBOW-NS", CBOWNS, contexts, targets),
        ("PyTorch Skip-gram-NS", SkipGramNS, centres, ctx_words),
    ]:
        t0 = time.time()
        model = cls(len(vocab), args.dim)
        losses = train_ns(model, x, y, noise, epochs=args.epochs, seed=args.seed)
        results["models"][name] = {
            **probe_vectors(model.vectors, vocab),
            "loss_per_epoch": [round(v, 4) for v in losses],
            "train_seconds": round(time.time() - t0, 1),
        }
        print(f"{name}: loss {losses[0]:.3f} -> {losses[-1]:.3f} in {time.time() - t0:.0f}s")

    (out / "results.json").write_text(json.dumps(results, indent=2))
    for name, r in results["models"].items():
        print(f"\n[{name}]")
        for k, v in r["analogies"].items():
            print(f"  {k:<32} {v[0][0] if v else 'OOV'}")
    print(f"\nWritten {out / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
