import numpy as np
import pytest
import torch

from nlu.word2vec import CBOWNS, SkipGramNS, Vocab, context_windows, most_similar, skipgram_pairs, train_ns


@pytest.fixture
def toy():
    # two "topics" whose words only co-occur within the topic
    rng = np.random.default_rng(0)
    a, b = ["cat", "dog", "pet", "fur", "paw"], ["car", "road", "tyre", "fuel", "gear"]
    sents = [list(rng.choice(a if i % 2 else b, size=8)) for i in range(400)]
    return sents, a, b


def test_vocab_orders_by_frequency_and_noise_sums_to_one():
    v = Vocab.build([["b", "a", "a"], ["c", "a", "b"]])
    assert v.words == ["a", "b", "c"] and v.counts.tolist() == [3, 2, 1]
    noise = v.noise_distribution()
    assert noise.sum().item() == pytest.approx(1.0)
    assert noise[0] / noise[2] == pytest.approx(3**0.75, rel=1e-5)


def test_context_windows_match_notebook_definition():
    v = Vocab.build([list("abcdefg")])
    ctx, tgt = context_windows([list("abcdefg")], v, window=2)
    # targets at positions 2..4 only (full windows), contexts = 2 left + 2 right
    assert [v.words[i] for i in tgt] == ["c", "d", "e"]
    assert [v.words[i] for i in ctx[0]] == ["a", "b", "d", "e"]
    centres, words = skipgram_pairs(ctx, tgt)
    assert len(centres) == len(words) == 12
    assert v.words[centres[0]] == "c" and v.words[words[0]] == "a"


@pytest.mark.parametrize("cls", [SkipGramNS, CBOWNS])
def test_models_learn_topic_structure(toy, cls):
    sents, a, b = toy
    vocab = Vocab.build(sents)
    ctx, tgt = context_windows(sents, vocab, window=2)
    x, y = (ctx, tgt) if cls is CBOWNS else skipgram_pairs(ctx, tgt)
    torch.manual_seed(0)
    model = cls(len(vocab), 16)
    losses = train_ns(model, x, y, vocab.noise_distribution(), epochs=8, batch_size=256, lr=0.02, seed=0)
    assert losses[-1] < losses[0]
    neighbours = [w for w, _ in most_similar(model.vectors, vocab, ["cat"], topn=3)]
    assert set(neighbours) <= set(a) - {"cat"}


def test_most_similar_analogy_and_oov():
    vocab = Vocab(["king", "man", "woman", "queen", "apple"], np.ones(5, dtype=np.int64))
    vec = np.array([[1, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 1], [-1, -1, -1]], dtype=float)
    assert most_similar(vec, vocab, ["king", "woman"], ["man"], topn=1)[0][0] == "queen"
    assert most_similar(vec, vocab, ["unknown"]) is None
