from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from nlu.names import (
    BLSTM,
    MODELS,
    CausalAttentionRNN,
    CharVocab,
    LSTMGenerator,
    NameDataset,
    RNNAttention,
    VanillaRNN,
    generate,
    generation_metrics,
    load_names,
    make_collate,
    submitted_metrics,
    train_model,
)

ROOT = Path(__file__).resolve().parents[1]


def test_committed_names_match_notebook():
    names = load_names(ROOT / "TrainingNames.txt")
    vocab = CharVocab.build(names)
    assert len(names) == 10000 and len(set(names)) == 10000
    assert len(vocab) == 29 and vocab.tokens[:4] == ["<PAD>", "<SOS>", "<EOS>", "A"]


def test_encoding_and_collate():
    vocab = CharVocab.build(["AB", "C"])
    x, y = vocab.encode("AB")
    assert [vocab.tokens[i] for i in x] == ["<SOS>", "A", "B"]
    assert [vocab.tokens[i] for i in y] == ["A", "B", "<EOS>"]
    px, py = make_collate(vocab.pad)([NameDataset(["AB", "C"], vocab)[i] for i in range(2)])
    assert px.shape == py.shape == (2, 3) and px[1, 2] == vocab.pad


def _future_changes_past(model, vocab_size=10, t=6, cut=3) -> bool:
    torch.manual_seed(0)
    model.eval()
    x = torch.randint(3, vocab_size, (2, t))
    x2 = x.clone()
    x2[:, cut:] = torch.randint(3, vocab_size, (2, t - cut))
    with torch.no_grad():
        a, _ = model(x)
        b, _ = model(x2)
    return not torch.allclose(a[:, :cut], b[:, :cut], atol=1e-6)


@pytest.mark.parametrize(
    ("cls", "leaks"),
    [(VanillaRNN, False), (LSTMGenerator, False), (CausalAttentionRNN, False), (BLSTM, True), (RNNAttention, True)],
)
def test_causality(cls, leaks):
    """Outputs at positions < t must not depend on inputs at >= t for a generator."""
    model = cls(10, 8, 16, 1)
    assert _future_changes_past(model) is leaks
    assert model.causal is (not leaks)


def test_all_models_forward_shapes():
    for cls in MODELS.values():
        out, _ = cls(12, 8, 16, 2)(torch.randint(0, 12, (3, 5)))
        assert out.shape == (3, 5, 12)


def test_training_reduces_loss_and_generation_is_seeded():
    names = ["ANA", "ANIL", "ANITA", "ANU", "ARUN", "ASHA"] * 20
    vocab = CharVocab.build(names)
    loader = DataLoader(NameDataset(names, vocab), batch_size=32, shuffle=True, collate_fn=make_collate(vocab.pad))
    torch.manual_seed(0)
    model = VanillaRNN(len(vocab), 16, 32, 1, pad=vocab.pad)
    losses = train_model(model, loader, len(vocab), vocab.pad, epochs=30, lr=0.01)
    assert losses[-1] < losses[0] * 0.6
    a = generate(model, vocab, num_names=20, seed=1, min_len=3)
    b = generate(model, vocab, num_names=20, seed=1, min_len=3)
    assert a == b and all(len(n) >= 3 for n in a)


def test_metrics():
    training = ["ANA", "ARUN"]
    samples = ["Ana", "Ana", "Ravi", "Zzz"]
    m = generation_metrics(samples, training)
    assert m.diversity == pytest.approx(3 / 4)
    assert m.novelty == pytest.approx(2 / 4)  # Ravi, Zzz (duplicates of Ana are not novel)
    assert m.novel_unique == pytest.approx(2 / 3)
    assert m.plausible == pytest.approx(2 / 4)  # "ana" twice; "ravi"/"zzz" contain unseen bigrams
    nov, div = submitted_metrics([s.lower() for s in samples], {"ana", "arun"})
    assert (nov, div) == (pytest.approx(2 / 4), pytest.approx(3 / 4))
    assert generation_metrics([], training).samples == 0
