"""Character-level name generation (Question 2).

``VanillaRNN``, ``BLSTM`` and ``RNNAttention`` reproduce the submitted
architectures. Two of them are not valid autoregressive models (issues N-1, N-2):

* ``BLSTM``: the backward LSTM reads characters *after* position t, which are the
  targets being predicted, so training loss collapses to ~0 by copying and
  generation (where the future is absent) produces noise.
* ``RNNAttention``: the softmax runs over the whole sequence, so position t's
  weight depends on future positions, and the "context" is ``h_t`` scaled by its
  own weight rather than a weighted sum of earlier states.

``LSTMGenerator`` and ``CausalAttentionRNN`` are the corrected counterparts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

PAD, SOS, EOS = "<PAD>", "<SOS>", "<EOS>"


@dataclass
class CharVocab:
    tokens: list[str]

    @classmethod
    def build(cls, names: list[str]) -> CharVocab:
        """Special tokens followed by the sorted character set (as in the notebook)."""
        return cls([PAD, SOS, EOS] + sorted(set("".join(names))))

    def __post_init__(self):
        self.index = {t: i for i, t in enumerate(self.tokens)}

    def __len__(self) -> int:
        return len(self.tokens)

    @property
    def pad(self) -> int:
        return self.index[PAD]

    def encode(self, name: str) -> tuple[list[int], list[int]]:
        x = [self.index[SOS]] + [self.index[c] for c in name]
        y = [self.index[c] for c in name] + [self.index[EOS]]
        return x, y


def load_names(path) -> list[str]:
    """Upper-cased names, one per line (the notebook's preprocessing)."""
    with open(path, encoding="utf-8") as fh:
        return [line.strip().upper() for line in fh if line.strip()]


class NameDataset(Dataset):
    def __init__(self, names: list[str], vocab: CharVocab):
        self.items = [vocab.encode(n) for n in names]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx):
        x, y = self.items[idx]
        return torch.tensor(x), torch.tensor(y)


def make_collate(pad: int):
    def collate(batch):
        xs, ys = zip(*batch, strict=True)
        width = max(len(x) for x in xs)
        px = torch.full((len(xs), width), pad, dtype=torch.long)
        py = torch.full((len(ys), width), pad, dtype=torch.long)
        for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
            px[i, : len(x)] = x
            py[i, : len(y)] = y
        return px, py

    return collate


class VanillaRNN(nn.Module):
    causal = True

    def __init__(self, vocab_size, embed_size, hidden_size, num_layers, pad=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=pad)
        self.rnn = nn.RNN(embed_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden=None):
        out, hidden = self.rnn(self.embedding(x), hidden)
        return self.fc(out), hidden


class BLSTM(nn.Module):
    """As submitted. NOT causal: do not use for generation (issue N-1)."""

    causal = False

    def __init__(self, vocab_size, embed_size, hidden_size, num_layers, pad=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=pad)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_size * 2, vocab_size)

    def forward(self, x, hidden=None):
        out, hidden = self.lstm(self.embedding(x), hidden)
        return self.fc(out), hidden


class RNNAttention(nn.Module):
    """As submitted. Softmax over all positions leaks the future (issue N-2)."""

    causal = False

    def __init__(self, vocab_size, embed_size, hidden_size, num_layers, pad=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=pad)
        self.rnn = nn.RNN(embed_size, hidden_size, num_layers, batch_first=True)
        self.attention_weights = nn.Linear(hidden_size, 1)
        self.fc = nn.Linear(hidden_size * 2, vocab_size)

    def forward(self, x, hidden=None):
        rnn_out, hidden = self.rnn(self.embedding(x), hidden)
        attn = torch.softmax(self.attention_weights(rnn_out), dim=1)
        combined = torch.cat((rnn_out, rnn_out * attn), dim=2)
        return self.fc(combined), hidden


class LSTMGenerator(nn.Module):
    """Unidirectional LSTM: the causal replacement for ``BLSTM``."""

    causal = True

    def __init__(self, vocab_size, embed_size, hidden_size, num_layers, pad=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=pad)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, hidden=None):
        out, hidden = self.lstm(self.embedding(x), hidden)
        return self.fc(out), hidden


class CausalAttentionRNN(nn.Module):
    """RNN with masked dot-product self-attention over states 0..t (Luong-style concat)."""

    causal = True

    def __init__(self, vocab_size, embed_size, hidden_size, num_layers, pad=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=pad)
        self.rnn = nn.RNN(embed_size, hidden_size, num_layers, batch_first=True)
        self.query = nn.Linear(hidden_size, hidden_size, bias=False)
        self.fc = nn.Linear(hidden_size * 2, vocab_size)
        self.scale = hidden_size**-0.5

    def forward(self, x, hidden=None):
        h, hidden = self.rnn(self.embedding(x), hidden)  # [B, T, H]
        scores = torch.bmm(self.query(h), h.transpose(1, 2)) * self.scale  # [B, T, T]
        t = h.size(1)
        future = torch.triu(torch.ones(t, t, dtype=torch.bool, device=h.device), diagonal=1)
        weights = torch.softmax(scores.masked_fill(future, float("-inf")), dim=-1)
        context = torch.bmm(weights, h)
        return self.fc(torch.cat((h, context), dim=2)), hidden


MODELS = {
    "Vanilla RNN": VanillaRNN,
    "BLSTM (submitted)": BLSTM,
    "RNN + Attention (submitted)": RNNAttention,
    "LSTM (causal)": LSTMGenerator,
    "RNN + causal attention": CausalAttentionRNN,
}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_model(model, loader, vocab_size, pad, epochs, lr=1e-3, device="cpu", log_every=0) -> list[float]:
    """Adam + cross-entropy (PAD ignored) + gradient clipping at 5, as in the notebook."""
    model.to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=pad)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out, _ = model(x)
            loss = criterion(out.reshape(-1, vocab_size), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5)
            opt.step()
            total += loss.item()
        history.append(total / len(loader))
        if log_every and ((epoch + 1) % log_every == 0 or epoch == 0):
            print(f"  epoch {epoch + 1}/{epochs}  loss {history[-1]:.4f}", flush=True)
    return history


@torch.no_grad()
def generate(model, vocab: CharVocab, num_names=500, max_len=15, temperature=1.0, min_len=4, seed=42, device="cpu"):
    """Notebook sampler: ``<SOS>`` + random first letter, EOS banned until ``min_len``."""
    rng = np.random.default_rng(seed)
    model.eval()
    letters = [t for t in vocab.tokens if t not in (PAD, SOS, EOS)]
    eos = vocab.index[EOS]
    names = []
    for _ in range(num_names):
        start = letters[rng.integers(len(letters))]
        seq = [vocab.index[SOS], vocab.index[start]]
        name = start
        for _ in range(max_len - 1):
            logits = model(torch.tensor([seq], device=device))[0][0, -1] / temperature
            if len(name) < min_len:
                logits[eos] = -float("inf")
            probs = torch.softmax(logits, 0).double().cpu().numpy()
            nxt = int(rng.choice(len(vocab), p=probs / probs.sum()))
            if nxt == eos:
                break
            if vocab.tokens[nxt] not in (PAD, SOS):
                name += vocab.tokens[nxt]
            seq.append(nxt)
        if len(name) > 2:
            names.append(name.capitalize())
    return names


def submitted_metrics(samples: list[str], training: set[str]) -> tuple[float, float]:
    """Exactly the notebook's formulas: novelty = |unique novel| / N, diversity = |unique| / N."""
    if not samples:
        return 0.0, 0.0
    unique = set(samples)
    return len([s for s in unique if s not in training]) / len(samples), len(unique) / len(samples)


@dataclass(frozen=True)
class GenerationMetrics:
    samples: int
    diversity: float  # unique / total
    novelty: float  # samples not in training / total (duplicates counted)
    novel_unique: float  # unique novel / unique
    mean_length: float
    plausible: float  # share whose character bigrams all occur in the training names


def generation_metrics(samples: list[str], training_names: list[str]) -> GenerationMetrics:
    train = {n.lower() for n in training_names}
    bigrams = {n[i : i + 2] for n in train for i in range(len(n) - 1)}
    s = [x.lower() for x in samples]
    if not s:
        return GenerationMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0)
    unique = set(s)
    plausible = sum(all(w[i : i + 2] in bigrams for i in range(len(w) - 1)) for w in s) / len(s)
    return GenerationMetrics(
        samples=len(s),
        diversity=len(unique) / len(s),
        novelty=sum(w not in train for w in s) / len(s),
        novel_unique=sum(w not in train for w in unique) / len(unique),
        mean_length=float(np.mean([len(w) for w in s])),
        plausible=plausible,
    )
