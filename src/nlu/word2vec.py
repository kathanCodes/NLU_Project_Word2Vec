"""Word2Vec from scratch in PyTorch (Question 1, Task 2), batched and with unigram^0.75 negatives.

The notebook trained one example at a time on the first 3,000 pairs, used a
full-softmax CBOW over 12,731 words and drew negatives uniformly; these
implementations follow Mikolov et al. (2013) and train on every pair.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Vocab:
    words: list[str]
    counts: np.ndarray

    @classmethod
    def build(cls, sentences: list[list[str]], min_count: int = 1) -> Vocab:
        counter = Counter(t for s in sentences for t in s)
        items = sorted((w for w, c in counter.items() if c >= min_count), key=lambda w: (-counter[w], w))
        return cls(items, np.array([counter[w] for w in items], dtype=np.int64))

    def __post_init__(self):
        self.index = {w: i for i, w in enumerate(self.words)}

    def __len__(self) -> int:
        return len(self.words)

    def noise_distribution(self, power: float = 0.75) -> torch.Tensor:
        p = self.counts.astype(np.float64) ** power
        return torch.tensor(p / p.sum(), dtype=torch.float32)


def context_windows(sentences: list[list[str]], vocab: Vocab, window: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Full symmetric windows, as in the notebook: returns ``contexts[N, 2w]`` and ``targets[N]``."""
    ctx, tgt = [], []
    for sent in sentences:
        ids = [vocab.index[t] for t in sent if t in vocab.index]
        for i in range(window, len(ids) - window):
            ctx.append(ids[i - window : i] + ids[i + 1 : i + window + 1])
            tgt.append(ids[i])
    if not tgt:
        return np.empty((0, 2 * window), np.int64), np.empty(0, np.int64)
    return np.array(ctx, dtype=np.int64), np.array(tgt, dtype=np.int64)


def skipgram_pairs(contexts: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(centre, context) pairs: every context word of every window."""
    centres = np.repeat(targets, contexts.shape[1])
    return centres, contexts.reshape(-1)


class SkipGramNS(nn.Module):
    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        self.in_embed = nn.Embedding(vocab_size, dim)
        self.out_embed = nn.Embedding(vocab_size, dim)
        nn.init.uniform_(self.in_embed.weight, -0.5 / dim, 0.5 / dim)
        nn.init.zeros_(self.out_embed.weight)

    def forward(self, centre: torch.Tensor, context: torch.Tensor, negatives: torch.Tensor) -> torch.Tensor:
        v = self.in_embed(centre)  # [B, D]
        pos = (v * self.out_embed(context)).sum(-1)  # [B]
        neg = torch.bmm(self.out_embed(negatives), v.unsqueeze(-1)).squeeze(-1)  # [B, K]
        return -(F.logsigmoid(pos) + F.logsigmoid(-neg).sum(-1)).mean()

    @property
    def vectors(self) -> np.ndarray:
        return self.in_embed.weight.detach().cpu().numpy()


class CBOWNS(nn.Module):
    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        self.in_embed = nn.Embedding(vocab_size, dim)
        self.out_embed = nn.Embedding(vocab_size, dim)
        nn.init.uniform_(self.in_embed.weight, -0.5 / dim, 0.5 / dim)
        nn.init.zeros_(self.out_embed.weight)

    def forward(self, contexts: torch.Tensor, target: torch.Tensor, negatives: torch.Tensor) -> torch.Tensor:
        h = self.in_embed(contexts).mean(1)  # [B, D]
        pos = (h * self.out_embed(target)).sum(-1)
        neg = torch.bmm(self.out_embed(negatives), h.unsqueeze(-1)).squeeze(-1)
        return -(F.logsigmoid(pos) + F.logsigmoid(-neg).sum(-1)).mean()

    @property
    def vectors(self) -> np.ndarray:
        return self.in_embed.weight.detach().cpu().numpy()


def train_ns(
    model: nn.Module,
    inputs: np.ndarray,
    targets: np.ndarray,
    noise: torch.Tensor,
    epochs: int = 5,
    batch_size: int = 1024,
    negatives: int = 5,
    lr: float = 0.005,
    seed: int = 42,
) -> list[float]:
    """Adam over shuffled mini-batches; returns the mean loss per epoch."""
    gen = torch.Generator().manual_seed(seed)
    x_all, y_all = torch.from_numpy(inputs), torch.from_numpy(targets)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for _ in range(epochs):
        perm = torch.randperm(len(y_all), generator=gen)
        total, n = 0.0, 0
        for start in range(0, len(perm), batch_size):
            idx = perm[start : start + batch_size]
            neg = torch.multinomial(noise, len(idx) * negatives, replacement=True, generator=gen).view(len(idx), -1)
            loss = model(x_all[idx], y_all[idx], neg)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            n += len(idx)
        history.append(total / max(n, 1))
    return history


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def most_similar(vectors: np.ndarray, vocab: Vocab, positive, negative=(), topn: int = 5):
    """Cosine 3CosAdd query (gensim ``most_similar`` semantics); inputs are excluded.

    Returns ``None`` if any query word is out of vocabulary.
    """
    positive, negative = list(positive), list(negative)
    if any(w not in vocab.index for w in positive + negative):
        return None
    unit = _unit(vectors)
    query = sum(unit[vocab.index[w]] for w in positive) - sum((unit[vocab.index[w]] for w in negative), 0)
    query = query / max(np.linalg.norm(query), 1e-12)
    sims = unit @ query
    for w in positive + negative:
        sims[vocab.index[w]] = -np.inf
    best = np.argsort(-sims)[:topn]
    return [(vocab.words[i], float(sims[i])) for i in best]
