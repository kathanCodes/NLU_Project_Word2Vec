"""Corpus collection and cleaning (Question 1, Task 1)."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

#: Pages scraped for the submitted corpus. In the notebook four Electrical
#: Engineering URLs had no separating commas, so Python concatenated them into
#: one invalid URL (issue W-1); they are listed separately here.
SOURCE_URLS = [
    "https://iitj.ac.in/",
    "https://iitj.ac.in/academics/index.php?id=programs",
    "https://iitj.ac.in/research/index.php?id=research_areas",
    "https://www.iitj.ac.in/electrical-engineering/",
    "https://www.iitj.ac.in/bioscience-bioengineering",
    "https://www.iitj.ac.in/chemistry/en/chemistry",
    "https://www.iitj.ac.in/chemical-engineering/",
    "https://www.iitj.ac.in/civil-and-infrastructure-engineering/",
    "https://www.iitj.ac.in/computer-science-engineering/",
    "https://www.iitj.ac.in/mathematics/",
    "https://www.iitj.ac.in/mechanical-engineering/",
    "https://iitj.ac.in/electrical-engineering/en/intelligent-communication-systems",
    "https://iitj.ac.in/electrical-engineering/en/sensors-and-internet-of-things",
    "https://iitj.ac.in/electrical-engineering/en/cyber-physical-system",
    "https://www.iitj.ac.in/materials-engineering/en/materials-engineering",
    "https://www.iitj.ac.in/physics/",
    "https://www.iitj.ac.in/aiot-fab-facility/en/aiot-fab-facility",
    "https://www.iitj.ac.in/crf/en/crf",
    "https://www.iitj.ac.in/office-of-research-development/en/office-of-research-and-development",
    "https://iitj.ac.in/office-of-academics/en/academic-regulations",
    "https://ihub-drishti.ai/",
    "https://jckif.iitj.ac.in/",
    "https://www.iitj.ac.in/mechanical-engineering/en/News-Newsletter",
    "https://www.iitj.ac.in/civil-and-infrastructure-engineering/en/News-and-Newsletter",
]


@dataclass(frozen=True)
class CorpusStats:
    sentences: int
    tokens: int
    vocabulary: int
    top: list[tuple[str, int]]


def _default_sent_tokenize(text: str) -> list[str]:
    from nltk.tokenize import sent_tokenize

    return sent_tokenize(text)


def _default_word_tokenize(text: str) -> list[str]:
    from nltk.tokenize import word_tokenize

    return word_tokenize(text)


def clean_sentences(
    raw_text: str,
    stop_words: Iterable[str],
    sent_tokenize: Callable[[str], list[str]] = _default_sent_tokenize,
    word_tokenize: Callable[[str], list[str]] = _default_word_tokenize,
) -> list[list[str]]:
    """Notebook preprocessing: lower-case, keep ``a-z``, drop stop words and 1-letter tokens,
    keep sentences with at least two tokens."""
    stop = set(stop_words)
    cleaned = []
    for sent in sent_tokenize(raw_text):
        sent = re.sub(r"[^a-z\s]", " ", sent.lower())
        sent = re.sub(r"\s+", " ", sent).strip()
        tokens = [w for w in word_tokenize(sent) if w not in stop and len(w) > 1]
        if len(tokens) > 1:
            cleaned.append(tokens)
    return cleaned


def load_corpus(path: str | Path) -> list[list[str]]:
    """Read a cleaned corpus: one sentence per line, tokens separated by spaces."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.split() for line in lines if line.split()]


def corpus_stats(sentences: list[list[str]], top: int = 20) -> CorpusStats:
    counts = Counter(t for s in sentences for t in s)
    return CorpusStats(len(sentences), sum(counts.values()), len(counts), counts.most_common(top))
