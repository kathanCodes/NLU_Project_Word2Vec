from pathlib import Path

import pytest

from nlu.text import SOURCE_URLS, clean_sentences, corpus_stats, load_corpus

ROOT = Path(__file__).resolve().parents[1]


def test_committed_corpus_matches_notebook_statistics():
    # NLU_Question_1.ipynb printed: 9548 sentences, 148499 tokens, vocabulary 12731
    stats = corpus_stats(load_corpus(ROOT / "corpus.txt"))
    assert (stats.sentences, stats.tokens, stats.vocabulary) == (9548, 148499, 12731)


def test_clean_sentences_rules():
    simple_sent = lambda t: [s for s in t.split(".") if s.strip()]  # noqa: E731
    text = "The BTech degree, offered at IIT-J. A b. Research in 2024 & AI!"
    out = clean_sentences(text, {"the", "at", "in"}, simple_sent, str.split)
    assert out == [["btech", "degree", "offered", "iit"], ["research", "ai"]]


def test_clean_sentences_with_nltk():
    nltk = pytest.importorskip("nltk")
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        pytest.skip("nltk punkt_tab not downloaded")
    out = clean_sentences("Students attend lectures. Exams follow!", {"follow"})
    assert out == [["students", "attend", "lectures"]]  # 1-token sentence dropped


def test_source_urls_are_separate_and_unique():
    assert all(u.count("https://") == 1 for u in SOURCE_URLS)
    assert len(SOURCE_URLS) == len(set(SOURCE_URLS))
