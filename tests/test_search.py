import re
import zlib

import numpy as np
import pytest

from tgsearch.config import EMBED_DIM
from tgsearch.db import connect
from tgsearch.export import Message
from tgsearch.index import embed_pending, sync_units
from tgsearch.ingest import ingest, load_lines
from tgsearch.search import Searcher, SearchParams
from tgsearch.units import build_windows

TIRES = ["які зимові шини взяти", "мішлен тихіше за конті", "шини на 19 дисках", "зима на липучці"]
CHARGING = ["заряджаюсь повільно", "на морозі зарядка 20 квт", "батарея холодна", "прогрів перед зарядкою"]


class BagOfWords:
    """Deterministic stand-in for the embedding server: shared words mean similar vectors."""

    def embed(self, texts):
        out = np.zeros((len(texts), EMBED_DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                out[row, zlib.crc32(word.encode()) % EMBED_DIM] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class Reversing:
    def scores(self, query, documents):
        return list(range(len(documents)))


@pytest.fixture
def con(tmp_path):
    con = connect(tmp_path / "s.db")
    texts = TIRES * 3 + CHARGING * 3
    messages = [Message(i, 1_700_000_000 + i * 60 + (0 if i <= 12 else 36_000), "user1" if i % 2 else "user2",
                        "Олег" if i % 2 else "Марта", None, t, None, None) for i, t in enumerate(texts, 1)]
    ingest(con, messages)
    sync_units(con, build_windows(load_lines(con)))
    embed_pending(con, BagOfWords())
    return con


def texts_of(result):
    return [m["text"] for m in result["messages"]]


def test_hybrid_search_finds_the_topic_and_marks_messages(con):
    results = Searcher(con, embedder=BagOfWords()).search(SearchParams("ЗИМОВІ шини", k=2))
    assert any("шини" in t for t in texts_of(results[0]))
    marks = {m.get("match") for m in results[0]["messages"]}
    assert "best" in marks and "keyword" in marks
    marked = [m for m in results[0]["messages"] if m.get("match")]
    assert marked and all(m["link"] == f"https://t.me/teslam3y/{m['id']}" for m in marked)


def test_keyword_mode_needs_no_embedder(con):
    results = Searcher(con, embedder=None).search(SearchParams("зарядка", mode="keyword"))
    assert results and any("зарядк" in t for r in results for t in texts_of(r))


def test_author_filter_keeps_only_windows_with_that_author(con):
    results = Searcher(con, embedder=BagOfWords()).search(SearchParams("шини", author="марта"))
    assert results and all(any(m["author"] == "Марта" for m in r["messages"]) for r in results)
    assert all(m["author"] == "Марта" for r in results for m in r["messages"] if m.get("match"))


def test_unknown_author_returns_nothing(con):
    assert Searcher(con, embedder=BagOfWords()).search(SearchParams("шини", author="нікого")) == []


def test_rerank_reorders_the_pool(con):
    plain = Searcher(con, embedder=BagOfWords()).search(SearchParams("шини", k=3))
    reranked = Searcher(con, embedder=BagOfWords(), reranker=Reversing()).search(SearchParams("шини", k=3, rerank=True))
    assert [r["from"] for r in plain] != [r["from"] for r in reranked]
