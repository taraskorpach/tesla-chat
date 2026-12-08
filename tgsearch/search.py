import json
import sqlite3
import urllib.error
from dataclasses import dataclass

import numpy as np

from .config import EMBED_MODEL, RERANK_MODEL
from .db import connect
from .embedder import EmbedClient, RerankClient
from .filters import Filters, author_directory, build_filters
from .fusion import dedup, rank_by_hits, rrf
from .lexical import search_messages, search_substrings
from .normalize import normalize
from .reads import fetch_rows, message_dict
from .servers import LlamaServer, ModelService

DENSE_K = 150
CANDIDATES = 300
RERANK_POOL = 30
BEST_PER_UNIT = 2


@dataclass(frozen=True)
class SearchParams:
    query: str
    k: int = 8
    since: str | None = None
    until: str | None = None
    author: str | None = None
    mode: str = "hybrid"
    rerank: bool = False


def _marks(n: int) -> str:
    return ",".join("?" * n)


class Searcher:
    """Hybrid search: dense windows + lexical message hits, fused by RRF, deduplicated, optionally reranked."""

    def __init__(self, con: sqlite3.Connection | None = None, embedder=None, reranker=None):
        self.con = con or connect(readonly=True)
        self._embedder, self._reranker = embedder, reranker
        self._embed_service = ModelService(lambda: LlamaServer(EMBED_MODEL, "embed", parallel=4).start())
        self._rerank_service = ModelService(lambda: LlamaServer(RERANK_MODEL, "rerank", parallel=4).start())
        self._directory: list[tuple[str, str]] | None = None

    def __enter__(self) -> "Searcher":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._embed_service.close()
        self._rerank_service.close()

    @property
    def directory(self) -> list[tuple[str, str]]:
        if self._directory is None:
            self._directory = author_directory(self.con)
        return self._directory

    @property
    def embedder(self):
        return self._embedder or EmbedClient(self._embed_service.url())

    @property
    def reranker(self):
        return self._reranker or RerankClient(self._rerank_service.url())

    def _embed(self, texts: list[str]) -> np.ndarray:
        """One retry: if the model server died mid-request, the service starts a fresh one."""
        try:
            return self.embedder.embed(texts)
        except (urllib.error.URLError, ConnectionError):
            if self._embedder is not None:
                raise
            return self.embedder.embed(texts)

    def search(self, p: SearchParams) -> list[dict]:
        qnorm = normalize(p.query)
        filters = build_filters(self.directory, p.since, p.until, p.author)
        if filters.author_ids == ():
            return []
        qvec = self._embed([qnorm])[0] if p.mode != "keyword" else None
        lists, hits = [], []
        if qvec is not None:
            lists.append(self._dense(qvec, filters))
        if p.mode != "semantic":
            hits = search_messages(self.con, qnorm, filters) + search_substrings(self.con, qnorm, filters)
            lists.append(rank_by_hits(hits, self._units_of(hits)))
        candidates = rrf(lists)[:CANDIDATES]
        members, theirs = self._members(candidates), None
        if filters.author_ids:
            candidates, theirs = self._with_author(candidates, members, filters.author_ids)
        picked = dedup(candidates, members)[: RERANK_POOL if p.rerank else p.k]
        if p.rerank and picked:
            picked = self._rerank(qnorm, picked)[: p.k]
        return self._format(picked, members, qvec, set(hits), theirs)

    def _dense(self, qvec: np.ndarray, filters: Filters) -> list[int]:
        clauses, params = ["embedding MATCH ?", "k = ?"], [qvec.tobytes(), DENSE_K * (3 if filters.author_ids else 1)]
        if filters.since is not None:
            clauses.append("ts_end >= ?")
            params.append(filters.since)
        if filters.until is not None:
            clauses.append("ts_start < ?")
            params.append(filters.until)
        rows = self.con.execute(f"SELECT unit_id FROM units_vec WHERE {' AND '.join(clauses)} ORDER BY distance", params)
        return [r["unit_id"] for r in rows]

    def _units_of(self, hits: list[int]) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {}
        if hits:
            ids = list(dict.fromkeys(hits))
            for r in self.con.execute(f"SELECT tg_id, unit_id FROM unit_messages WHERE tg_id IN ({_marks(len(ids))})", ids):
                out.setdefault(r["tg_id"], []).append(r["unit_id"])
        return out

    def _members(self, units: list[int]) -> dict[int, set[int]]:
        if not units:
            return {}
        rows = self.con.execute(f"SELECT id, msg_ids FROM units WHERE id IN ({_marks(len(units))})", units)
        return {r["id"]: set(json.loads(r["msg_ids"])) for r in rows}

    def _with_author(self, units: list[int], members: dict[int, set[int]],
                     author_ids: tuple[str, ...]) -> tuple[list[int], set[int]]:
        """Units holding a message by one of the authors, plus the set of those authors' messages."""
        ids = sorted({m for u in units for m in members.get(u, ())})
        if not ids:
            return [], set()
        rows = self.con.execute(f"SELECT tg_id FROM messages WHERE tg_id IN ({_marks(len(ids))}) "
                                f"AND author_id IN ({_marks(len(author_ids))})", [*ids, *author_ids])
        theirs = {r["tg_id"] for r in rows}
        return [u for u in units if members.get(u, set()) & theirs], theirs

    def _rerank(self, qnorm: str, units: list[int]) -> list[int]:
        texts = {r["id"]: r["text"] for r in self.con.execute(
            f"SELECT id, text FROM units WHERE id IN ({_marks(len(units))})", units)}
        scores = self.reranker.scores(qnorm, [texts[u] for u in units])
        return [u for _, u in sorted(zip(scores, units), key=lambda pair: -pair[0])]

    def _best(self, units: list[int], members: dict[int, set[int]], rows: dict, qvec: np.ndarray,
              allowed: set[int] | None) -> set[int]:
        ids = [m for u in units for m in sorted(members[u])
               if rows.get(m) and rows[m]["norm"] and (allowed is None or m in allowed)]
        if not ids:
            return set()
        sims = dict(zip(ids, self._embed([rows[m]["norm"] for m in ids]) @ qvec))
        best = set()
        for u in units:
            ranked = sorted((m for m in members[u] if m in sims), key=lambda m: -sims[m])
            best.update(ranked[:BEST_PER_UNIT])
        return best

    def _format(self, units: list[int], members: dict[int, set[int]], qvec, hits: set[int],
                allowed: set[int] | None) -> list[dict]:
        rows = fetch_rows(self.con, {m for u in units for m in members[u]})
        best = self._best(units, members, rows, qvec, allowed) if qvec is not None else set()
        results = []
        for rank, u in enumerate(units, start=1):
            ids = sorted((m for m in members[u] if m in rows), key=lambda m: (rows[m]["ts"], m))
            messages = [message_dict(rows[m], "best" if m in best else "keyword" if m in hits else None) for m in ids]
            results.append({"rank": rank, "from": messages[0]["time"], "to": messages[-1]["time"], "messages": messages})
        return results
