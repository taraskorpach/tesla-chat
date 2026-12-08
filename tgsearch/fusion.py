from collections import defaultdict

RRF_K = 60


def rrf(ranked_lists: list[list[int]], k: int = RRF_K) -> list[int]:
    """Reciprocal rank fusion: ids ordered by Σ 1/(k + rank) across the lists."""
    scores: dict[int, float] = defaultdict(float)
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked, start=1):
            scores[item] += 1.0 / (k + rank)
    return sorted(scores, key=lambda item: (-scores[item], item))


def rank_by_hits(hits: list[int], members_of: dict[int, list[int]], k: int = 10) -> list[int]:
    """Units ranked by the ranked message hits they contain (Σ 1/(k + rank) over those hits)."""
    scores: dict[int, float] = defaultdict(float)
    for rank, message in enumerate(hits, start=1):
        for unit in members_of.get(message, ()):
            scores[unit] += 1.0 / (k + rank)
    return sorted(scores, key=lambda unit: (-scores[unit], unit))


def dedup(ranked: list[int], members: dict[int, set[int]], max_overlap: float = 0.5) -> list[int]:
    """Drops units that mostly repeat messages already shown by better-ranked units."""
    kept, seen = [], set()
    for unit in ranked:
        msgs = members.get(unit, set())
        if msgs and len(msgs & seen) / len(msgs) >= max_overlap:
            continue
        kept.append(unit)
        seen |= msgs
    return kept
