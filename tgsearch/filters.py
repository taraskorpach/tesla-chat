import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta

from .config import TZ
from .normalize import normalize


@dataclass(frozen=True)
class Filters:
    since: int | None = None
    until: int | None = None
    author_ids: tuple[str, ...] | None = None

    def sql(self, alias: str = "m") -> tuple[str, list]:
        clauses, params = [], []
        if self.since is not None:
            clauses.append(f"{alias}.ts >= ?")
            params.append(self.since)
        if self.until is not None:
            clauses.append(f"{alias}.ts < ?")
            params.append(self.until)
        if self.author_ids is not None:
            clauses.append(f"{alias}.author_id IN ({','.join('?' * len(self.author_ids))})")
            params.extend(self.author_ids)
        return "".join(f" AND {c}" for c in clauses), params


def parse_day(value: str | None, end: bool = False) -> int | None:
    """A Kyiv calendar day as a unix timestamp; `end` gives the exclusive bound after that day."""
    if not value:
        return None
    day = datetime.strptime(value[:10], "%Y-%m-%d").replace(tzinfo=TZ)
    return int((day + timedelta(days=1) if end else day).timestamp())


def author_directory(con: sqlite3.Connection) -> list[tuple[str, str]]:
    return [(r["author_id"], normalize(r["author"]))
            for r in con.execute("SELECT DISTINCT author_id, author FROM messages")]


def resolve_authors(directory: list[tuple[str, str]], who: str | None) -> tuple[str, ...] | None:
    """Author ids whose id matches exactly or whose name contains `who`, case- and ё-insensitively."""
    if not who:
        return None
    needle = normalize(who)
    return tuple(dict.fromkeys(aid for aid, name in directory if aid == who or needle in name))


def build_filters(directory: list[tuple[str, str]], since: str | None, until: str | None,
                  author: str | None) -> Filters:
    return Filters(parse_day(since), parse_day(until, end=True), resolve_authors(directory, author))
