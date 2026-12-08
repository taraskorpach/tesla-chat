import sqlite3
from collections.abc import Iterable
from datetime import datetime

from .config import LINK_BASE, TZ
from .db import get_meta

TEXT_CHARS = 600
SQL_ROWS = 200
SCHEMA_HINT = ("messages(tg_id, ts unix UTC, author_id, author, reply_to, text, norm lowercase-normalized text, "
               "media, fwd); units(id, ts_start, ts_end, msg_ids json, text) are the searchable 10-message windows")


def local_time(ts: int) -> str:
    return datetime.fromtimestamp(ts, TZ).strftime("%Y-%m-%d %H:%M")


def message_dict(row: sqlite3.Row, mark: str | None = None) -> dict:
    """Marked messages carry their link; any other one links as LINK_BASE + id."""
    text = row["text"]
    out = {"id": row["tg_id"], "time": local_time(row["ts"]), "author": row["author"],
           "text": text if len(text) <= TEXT_CHARS else text[:TEXT_CHARS] + "…"}
    for key, column in (("reply_to", "reply_to"), ("media", "media"), ("forwarded_from", "fwd")):
        if row[column]:
            out[key] = row[column]
    if mark:
        out["match"] = mark
        out["link"] = f"{LINK_BASE}{row['tg_id']}"
    return out


def fetch_rows(con: sqlite3.Connection, ids: Iterable[int]) -> dict[int, sqlite3.Row]:
    ids = list(ids)
    if not ids:
        return {}
    rows = con.execute(f"SELECT * FROM messages WHERE tg_id IN ({','.join('?' * len(ids))})", ids)
    return {r["tg_id"]: r for r in rows}


def context(con: sqlite3.Connection, tg_id: int, before: int = 10, after: int = 10) -> list[dict]:
    older = con.execute("SELECT * FROM messages WHERE tg_id < ? ORDER BY tg_id DESC LIMIT ?", (tg_id, before))
    newer = con.execute("SELECT * FROM messages WHERE tg_id >= ? ORDER BY tg_id LIMIT ?", (tg_id, after + 1))
    rows = [*reversed(older.fetchall()), *newer.fetchall()]
    return [message_dict(r, "target" if r["tg_id"] == tg_id else None) for r in rows]


def _ancestors(con: sqlite3.Connection, tg_id: int, limit: int = 20) -> list[int]:
    chain, current = [], tg_id
    while current and current not in chain and len(chain) < limit:
        row = con.execute("SELECT reply_to FROM messages WHERE tg_id = ?", (current,)).fetchone()
        if not row:
            break
        chain.append(current)
        current = row["reply_to"]
    return chain


def thread(con: sqlite3.Connection, tg_id: int, limit: int = 60) -> list[dict]:
    """The reply chain up to its root, plus the root's replies (breadth-first), oldest first."""
    chain = _ancestors(con, tg_id)
    ids, frontier = set(chain), [chain[-1]] if chain else []
    while frontier and len(ids) < limit:
        marks = ",".join("?" * len(frontier))
        children = [r["tg_id"] for r in con.execute(f"SELECT tg_id FROM messages WHERE reply_to IN ({marks})", frontier)]
        frontier = [c for c in children if c not in ids][: limit - len(ids)]
        ids.update(frontier)
    rows = fetch_rows(con, ids)
    return [message_dict(rows[i], "target" if i == tg_id else None)
            for i in sorted(rows, key=lambda i: (rows[i]["ts"], i))]


def run_sql(con: sqlite3.Connection, sql: str, limit: int = SQL_ROWS) -> dict:
    query = sql.strip().rstrip(";")
    if not query.lower().startswith(("select", "with")):
        raise ValueError("only SELECT / WITH queries are allowed")
    cursor = con.execute(query)
    rows = cursor.fetchmany(limit + 1)
    return {"columns": [d[0] for d in cursor.description], "rows": [list(r) for r in rows[:limit]],
            "truncated": len(rows) > limit}


def dataset_info(con: sqlite3.Connection) -> dict:
    row = con.execute("SELECT COUNT(*) n, MIN(ts) first, MAX(ts) last, COUNT(DISTINCT author_id) authors "
                      "FROM messages").fetchone()
    units = con.execute("SELECT COUNT(*) total, COALESCE(SUM(embedded), 0) embedded FROM units").fetchone()
    return {"chat": get_meta(con, "chat_name"), "link_base": LINK_BASE, "messages": row["n"],
            "authors": row["authors"], "from": local_time(row["first"]), "to": local_time(row["last"]),
            "windows": units["total"], "windows_embedded": units["embedded"], "sql_schema": SCHEMA_HINT}
