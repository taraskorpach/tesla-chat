import sqlite3

from .export import Message
from .normalize import fts_text, lex_text, normalize
from .units import Line


def ingest(con: sqlite3.Connection, messages: list[Message]) -> int:
    """Upserts new or edited messages with their full-text rows; returns how many changed."""
    known = dict(con.execute("SELECT tg_id, text FROM messages").fetchall())
    changed = [m for m in messages if known.get(m.tg_id) != m.text]
    rows = [(m.tg_id, m.ts, m.author_id, m.author, m.reply_to, m.text, normalize(m.text), m.media, m.fwd)
            for m in changed]
    stale = [(m.tg_id,) for m in changed if m.tg_id in known]
    con.executemany("DELETE FROM messages_fts WHERE rowid = ?", stale)
    con.executemany("DELETE FROM messages_tri WHERE rowid = ?", stale)
    con.executemany("INSERT OR REPLACE INTO messages VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    with_text = [(tg_id, norm) for tg_id, *_, norm, _, _ in rows if norm]
    con.executemany("INSERT INTO messages_fts(rowid, norm, lex) VALUES (?, ?, ?)",
                    ((tg_id, fts_text(norm), lex_text(norm)) for tg_id, norm in with_text))
    con.executemany("INSERT INTO messages_tri(rowid, norm) VALUES (?, ?)", with_text)
    con.commit()
    return len(changed)


def load_lines(con: sqlite3.Connection) -> list[Line]:
    rows = con.execute(
        "SELECT tg_id, ts, author, norm, reply_to FROM messages WHERE norm != '' ORDER BY ts, tg_id")
    return [Line(r["tg_id"], r["ts"], normalize(r["author"]), r["norm"], r["reply_to"]) for r in rows]
