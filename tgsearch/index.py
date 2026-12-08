import json
import sqlite3
import time
from collections.abc import Callable

from .embedder import EmbedClient
from .units import Unit


def sync_units(con: sqlite3.Connection, units: list[Unit]) -> tuple[int, int]:
    """Keeps units whose text is unchanged (and their vectors); replaces the rest. Returns (added, removed)."""
    current = {r["key"]: (r["id"], r["text_hash"]) for r in con.execute("SELECT id, key, text_hash FROM units")}
    wanted = {u.key: u for u in units}
    removed = [uid for key, (uid, digest) in current.items()
               if key not in wanted or wanted[key].text_hash != digest]
    for table, column in (("units_vec", "unit_id"), ("unit_messages", "unit_id"), ("units", "id")):
        con.executemany(f"DELETE FROM {table} WHERE {column} = ?", [(uid,) for uid in removed])
    added = [u for u in units if u.key not in current or current[u.key][1] != u.text_hash]
    for u in added:
        uid = con.execute(
            "INSERT INTO units(key, ts_start, ts_end, msg_ids, text, text_hash) VALUES (?, ?, ?, ?, ?, ?)",
            (u.key, u.ts_start, u.ts_end, json.dumps(u.msg_ids), u.text, u.text_hash)).lastrowid
        con.executemany("INSERT INTO unit_messages(tg_id, unit_id) VALUES (?, ?)", [(m, uid) for m in u.msg_ids])
    con.commit()
    return len(added), len(removed)


def embed_pending(con: sqlite3.Connection, client: EmbedClient, batch: int = 512,
                  on_progress: Callable[[int, int, float], None] | None = None) -> int:
    """Embeds units without vectors, committing per batch so an interrupted run resumes where it stopped."""
    total = con.execute("SELECT COUNT(*) FROM units WHERE embedded = 0").fetchone()[0]
    done, started = 0, time.monotonic()
    while rows := con.execute(
            "SELECT id, text, ts_start, ts_end FROM units WHERE embedded = 0 ORDER BY id LIMIT ?", (batch,)).fetchall():
        vectors = client.embed([r["text"] for r in rows])
        con.executemany("INSERT INTO units_vec(unit_id, embedding, ts_start, ts_end) VALUES (?, ?, ?, ?)",
                        [(r["id"], vec.tobytes(), r["ts_start"], r["ts_end"]) for r, vec in zip(rows, vectors)])
        con.executemany("UPDATE units SET embedded = 1 WHERE id = ?", [(r["id"],) for r in rows])
        con.commit()
        done += len(rows)
        if on_progress:
            on_progress(done, total, time.monotonic() - started)
    return done
