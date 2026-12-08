import sqlite3
from pathlib import Path

import sqlite_vec

from .config import DB_PATH, EMBED_DIM

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS messages (
    tg_id INTEGER PRIMARY KEY,
    ts INTEGER NOT NULL,
    author_id TEXT NOT NULL,
    author TEXT NOT NULL,
    reply_to INTEGER,
    text TEXT NOT NULL,
    norm TEXT NOT NULL,
    media TEXT,
    fwd TEXT
);
CREATE INDEX IF NOT EXISTS messages_ts ON messages(ts);
CREATE INDEX IF NOT EXISTS messages_reply ON messages(reply_to);
CREATE INDEX IF NOT EXISTS messages_author ON messages(author_id);
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    norm, lex, tokenize = 'unicode61 remove_diacritics 0');
CREATE VIRTUAL TABLE IF NOT EXISTS messages_tri USING fts5(norm, tokenize = 'trigram');
CREATE TABLE IF NOT EXISTS units (
    id INTEGER PRIMARY KEY,
    key TEXT NOT NULL UNIQUE,
    ts_start INTEGER NOT NULL,
    ts_end INTEGER NOT NULL,
    msg_ids TEXT NOT NULL,
    text TEXT NOT NULL,
    text_hash TEXT NOT NULL,
    embedded INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS units_pending ON units(embedded) WHERE embedded = 0;
CREATE TABLE IF NOT EXISTS unit_messages (
    tg_id INTEGER NOT NULL,
    unit_id INTEGER NOT NULL,
    PRIMARY KEY (tg_id, unit_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS unit_messages_unit ON unit_messages(unit_id);
CREATE VIRTUAL TABLE IF NOT EXISTS units_vec USING vec0(
    unit_id INTEGER PRIMARY KEY,
    embedding float[{EMBED_DIM}] distance_metric=cosine,
    ts_start INTEGER,
    ts_end INTEGER
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def connect(path: Path = DB_PATH, readonly: bool = False) -> sqlite3.Connection:
    """`readonly` uses query_only rather than mode=ro, which cannot open a WAL file mid-indexing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, check_same_thread=False)
    con.enable_load_extension(True)
    sqlite_vec.load(con)
    con.enable_load_extension(False)
    con.row_factory = sqlite3.Row
    if readonly:
        con.execute("PRAGMA query_only = 1")
    else:
        con.execute("PRAGMA journal_mode = WAL")
        con.executescript(SCHEMA)
    return con


def set_meta(con: sqlite3.Connection, key: str, value: str) -> None:
    con.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, value))


def get_meta(con: sqlite3.Connection, key: str, default: str = "") -> str:
    row = con.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default
