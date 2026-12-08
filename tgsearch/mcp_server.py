import atexit
import json
import sqlite3
import threading
from collections.abc import Callable
from typing import Literal

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from . import reads
from .db import connect
from .search import Searcher, SearchParams

INSTRUCTIONS = """\
Local search over the public Telegram group "Tesla Model 3/Y Ukraine" (t.me/teslam3y): ~729k messages,
2020-08 to 2026-09, in Ukrainian, Russian and some English.
`search` matches by meaning across languages and by words at once (case-insensitive, word forms,
uk/ru cognates, Cyrillic/Latin brand names), so one query in any language is usually enough.
Every message links as https://t.me/teslam3y/<id>; cite those links. Read around a hit with `context`,
follow a reply chain with `thread`, and use `sql` for counts and statistics."""

mcp = MCPServer("tgsearch", instructions=INSTRUCTIONS)
READ_ONLY = ToolAnnotations(readOnlyHint=True)
_state: dict = {}
# Parallel tool calls arrive on separate worker threads; one at a time keeps the shared SQLite connection safe.
_calls = threading.Lock()


def _con() -> sqlite3.Connection:
    return _state["con"]


def _searcher() -> Searcher:
    return _state["searcher"]


def _reply(produce: Callable[[], dict]) -> str:
    """Compact JSON for the model; failures come back as {"error": ...} instead of a bare tool error."""
    try:
        with _calls:
            payload = produce()
    except (ValueError, sqlite3.Error) as error:
        payload = {"error": str(error)}
    except (OSError, RuntimeError) as error:
        payload = {"error": f"embedding model unavailable: {error}", "hint": 'mode="keyword" still works'}
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


@mcp.tool(annotations=READ_ONLY)
def search(query: str, k: int = 8, since: str | None = None, until: str | None = None,
           author: str | None = None, mode: Literal["hybrid", "semantic", "keyword"] = "hybrid",
           rerank: bool = False) -> str:
    """Find conversations about something, in any language and letter case.

    Returns up to k conversation windows (~10 consecutive messages each), best first. In each window,
    messages marked "best" are closest to the query by meaning; "keyword" ones contain its words.
    Args:
        query: a question or phrase in Ukrainian, Russian or English.
        since, until: YYYY-MM-DD bounds in Kyiv time (until is inclusive).
        author: a name fragment or an author id such as "user123456".
        mode: "hybrid" (default), "semantic" (meaning only) or "keyword" (words, codes, numbers only).
        rerank: re-score the top 30 windows with a cross-encoder; slower, sometimes more precise.
    """
    params = SearchParams(query, k, since, until, author, mode, rerank)
    return _reply(lambda: {"results": _searcher().search(params)})


@mcp.tool(annotations=READ_ONLY)
def context(message_id: int, before: int = 10, after: int = 10) -> str:
    """Messages right before and after one message (Telegram id), in chat order; the target is marked."""
    return _reply(lambda: {"messages": reads.context(_con(), message_id, before, after)})


@mcp.tool(annotations=READ_ONLY)
def thread(message_id: int) -> str:
    """The reply chain of a message: its ancestors up to the root plus the root's replies, oldest first."""
    return _reply(lambda: {"messages": reads.thread(_con(), message_id)})


@mcp.tool(annotations=READ_ONLY)
def sql(query: str) -> str:
    """Read-only SQLite for counts and statistics (max 200 rows).

    Tables: messages(tg_id, ts, author_id, author, reply_to, text, norm, media, fwd) where ts is unix UTC,
    norm is the lowercased text; units(id, ts_start, ts_end, msg_ids, text) are the search windows.
    Kyiv dates: datetime(ts, 'unixepoch', 'localtime'). Text match without case issues: norm LIKE '%...%'
    with a lowercase pattern.
    """
    return _reply(lambda: reads.run_sql(_con(), query))


@mcp.tool(annotations=READ_ONLY)
def info() -> str:
    """Dataset summary: message and author counts, date range, index status."""
    return _reply(lambda: reads.dataset_info(_con()))


def main() -> None:
    _state["con"] = connect(readonly=True)
    _state["searcher"] = Searcher(_state["con"])
    atexit.register(_state["searcher"].close)
    mcp.run()


if __name__ == "__main__":
    main()
