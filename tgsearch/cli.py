import argparse
import json
import sys
import time
from pathlib import Path


def log(text: str, end: str = "\n") -> None:
    print(text, end=end, file=sys.stderr, flush=True)


def _progress(done: int, total: int, elapsed: float) -> None:
    rate = done / elapsed if elapsed else 0.0
    eta = (total - done) / rate / 60 if rate else 0.0
    log(f"\r  embedded {done:,}/{total:,} units · {rate:.0f}/s · ETA {eta:.0f} min   ", end="")


def cmd_index(args: argparse.Namespace) -> None:
    from .config import EMBED_MODEL
    from .db import connect, set_meta
    from .embedder import EmbedClient
    from .export import load_export
    from .index import embed_pending, sync_units
    from .ingest import ingest, load_lines
    from .servers import LlamaServer
    from .units import build_windows

    con, started = connect(), time.monotonic()
    name, messages = load_export(Path(args.export))
    changed = ingest(con, messages)
    set_meta(con, "chat_name", name)
    con.commit()
    log(f"messages: {len(messages):,} parsed, {changed:,} new or edited ({time.monotonic() - started:.0f}s)")
    added, removed = sync_units(con, build_windows(load_lines(con)))
    log(f"units: {added:,} added, {removed:,} removed ({time.monotonic() - started:.0f}s)")
    if args.no_embed:
        return
    with LlamaServer(EMBED_MODEL, "embed") as server:
        done = embed_pending(con, EmbedClient(server.url), on_progress=_progress)
    log(f"\nembedded {done:,} units ({time.monotonic() - started:.0f}s)")


def cmd_search(args: argparse.Namespace) -> None:
    from .search import Searcher, SearchParams
    from .render import as_text

    with Searcher() as searcher:
        results = searcher.search(SearchParams(args.query, args.k, args.since, args.until, args.author,
                                               args.mode, args.rerank))
    print(json.dumps(results, ensure_ascii=False, indent=1) if args.json else as_text(results))


def cmd_info(_: argparse.Namespace) -> None:
    from .db import connect
    from .reads import dataset_info

    print(json.dumps(dataset_info(connect(readonly=True)), ensure_ascii=False, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(prog="tgs", description="Hybrid search over the Telegram group export")
    sub = parser.add_subparsers(dest="cmd", required=True)
    index = sub.add_parser("index", help="import a Telegram Desktop JSON export (incremental)")
    index.add_argument("export")
    index.add_argument("--no-embed", action="store_true", help="skip computing vectors")
    index.set_defaults(run=cmd_index)
    search = sub.add_parser("search", help="search messages")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=8)
    search.add_argument("--since", help="YYYY-MM-DD (Kyiv time)")
    search.add_argument("--until", help="YYYY-MM-DD, inclusive")
    search.add_argument("--author", help="name fragment or author id")
    search.add_argument("--mode", choices=("hybrid", "semantic", "keyword"), default="hybrid")
    search.add_argument("--rerank", action="store_true")
    search.add_argument("--json", action="store_true")
    search.set_defaults(run=cmd_search)
    sub.add_parser("info", help="dataset summary").set_defaults(run=cmd_info)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
