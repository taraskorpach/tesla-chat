# tesla-chat — hybrid search over a Telegram group export

Local, offline search over the public Telegram supergroup
**[Tesla Model 3/Y Ukraine](https://t.me/teslam3y)** — ~729k messages (2020-08 … 2026-09) in
Ukrainian, Russian and some English. Runs as a CLI (`tgs`) and as an **MCP server**, so an agent
such as Claude Code can answer questions from the chat and cite message links.

Nothing leaves the machine: SQLite for storage and search, llama.cpp for the embedding model.

## How search works

Every query runs two searches at once and fuses them with Reciprocal Rank Fusion:

- **by meaning** — BGE-M3 vectors over windows of 10 consecutive messages, stored in
  [sqlite-vec](https://github.com/asg017/sqlite-vec). The model is cross-lingual, so a Ukrainian
  query finds Russian and English answers.
- **by words** — SQLite FTS5 over two columns: the lowercased text, and a `lex` column that holds,
  for every word, its lemma ([simplemma](https://github.com/adbar/simplemma)) folded to a uk/ru
  letter skeleton plus Latin transliteration keys. That is what makes *тесла/tesla*,
  *гарантія/гарантия* and *джуніпер/juniper* meet. A separate trigram index handles tokens with
  digits (`hw4`, `2024.8.9`).

Case, ё/е and apostrophes never matter. Results are ~10-message windows; within a window, messages
marked `best` are the closest by meaning and `keyword` ones contain the query words.

Filters: `since`/`until` (YYYY-MM-DD, Kyiv time, inclusive), `author` (name fragment or id),
`mode` (`hybrid` / `semantic` / `keyword`), and an optional cross-encoder `rerank` pass.

## Requirements

- Linux (the process supervision uses `prctl(PR_SET_PDEATHSIG)`)
- Python 3.12+ and [uv](https://docs.astral.sh/uv/)
- a llama.cpp build in `.runtime/llama/` (`llama-server` plus its shared libraries). A Vulkan or
  CUDA build uses the GPU; a CPU build works too — the embedding model needs ~2 GB VRAM.
- the GGUF models in `models/`:
  - `bge-m3-q8_0.gguf` — embeddings (required)
  - `bge-reranker-v2-m3-q8_0.gguf` — reranking (only for `rerank=true`)

`TGSEARCH_DEVICE=cpu` keeps the models off the GPU; any other value is a llama.cpp device name
(default `Vulkan0`). `TGSEARCH_HOME` moves `data/`, `models/` and `.runtime/` elsewhere.

## Setup

```sh
uv sync
```

Then index a Telegram Desktop export — chat → ⋮ → *Export chat history* → JSON, no media:

```sh
uv run tgs index /path/to/result.json
```

Indexing is incremental: only new or edited messages and the windows they changed are re-embedded.
With a date range selected, Telegram leaves the file empty for ~20 min while it scans from the
first message — don't cancel.

## Use

```sh
uv run tgs search "скільки втрачає батарея за зиму"
uv run tgs search "hw4" --mode keyword --since 2024-01-01
uv run tgs search "гарантія на батарею" -k 15 --json
uv run tgs info
```

The first search starts the embedding model (~1.5 s); later ones take 0.3–1 s.

### As an MCP server

`.mcp.json` in this repo registers the server for Claude Code — open the project and approve it.
Five read-only tools:

| tool | what it does |
| --- | --- |
| `search` | conversation windows matching a query, by meaning and by words |
| `context` | messages right before and after one message id |
| `thread` | a message's reply chain — ancestors to the root, plus the root's replies |
| `sql` | read-only SQLite for counts and statistics (max 200 rows) |
| `info` | message and author counts, date range, index status |

Any message links as `https://t.me/teslam3y/<id>`.

### Statistics

`sql` and the `data/tgsearch.db` file expose:

- `messages(tg_id, ts, author_id, author, reply_to, text, norm, media, fwd)` — `ts` is unix UTC,
  `norm` is the lowercased text
- `units(id, key, ts_start, ts_end, msg_ids, text, text_hash, embedded)` — the search windows,
  with `unit_messages` mapping them back to message ids and `units_vec` holding the vectors

Kyiv dates: `datetime(ts, 'unixepoch', 'localtime')`. Case-free text match: `norm LIKE '%…%'` with
a lowercase pattern.

## Layout

```
tgsearch/
  cli.py          tgs index | search | info
  mcp_server.py   MCP tools
  export.py       Telegram JSON export → messages
  ingest.py       incremental upsert
  units.py        10-message windows
  normalize.py    lowercasing, lemmas, uk/ru skeleton, Latin keys
  lexical.py      FTS5 and trigram queries
  search.py       hybrid search
  fusion.py       Reciprocal Rank Fusion
  embedder.py     llama-server embedding client
  servers.py      llama-server lifecycle
  index.py        embedding of pending windows
  db.py           schema and connections
  reads.py        context, thread, sql, info
  render.py       text output
  config.py       paths, device, timezone
data/             SQLite DB, indexes, logs  (not in git)
models/           GGUF models               (not in git)
.runtime/llama/   llama.cpp build           (not in git)
```

The database and the models are not in the repo — the DB is 1.7 GB and the models 1.2 GB. Rebuild
the DB from a fresh export with `tgs index`.

## Tests

```sh
uv run pytest
```

Under 2 s, no GPU and no database required.
