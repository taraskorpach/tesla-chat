# Tesla Model 3/Y Ukraine — chat search

Public Telegram supergroup **t.me/teslam3y**: 728,600 messages (2020-08-28 … 2026-09-25) in Ukrainian,
Russian and some English. Answer questions with the **`tgsearch` MCP server** (`.mcp.json`):
`search`, `context`, `thread`, `sql`, `info`.

## How search works
- Each query runs two searches fused by RRF: by meaning (BGE-M3 vectors over 10-message windows,
  cross-lingual uk ↔ ru ↔ en) and by words (SQLite FTS5 over lowercased text, lemmas, a uk/ru letter
  skeleton and Latin keys — тесла/tesla, гарантія/гарантия, джуніпер/juniper all meet).
- Case, ё/е and apostrophes never matter. One phrasing in any language is usually enough; for exhaustive
  answers also try a paraphrase or the bare key term.
- Results are ~10-message windows: `match: "best"` = closest by meaning, `"keyword"` = contains the query
  words. Marked messages carry a `link`; any message links as `https://t.me/teslam3y/<id>`. Always cite
  links.
- Filters: `since` / `until` (YYYY-MM-DD, Kyiv, inclusive), `author` (name fragment or id).
  `mode="keyword"` for exact terms, codes and numbers (hw4, 2024.8.9); `rerank=true` adds a
  cross-encoder pass (slower, not yet shown to help on this chat).
- The first search in a session starts the embedding model on the GPU (~1.5 s, up to ~2 GB VRAM); later
  searches take 0.3–1 s. The model stops with the session.

## Statistics
`sql` is read-only SQLite: `messages(tg_id, ts unix UTC, author_id, author, reply_to, text, norm, media,
fwd)`. Kyiv dates: `datetime(ts, 'unixepoch', 'localtime')`. Case-free text match: `norm LIKE '%…%'`
with a lowercase pattern.

## Code and data
- `tgsearch/` — Python package managed by uv; tests: `uv run pytest` (< 2 s, no GPU).
- `data/tgsearch.db` — messages, FTS5 and trigram indexes, windows, sqlite-vec vectors.
- `models/` — BGE-M3 and bge-reranker-v2-m3 GGUF; `.runtime/llama/` — llama.cpp Vulkan build.
- CLI: `tgs search "…"`, `tgs info`, `tgs index <result.json>`.
- `TGSEARCH_DEVICE=cpu` keeps the models off the GPU.

## Updating the data
New Telegram Desktop export: chat → ⋮ → Export chat history → JSON, no media. With a date range the
file stays empty for ~20 min while Telegram scans from the first message — don't cancel. Then
`tgs index <path>/result.json`: only new or edited messages and changed windows are re-embedded.
