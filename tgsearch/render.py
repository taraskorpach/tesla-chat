from .config import LINK_BASE

MARKERS = {"best": "★", "keyword": "•", "target": "▶"}


def message_line(m: dict, width: int = 220) -> str:
    text = m["text"].replace("\n", " ")
    return f" {MARKERS.get(m.get('match'), ' ')} {m['time'][11:]} {m['author']}: {text[:width]}"


def _anchor(messages: list[dict]) -> dict:
    for mark in ("best", "keyword", "target"):
        if found := next((m for m in messages if m.get("match") == mark), None):
            return found
    return messages[0]


def as_text(results: list[dict]) -> str:
    if not results:
        return "nothing found"
    blocks = []
    for r in results:
        lines = [f"#{r['rank']}  {r['from']} → {r['to'][11:]}"]
        lines += [message_line(m) for m in r["messages"]]
        lines.append(f"   {LINK_BASE}{_anchor(r['messages'])['id']}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)
