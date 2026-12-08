import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Message:
    tg_id: int
    ts: int
    author_id: str
    author: str
    reply_to: int | None
    text: str
    media: str | None
    fwd: str | None


def flatten(text: str | list) -> str:
    if isinstance(text, str):
        return text
    return "".join(part if isinstance(part, str) else part.get("text", "") for part in text)


def _media(raw: dict) -> str | None:
    if raw.get("media_type"):
        return raw["media_type"]
    return next((kind for kind in ("photo", "file", "poll") if kind in raw), None)


def parse_message(raw: dict) -> Message | None:
    if raw.get("type") != "message":
        return None
    text = flatten(raw.get("text_entities") or raw.get("text") or "")
    if question := flatten((raw.get("poll") or {}).get("question") or ""):
        text = f"{question}\n{text}" if text else question
    return Message(
        tg_id=raw["id"],
        ts=int(raw["date_unixtime"]),
        author_id=raw.get("from_id") or "",
        author=raw.get("from") or "Deleted Account",
        reply_to=raw.get("reply_to_message_id"),
        text=text.strip(),
        media=_media(raw),
        fwd=raw.get("forwarded_from"),
    )


def load_export(path: Path) -> tuple[str, list[Message]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    messages = [m for raw in data["messages"] if (m := parse_message(raw))]
    return data.get("name", ""), messages
