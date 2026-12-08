import hashlib
from dataclasses import dataclass

SESSION_GAP = 30 * 60
WINDOW = 10
STRIDE = 5
LINE_CHARS = 400
PARENT_CHARS = 150
UNIT_CHARS = 4000


@dataclass(frozen=True, slots=True)
class Line:
    tg_id: int
    ts: int
    author: str
    norm: str
    reply_to: int | None


@dataclass(frozen=True, slots=True)
class Unit:
    key: str
    msg_ids: tuple[int, ...]
    ts_start: int
    ts_end: int
    text: str

    @property
    def text_hash(self) -> str:
        return hashlib.sha1(self.text.encode()).hexdigest()


def sessions(lines: list[Line], gap: int = SESSION_GAP) -> list[list[Line]]:
    out: list[list[Line]] = []
    for line in lines:
        if out and line.ts - out[-1][-1].ts <= gap:
            out[-1].append(line)
        else:
            out.append([line])
    return out


def window_starts(n: int, size: int = WINDOW, stride: int = STRIDE) -> list[int]:
    if n <= size:
        return [0]
    starts = list(range(0, n - size + 1, stride))
    if starts[-1] + size < n:
        starts.append(n - size)
    return starts


def render(window: list[Line], by_id: dict[int, Line]) -> str:
    """Author-prefixed lines; a reply whose parent lies outside the window gets the parent as context."""
    inside = {line.tg_id for line in window}
    out = []
    for line in window:
        parent = by_id.get(line.reply_to) if line.reply_to else None
        if parent and parent.tg_id not in inside:
            out.append(f"↪ {parent.author}: {parent.norm[:PARENT_CHARS]}")
        out.append(f"{line.author}: {line.norm[:LINE_CHARS]}")
    return "\n".join(out)[:UNIT_CHARS]


def build_windows(lines: list[Line]) -> list[Unit]:
    by_id = {line.tg_id: line for line in lines}
    units = []
    for session in sessions(lines):
        for start in window_starts(len(session)):
            window = session[start:start + WINDOW]
            units.append(Unit(
                key=f"w:{window[0].tg_id}:{window[-1].tg_id}",
                msg_ids=tuple(line.tg_id for line in window),
                ts_start=window[0].ts,
                ts_end=window[-1].ts,
                text=render(window, by_id),
            ))
    return units
