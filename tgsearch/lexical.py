import sqlite3

from .filters import Filters
from .normalize import lex_forms, words

STOP = frozenset("""
а але б би був була були було бути в вам вас вже ви від він во вона вони воно все всі всіх де для до дуже
є ж же з за зі й і із її їх його коли краще лише мене мені ми мій мої можна на над нам нас не ні ну о от ось
по при про просто так також там тебе теж ти тобі той тому треба ту тут у хто це цей ці ця чи що щоб як яка
який яке які якщо без бы был была были было быть вот все всё вы да даже его ее её еще ещё если есть или им
их к как ко когда кто ли лучше меня мне может можно мы надо нас него нет ни них но об он она они оно от
очень под после сам свой себе себя со тебя то тоже только ты уже чем что чтобы это эти этот я a an and are
as at be by can do does for from how i in is it my no not of on or that the this to was we what with you
""".split())


def match_expression(qnorm: str) -> str | None:
    """FTS5 query OR-ing each word, its truncation prefix and its lemma/Latin forms."""
    terms: list[str] = []
    for word in dict.fromkeys(w for w in words(qnorm) if len(w) > 1 and w not in STOP):
        terms.append(f'norm : "{word}"')
        if word.isalpha() and len(word) >= 5:
            terms.append(f'norm : "{word[:max(4, len(word) - 2)]}" *')
        terms.extend(f'lex : "{form}"' for form in lex_forms(word))
    return " OR ".join(dict.fromkeys(terms)) or None


def search_messages(con: sqlite3.Connection, qnorm: str, filters: Filters, limit: int = 400) -> list[int]:
    expr = match_expression(qnorm)
    if not expr:
        return []
    where, params = filters.sql()
    rows = con.execute(
        "SELECT messages_fts.rowid AS tg_id FROM messages_fts JOIN messages m ON m.tg_id = messages_fts.rowid"
        f" WHERE messages_fts MATCH ?{where} ORDER BY bm25(messages_fts, 2.0, 1.0) LIMIT ?",
        [expr, *params, limit]).fetchall()
    return [r["tg_id"] for r in rows]


def search_substrings(con: sqlite3.Connection, qnorm: str, filters: Filters, limit: int = 200) -> list[int]:
    """Exact substring hits for tokens with digits (versions, prices, codes like hw4), via trigrams."""
    needles = [t.replace('"', "") for t in qnorm.split() if len(t) >= 3 and any(ch.isdigit() for ch in t)]
    if not needles:
        return []
    where, params = filters.sql()
    rows = con.execute(
        "SELECT messages_tri.rowid AS tg_id FROM messages_tri JOIN messages m ON m.tg_id = messages_tri.rowid"
        f" WHERE messages_tri MATCH ?{where} ORDER BY bm25(messages_tri) LIMIT ?",
        [" OR ".join(f'"{n}"' for n in needles), *params, limit]).fetchall()
    return [r["tg_id"] for r in rows]
