import re
import unicodedata
from functools import lru_cache

import simplemma

LANGS = ("uk", "ru", "en")

_APOSTROPHES = str.maketrans({c: "'" for c in "ʼ’‘`´ʹ′"})
_INVISIBLE = re.compile("[­​-‏⁠﻿́]")
_ELONGATED = re.compile(r"([^\W\d_])\1{2,}")
_SPACES = re.compile(r"\s+")
_WORD = re.compile(r"[^\W_]+")
# Ukrainian/Russian letter pairs collapse so cognates like гарантія/гарантия share one form.
_SKELETON = str.maketrans({
    "ґ": "г", "є": "е", "ї": "и", "і": "и", "ы": "и", "э": "е", "й": "и",
    "ъ": None, "ь": None, "'": None,
})
_CYR_TO_LAT = str.maketrans({
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ж": "z", "з": "z",
    "и": "i", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
    "с": "s", "т": "t", "у": "u", "ф": "f", "х": "h", "ц": "c", "ч": "c", "ш": "s",
    "щ": "s", "ю": "u", "я": "a",
})
_LATIN_FOLDS = (("sh", "s"), ("ch", "c"), ("zh", "z"), ("kh", "h"), ("ts", "c"),
                ("ph", "f"), ("ck", "k"), ("q", "k"), ("w", "v"), ("y", "i"))
_DOUBLED = re.compile(r"(.)\1+")


def normalize(text: str) -> str:
    """The one form both the index and queries use: case, ё, apostrophes and noise folded."""
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE.sub("", text).translate(_APOSTROPHES).casefold().replace("ё", "е")
    text = _ELONGATED.sub(r"\1", text)
    return _SPACES.sub(" ", text).strip()


def fts_text(norm: str) -> str:
    return norm.replace("'", "")


def words(norm: str) -> list[str]:
    return _WORD.findall(fts_text(norm))


def latin_key(skeleton: str) -> str:
    key = skeleton.replace("дж", "j").translate(_CYR_TO_LAT)
    for src, dst in _LATIN_FOLDS:
        key = key.replace(src, dst)
    return _DOUBLED.sub(r"\1", key)


@lru_cache(maxsize=None)
def lex_forms(word: str) -> tuple[str, ...]:
    """Lemma skeleton and Latin keys, so uk/ru spellings and тесла/tesla meet in the index.

    The word's own Latin key is kept too: the lemmatizer maps brands onto real words (тесла → тесло).
    """
    if not word.isalpha():
        return (word,)
    skeleton = simplemma.lemmatize(word, lang=LANGS).casefold().translate(_SKELETON)
    own_key = latin_key(word.translate(_SKELETON))
    return tuple(dict.fromkeys(f for f in (skeleton, latin_key(skeleton), own_key) if f))


def lex_text(norm: str) -> str:
    return " ".join(form for word in words(norm) for form in lex_forms(word))
