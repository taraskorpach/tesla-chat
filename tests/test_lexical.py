from tgsearch.db import connect
from tgsearch.export import Message
from tgsearch.filters import Filters
from tgsearch.ingest import ingest
from tgsearch.lexical import match_expression, search_messages, search_substrings
from tgsearch.normalize import normalize


def msg(tg_id, text, ts=1700000000, author_id="user1"):
    return Message(tg_id, ts + tg_id, author_id, "Олег", None, text, None, None)


def db(tmp_path, *messages):
    con = connect(tmp_path / "t.db")
    ingest(con, list(messages))
    return con


def test_stop_words_are_dropped_and_long_words_get_a_prefix():
    expr = match_expression(normalize("Як ЗАРЯДЖАТИ на морозі"))
    assert 'norm : "як"' not in expr and 'norm : "на"' not in expr
    assert 'norm : "заряджа" *' in expr and 'norm : "моро" *' in expr


def test_only_stop_words_give_no_expression():
    assert match_expression("як на що") is None


def test_search_is_case_insensitive_and_matches_other_word_forms(tmp_path):
    con = db(tmp_path, msg(1, "Тесла погано ЗАРЯДЖАЄТЬСЯ"), msg(2, "купив нові шини"), msg(3, "зарядка на морозі"))
    assert set(search_messages(con, normalize("зарядка"), Filters())) == {1, 3}
    assert search_messages(con, normalize("ШИНИ"), Filters()) == [2]


def test_ukrainian_query_finds_russian_cognate_and_latin_brand(tmp_path):
    con = db(tmp_path, msg(1, "гарантия закончилась"), msg(2, "Tesla в сервісі"))
    assert search_messages(con, normalize("гарантія"), Filters()) == [1]
    assert search_messages(con, normalize("тесла"), Filters()) == [2]


def test_filters_narrow_by_time_and_author(tmp_path):
    con = db(tmp_path, msg(1, "шини", author_id="user1"), msg(2, "шини", author_id="user2"))
    assert search_messages(con, "шини", Filters(author_ids=("user2",))) == [2]
    assert search_messages(con, "шини", Filters(since=1700000002)) == [2]


def test_substring_search_finds_versions_and_codes(tmp_path):
    con = db(tmp_path, msg(1, "після оновлення 2024.8.9 все ок"), msg(2, "у мене HW4"))
    assert search_substrings(con, normalize("2024.8"), Filters()) == [1]
    assert search_substrings(con, normalize("hw4"), Filters()) == [2]
