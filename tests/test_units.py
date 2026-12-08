from tgsearch.units import Line, build_windows, render, sessions, window_starts


def line(tg_id, ts, text="текст", reply_to=None, author="a"):
    return Line(tg_id, ts, author, text, reply_to)


def test_window_starts_cover_the_tail_with_half_overlap():
    assert window_starts(4) == [0]
    assert window_starts(10) == [0]
    assert window_starts(20) == [0, 5, 10]
    assert window_starts(23) == [0, 5, 10, 13]


def test_sessions_split_on_a_long_pause():
    parts = sessions([line(1, 0), line(2, 60), line(3, 60 + 31 * 60)])
    assert [[l.tg_id for l in s] for s in parts] == [[1, 2], [3]]


def test_reply_to_a_message_outside_the_window_carries_its_parent():
    parent, inside, reply = line(1, 0, "питання", author="q"), line(2, 10), line(3, 20, "відповідь", reply_to=1)
    by_id = {l.tg_id: l for l in (parent, inside, reply)}
    assert render([inside, reply], by_id) == "a: текст\n↪ q: питання\na: відповідь"
    assert "↪" not in render([parent, inside, reply], by_id)


def test_windows_have_stable_keys_and_time_bounds():
    units = build_windows([line(i, i * 60) for i in range(1, 13)])
    assert [u.key for u in units] == ["w:1:10", "w:3:12"]
    assert (units[0].ts_start, units[0].ts_end) == (60, 600)
