import pytest

from tgsearch.db import connect
from tgsearch.export import Message
from tgsearch.ingest import ingest
from tgsearch.reads import context, run_sql, thread


@pytest.fixture
def con(tmp_path):
    con = connect(tmp_path / "r.db")
    replies = {3: 1, 4: 3, 6: 1}
    ingest(con, [Message(i, 1_700_000_000 + i, "user1", "Олег", replies.get(i), f"повідомлення {i}", None, None)
                 for i in range(1, 9)])
    return con


def ids(messages):
    return [m["id"] for m in messages]


def test_context_surrounds_and_marks_the_target(con):
    around = context(con, 5, before=2, after=1)
    assert ids(around) == [3, 4, 5, 6]
    assert [m.get("match") for m in around] == [None, None, "target", None]


def test_thread_walks_up_to_the_root_and_collects_its_replies(con):
    assert ids(thread(con, 4)) == [1, 3, 4, 6]


def test_sql_is_read_only_and_capped(con):
    assert run_sql(con, "SELECT COUNT(*) AS n FROM messages")["rows"] == [[8]]
    assert run_sql(con, "SELECT tg_id FROM messages", limit=3)["truncated"] is True
    with pytest.raises(ValueError):
        run_sql(con, "DELETE FROM messages")
