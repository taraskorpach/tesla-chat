from tgsearch.export import flatten, parse_message


def raw(**overrides):
    base = {"id": 7, "type": "message", "date_unixtime": "1700000000", "from": "Олег", "from_id": "user1",
            "text": "", "text_entities": []}
    return {**base, **overrides}


def test_flatten_joins_plain_strings_and_entities():
    assert flatten(["Дивись ", {"type": "link", "text": "tesla.com"}, "!"]) == "Дивись tesla.com!"
    assert flatten("просто текст") == "просто текст"


def test_parse_message_reads_entities_reply_and_media():
    msg = parse_message(raw(text_entities=[{"type": "plain", "text": "Фото зарядки"}], reply_to_message_id=3,
                            photo="photos/1.jpg"))
    assert (msg.text, msg.reply_to, msg.media, msg.ts) == ("Фото зарядки", 3, "photo", 1700000000)


def test_service_messages_are_skipped_and_deleted_authors_named():
    assert parse_message(raw(type="service")) is None
    assert parse_message(raw(**{"from": None})).author == "Deleted Account"


def test_poll_question_becomes_text():
    msg = parse_message(raw(poll={"question": "Яку шину брати?", "answers": []}))
    assert msg.text == "Яку шину брати?"
