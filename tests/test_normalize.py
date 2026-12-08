from tgsearch.normalize import latin_key, lex_forms, lex_text, normalize, words


def test_normalize_folds_case_yo_apostrophes_and_noise():
    assert normalize("ЗИМНІ   Шини") == "зимні шини"
    assert normalize("Всё ЕЩЁ") == "все еще"
    assert normalize("п’ять пʼять") == "п'ять п'ять"
    assert normalize("да​ааааа!!!") == "да!!!"
    assert normalize("𝖁𝖆𝖉𝖔𝖘") == "vados"


def test_normalize_keeps_digit_runs():
    assert normalize("1000 грн, 2024.8.9") == "1000 грн, 2024.8.9"


def test_words_drop_apostrophes_so_ukrainian_and_russian_meet():
    assert words("п'ять хвилин") == ["пять", "хвилин"]


def test_ukrainian_and_russian_cognates_share_a_lex_form():
    assert set(lex_forms("гарантії")) & set(lex_forms("гарантии"))
    assert set(lex_forms("сервіс")) & set(lex_forms("сервис"))


def test_cyrillic_and_latin_brand_spellings_share_a_key():
    assert latin_key("тесла") == "tesla" == latin_key("tesla")
    assert set(lex_forms("джуніпер")) & set(lex_forms("juniper"))


def test_codes_and_numbers_pass_through_lex_unchanged():
    assert lex_forms("2000") == ("2000",)
    assert lex_forms("hw4") == ("hw4",)


def test_lex_text_emits_forms_for_every_word():
    assert lex_text("людей") == "людина ludina ludei"


def test_brand_keeps_its_own_key_when_the_lemmatizer_maps_it_to_a_real_word():
    assert "tesla" in lex_forms("тесла")
