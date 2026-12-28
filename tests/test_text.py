from finance_rag.text import query_terms, required_terms, split_sentences, stem, tokenize


def test_tokenize_drops_stopwords_and_lowercases():
    assert tokenize("What is the Revenue of the company?") == [stem("revenue")]


def test_quarter_shorthand_meets_the_long_form():
    assert {"third", "quarter"} <= set(tokenize("Q3 results"))
    assert {"third", "quarter"} <= set(tokenize("third quarter results"))


def test_stem_joins_word_forms():
    assert stem("payments") == stem("payment")
    assert stem("approved") == stem("approve") == stem("approval")


def test_stem_leaves_numbers_and_short_words_alone():
    assert stem("2025") == "2025"
    assert stem("cash") == "cash"


def test_numbers_keep_decimals_and_lose_thousands_separators():
    assert "4.76" in tokenize("USD 4.76 million")
    assert "10000" in tokenize("above USD 10,000")


def test_synonyms_only_apply_when_expanding():
    assert stem("revenue") not in tokenize("sales")
    assert stem("revenue") in tokenize("sales", expand=True)


def test_query_terms_carry_their_alternatives():
    terms = query_terms("How much profit in Q2?")
    assert {stem("net"), stem("income")} <= terms["profit"]
    assert terms["q2"] == {"q2", "second"}


def test_required_terms_are_numbers_and_names():
    assert required_terms("What are the terms with Rio Software in 2025?") == {"2025", "rio", "softwar"}


def test_required_terms_ignore_the_first_word_and_quarter_labels():
    assert required_terms("How much did the company sell in Q3?") == set()


def test_split_sentences_does_not_break_decimals():
    assert split_sentences("Revenue was USD 4.76 million. Margin was 33.8 percent.") == [
        "Revenue was USD 4.76 million.",
        "Margin was 33.8 percent.",
    ]


def test_recognises_questions_that_ask_for_a_reason():
    from finance_rag.text import asks_why

    assert asks_why("Why did revenue grow?") and asks_why("What drove the result in Q3?")
    assert not asks_why("How much did the company sell?")


def test_reason_sentences_must_mention_the_subject():
    from finance_rag.text import reason_sentences

    text = "Revenue grew because two contracts started. Headcount was 231 people."
    assert reason_sentences("Why did revenue grow?", text) == ["Revenue grew because two contracts started."]
    assert reason_sentences("Why did headcount change?", text) == []
