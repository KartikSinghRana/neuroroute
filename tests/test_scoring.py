from neuroroute.scoring import (extract_answer, extract_expr, extract_letter, grade, max_f1,
                                parse_number)


def test_extract_answer_last_line():
    txt = "Let me think.\nANSWER: 12\nWait, recompute.\nANSWER: 14"
    assert extract_answer(txt) == "14"


def test_extract_answer_markdown_and_missing():
    assert extract_answer("**Answer:** B") == "B"
    assert extract_answer("**ANSWER: C**") == "C"
    assert extract_answer("no final line here") is None
    assert extract_answer("reasoning\n\nANS: D") == "D"
    assert extract_answer("the answer is clear") is None


def test_extract_expr():
    assert extract_expr("reasoning\nEXPR: (3+4)*2") == "(3+4)*2"
    assert extract_expr("nothing") is None


def test_parse_number():
    assert parse_number("$1,200.50") == 1200.5
    assert parse_number("18 apples") == 18
    assert parse_number("-3") == -3
    assert parse_number("3/4") == 0.75
    assert parse_number("none") is None


def test_numeric_grade():
    assert grade("numeric", "$18", "18")
    assert grade("numeric", "18.0 dollars", "18")
    assert not grade("numeric", "17", "18")
    assert grade("numeric", "1,000", "1000")


def test_letters():
    assert extract_letter("B") == "B"
    assert extract_letter("(c)") == "C"
    assert extract_letter("D) Paris") == "D"
    assert extract_letter("Option A") == "A"
    assert grade("mcq", "b.", "B")
    assert not grade("mcq", "A", "B")
    assert not grade("mcq", None, "B")


def test_squad_f1():
    assert max_f1("the Eiffel Tower", ["Eiffel Tower"]) == 1.0
    assert grade("f1", "Denver Broncos", ["Denver Broncos", "Broncos"])
    assert not grade("f1", "Carolina Panthers", ["Denver Broncos"])
    assert grade("f1", "in 1876 in Paris", ["1876"]) is False  # F1 = 0.4
