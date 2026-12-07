import pytest

from neuroroute.nodes.calculator import CalcError, evaluate, format_number, run


def test_basic_arithmetic():
    assert evaluate("(3+4)*2") == 14
    assert evaluate("10/4") == 2.5
    assert evaluate("2^10") == 1024
    assert evaluate("1,200 + 300") == 1500
    assert evaluate("20% * 50") == 10
    assert evaluate("3 × 4 ÷ 2") == 6
    assert evaluate("sqrt(16) + abs(-2)") == 6
    assert evaluate("5*3 = 15") == 15


@pytest.mark.parametrize("bad", [
    "__import__('os').system('dir')", "open('x')", "a + 1", "[1,2]", "lambda: 1",
    "9**9**9", "1/0", "().__class__", "",
])
def test_rejects_unsafe_or_invalid(bad):
    with pytest.raises(CalcError):
        evaluate(bad)


def test_run_and_format():
    assert run("7*6") == ("42", True, None)
    assert run(None)[1] is False
    assert format_number(2.5) == "2.5"
    assert format_number(3.0) == "3"
