import pytest

from tools_chat import calculate, days_between


@pytest.mark.parametrize(
    "a, b, operation, expected",
    [
        (2, 3, "add", 5),
        (10, 4, "subtract", 6),
        (6, 7, "multiply", 42),
        (9, 2, "divide", 4.5),
    ],
)
def test_operations(a, b, operation, expected):
    assert calculate(a, b, operation) == expected


def test_divide_by_zero():
    assert calculate(5, 0, "divide") == "Error: division by zero"


def test_unknown_operation():
    assert calculate(2, 3, "power") == "Error: unknown operation power"


@pytest.mark.parametrize(
    "start, end, expected",
    [
        ("2026-05-05", "2026-05-05", 0),
        ("2026-03-01", "2026-11-30", 274),
        ("2024-02-28", "2024-03-01", 2),
    ],
)
def test_days_between(start, end, expected):
    assert days_between(start, end) == expected


def test_days_between_negative():
    result = days_between("2026-11-30", "2026-03-01")
    assert result < 0
    assert result == -274


def test_days_between_invalid():
    result = days_between("2026-13-45", "2026-03-01")
    assert isinstance(result, str)
    assert result.startswith("Error:")
