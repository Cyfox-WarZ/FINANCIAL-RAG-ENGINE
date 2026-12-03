import pytest

from rag.financial_tables import (
    detect_metrics,
    financial_score,
    extract_financial_numbers
)


@pytest.mark.parametrize("value", [
    "245,122",
    "245122",
    "12.75",
    "(4,500)",
    "$850",
    "74.9%",
    "-450"
])
def test_financial_number_formats(value):
    assert len(extract_financial_numbers(value)) == 1


def test_ignore_bare_years():
    assert extract_financial_numbers("2023 2024 2025") == []


def test_unformatted_financial_table():
    text = "Total revenue 245122 211915 198270"
    assert financial_score(text, "revenue") >= 20


def test_decimal_financial_table():
    text = "Total revenue 245.12 211.91 198.27"
    assert financial_score(text, "revenue") >= 20


def test_small_financial_values():
    text = "Total revenue\n850\n725\n610"
    assert financial_score(text, "revenue") >= 20


def test_accounting_negative_values():
    text = "Net income\n(450)\n(320)\n(210)"
    assert financial_score(text, "net_income") >= 16


def test_net_profit_margin():
    assert set(detect_metrics("Calculate net profit margin")) == {
        "net_income", "revenue"
    }


def test_operating_profit_margin():
    assert set(detect_metrics("Calculate operating profit margin")) == {
        "operating_income", "revenue"
    }


def test_top_line_alias():
    assert detect_metrics("Compare top line growth") == ["revenue"]


def test_cash_flow_alias():
    assert detect_metrics("Cash flow from operations") == [
        "operating_cash_flow"
    ]


def test_substring_false_positive():
    assert detect_metrics("Explain salesmanship") == []


def test_unrelated_margin():
    assert detect_metrics("Explain margin of error") == []


def test_background_keywords_without_metric():
    text = "In millions\nYear ended\nGross profit"
    assert financial_score(text, "total_assets") == 0


def test_prose_not_numeric_table():
    text = "Revenue increased in 2024 by 15% to 245,122."
    assert financial_score(text, "revenue") < 9


def test_plural_revenue_statement():
    text = "Total revenues $ 307,394 $ 350,018"
    assert financial_score(text, "revenue") >= 17
