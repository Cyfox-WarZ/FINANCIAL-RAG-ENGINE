from decimal import Decimal

import pytest

from rag.financial_calculations import (
    FinancialValue,
    gross_profit,
    gross_margin,
)


def value(metric, amount, ticker="AAPL", year=2024, unit="USD millions"):
    return FinancialValue(
        ticker=ticker,
        year=year,
        metric=metric,
        amount=Decimal(amount),
        unit=unit,
    )


def test_apple_gross_profit():
    result = gross_profit(
        value("revenue", "391035"),
        value("cost_of_revenue", "210352")
    )
    assert result.amount == Decimal("180683")


def test_apple_gross_margin():
    result = gross_margin(
        value("gross_profit", "180683"),
        value("revenue", "391035")
    )
    assert result.amount == Decimal("46.21")


def test_alphabet_gross_profit():
    result = gross_profit(
        value("revenue", "307394", "GOOGL", 2023),
        value("cost_of_revenue", "133332", "GOOGL", 2023)
    )
    assert result.amount == Decimal("174062")


@pytest.mark.parametrize("ticker,year,unit", [
    ("GOOGL", 2024, "USD millions"),
    ("AAPL", 2023, "USD millions"),
    ("AAPL", 2024, "USD billions"),
])
def test_incompatible_operands(ticker, year, unit):
    with pytest.raises(ValueError):
        gross_profit(
            value("revenue", "391035"),
            value("cost_of_revenue", "210352", ticker, year, unit)
        )


def test_reject_zero_revenue():
    with pytest.raises(ValueError):
        gross_margin(
            value("gross_profit", "100"),
            value("revenue", "0")
        )


def test_reject_wrong_metric():
    with pytest.raises(ValueError):
        gross_profit(
            value("revenue", "391035"),
            value("net_income", "93736")
        )
