from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP


@dataclass(frozen=True)
class FinancialValue:
    ticker: str
    year: int
    metric: str
    amount: Decimal
    unit: str

    def __post_init__(self):
        if not isinstance(self.amount, Decimal):
            raise TypeError("Financial amounts must use Decimal")

        if not self.amount.is_finite():
            raise ValueError("Financial amount must be finite")


def check_compatible(a, b):
    if a.ticker != b.ticker:
        raise ValueError("Company mismatch")

    if a.year != b.year:
        raise ValueError("Fiscal year mismatch")

    if a.unit != b.unit:
        raise ValueError("Unit mismatch")


def gross_profit(revenue, cost):
    check_compatible(revenue, cost)

    if revenue.metric != "revenue":
        raise ValueError("Expected revenue")

    if cost.metric != "cost_of_revenue":
        raise ValueError("Expected cost of revenue")

    return FinancialValue(
        ticker=revenue.ticker,
        year=revenue.year,
        metric="gross_profit",
        amount=revenue.amount - cost.amount,
        unit=revenue.unit,
    )


def gross_margin(profit, revenue):
    check_compatible(profit, revenue)

    if profit.metric != "gross_profit":
        raise ValueError("Expected gross profit")

    if revenue.metric != "revenue":
        raise ValueError("Expected revenue")

    if revenue.amount <= 0:
        raise ValueError("Positive revenue required")

    percentage = (
        profit.amount / revenue.amount * Decimal("100")
    ).quantize(
        Decimal("0.01"),
        rounding=ROUND_HALF_UP
    )

    return FinancialValue(
        ticker=revenue.ticker,
        year=revenue.year,
        metric="gross_margin",
        amount=percentage,
        unit="percent",
    )
