from decimal import Decimal, ROUND_HALF_UP
from rag.fragmented_statements import STATEMENT_TOTAL_ROWS

SUPPORTED_METRICS = {
    "revenue",
    "cost_of_revenue",
    "gross_profit",
    "gross_margin",
    "net_income",
    "operating_income",
    *STATEMENT_TOTAL_ROWS,
}

def resolve_financial_metric(catalog, ticker, year, metric):
    if metric not in SUPPORTED_METRICS:
        return None

    statement = catalog.get((ticker, year), {})

    if metric in STATEMENT_TOTAL_ROWS:
        statement = statement.get("totals", {}).get(metric, {})
    if "values" not in statement:
        return None

    values = statement["values"]

    if metric == "gross_margin":
        revenue = values["revenue"][year]
        profit = values["gross_profit"][year]

        if revenue <= 0:
            return None

        amount = (
            profit / revenue * Decimal("100")
        ).quantize(
            Decimal("0.01"),
            rounding=ROUND_HALF_UP
        )

        unit = "%"
        operands = ["revenue", "gross_profit"]
    else:
        amount = values.get(metric, {}).get(year)
        if amount is None:
            return None
        unit = statement["unit"]
        operands = [metric]

    provenance = statement.get("provenance", {})
    chunk_ids = []

    for operand in operands:
        chunk_ids.extend(
            provenance.get(operand)
            or statement["chunk_ids"]
        )

    return {
        "ticker": ticker,
        "year": year,
        "metric": metric,
        "amount": str(amount),
        "unit": unit,
        "source": statement["source"],
        "chunk_ids": list(dict.fromkeys(chunk_ids)),
        "statement_chunk_ids": statement["chunk_ids"],
    }
