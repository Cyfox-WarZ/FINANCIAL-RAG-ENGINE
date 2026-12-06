import re
from decimal import Decimal
from rag.statement_extraction import LABELS, AMOUNT

METRIC_PATTERNS = {
    "cost_of_revenue": r"\bcost of (?:revenues?|sales)\b",
    "gross_profit": r"\bgross profit\b",
    "operating_income": r"\boperating income\b",
    "net_income": r"\bnet income\b",
    "revenue": r"\b(?:revenues?|net sales)\b",
}


def claim_metric(line):
    for metric, pattern in METRIC_PATTERNS.items():
        if re.search(pattern, line, re.I):
            return metric
    return None


def claim_year(line):
    years = set(map(int, re.findall(
        r"\b(?:FY\s*)?((?:19|20)\d{2})\b",
        line,
        re.I,
    )))
    return next(iter(years)) if len(years) == 1 else None


def statement_values(document, metric, year):
    text = document.get("text", "")

    if not re.search(r"\(\s*(?:dollars\s+)?in millions\b", text, re.I):
        return set()

    headers = re.findall(
        r"(?m)^[ \t]*((?:19|20)\d{2})[ \t]+"
        r"((?:19|20)\d{2})[ \t]+"
        r"((?:19|20)\d{2})[ \t]*$",
        text,
    )

    if len(set(headers)) != 1:
        return set()

    years = tuple(map(int, headers[0]))

    if len(set(years)) != 3 or year not in years:
        return set()

    filing_year = document.get("fiscal_year")

    if filing_year is not None and set(years) != {
        filing_year, filing_year - 1, filing_year - 2
    }:
        return set()

    label = LABELS[metric]

    rows = re.findall(
        rf"(?im)^[ \t]*(?:{label})[ \t]+"
        rf"\$?[ \t]*({AMOUNT})[ \t]+"
        rf"\$?[ \t]*({AMOUNT})[ \t]+"
        rf"\$?[ \t]*({AMOUNT})[ \t]*$",
        text,
    )

    if len(set(rows)) != 1:
        return set()

    value = Decimal(rows[0][years.index(year)].replace(",", ""))

    return {("scaled", value * Decimal("1000000"))}


def scoped_values(line, evidence):
    metric = claim_metric(line)
    year = claim_year(line)

    if metric is None or year is None:
        return None

    values = set()

    for document in evidence:
        values.update(statement_values(document, metric, year))

    return values
