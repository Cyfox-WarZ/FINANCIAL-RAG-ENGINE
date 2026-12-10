import re
from decimal import Decimal

from rag.numeric_grounding import SCALES, get_default_unit
from rag.statement_extraction import AMOUNT, LABELS


METRIC_PATTERNS = {
    "cost_of_revenue": r"\bcost of (?:revenues?|sales)\b",
    "gross_profit": r"\bgross profit\b",
    "operating_cash_flow": (
        r"\b(?:operating cash flow|cash (?:flow )?from operations|"
        r"(?:net )?cash (?:(?:provided|generated) by|from) operating activities)\b"
    ),
    "operating_income": r"\b(?:operating income|income from operations)\b",
    "net_income": r"\bnet income\b",
    "total_assets": r"\btotal assets\b",
    "revenue": r"\b(?:revenues?|net sales)\b",
}

ROW_LABELS = {
    **LABELS,
    "operating_income": rf"(?:total )?{LABELS['operating_income']}",
    "operating_cash_flow": (
        r"(?:net )?cash (?:(?:(?:provided|generated) by|from) "
        r"operating activities|from operations)"
    ),
    "total_assets": r"total assets",
}

YEAR = r"(?:19|20)\d{2}"
YEAR_HEADER = re.compile(rf"(?m)^[ \t]*({YEAR}(?:[ \t]+{YEAR}){{1,2}})[ \t]*$")
DATE = rf"[A-Za-z]+ \d{{1,2}},[ \t]*({YEAR})"
DATE_HEADER = re.compile(rf"(?m)^[ \t]*{DATE}[ \t]+{DATE}(?:[ \t]+{DATE})?[ \t]*$")
VERTICAL_HEADER = re.compile(
    rf"(?im)^ *year ended [A-Za-z]+ \d{{1,2}},[ \t]*\n"
    rf"\s*({YEAR})\s*\n\s*({YEAR})(?:\s*\n\s*({YEAR}))?[ \t]*$"
)
ROW_AMOUNT = rf"\(?[ \t]*\$?\s*[-\u2212]?{AMOUNT}\)?"
CHUNK_POSITION = re.compile(r"-p(\d+)-c(\d+)$")


def claim_metric(line):
    for metric, pattern in METRIC_PATTERNS.items():
        if re.search(pattern, line, re.I):
            return metric
    return None


def claim_year(line):
    years = set(map(int, re.findall(rf"\b(?:FY\s*)?({YEAR})\b", line, re.I)))
    return next(iter(years)) if len(years) == 1 else None


def column_years(text):
    headers = {tuple(map(int, header.split())) for header in YEAR_HEADER.findall(text)}
    headers.update(
        tuple(int(year) for year in groups if year)
        for pattern in (VERTICAL_HEADER, DATE_HEADER)
        for groups in pattern.findall(text)
    )
    return next(iter(headers)) if len(headers) == 1 else ()


def statement_values(document, metric, year):
    text = document.get("text", "")
    unit = get_default_unit(text)
    years = column_years(text)
    if unit is None or len(set(years)) != len(years) or year not in years:
        return set()

    filing_year = document.get("fiscal_year")
    if filing_year is not None and set(years) != set(
        range(filing_year - len(years) + 1, filing_year + 1)
    ):
        return set()

    label = ROW_LABELS[metric]
    fields = r"\s+".join([rf"({ROW_AMOUNT})"] * len(years))
    rows = set(re.findall(
        rf"(?im)^[ \t]*(?:{label})\s+{fields}[ \t]*$",
        document.get("row_text", text),
    ))
    if len(rows) != 1:
        return set()

    raw = re.sub(r"[\s$,]", "", next(iter(rows))[years.index(year)])
    if raw.startswith("(") != raw.endswith(")"):
        return set()
    value = Decimal(raw.strip("()").replace("\u2212", "-"))
    return {("scaled", (-abs(value) if raw.startswith("(") else value) * SCALES[unit])}


def evidence_for_claim(line, evidence):
    from rag.direct_answers import COMPANY_ALIASES

    named = {
        ticker for ticker, aliases in COMPANY_ALIASES.items()
        if any(re.search(rf"\b{re.escape(alias)}\b", line, re.I) for alias in aliases)
    }
    if not named:
        return evidence
    return [
        document for document in evidence
        if document.get("ticker") is None or document["ticker"] in named
    ]


def scoped_values(line, evidence, all_evidence=None):
    metric = claim_metric(line)
    year = claim_year(line)
    if metric is None or year is None:
        return None
    values = set()
    for document in evidence:
        contextualized = inherit_statement_context(document, all_evidence or evidence)
        values.update(statement_values(contextualized, metric, year))
    return values


def inherit_statement_context(document, evidence):
    fields = ("ticker", "fiscal_year", "source")
    scope = tuple(document.get(field) for field in fields)
    text = document.get("text", "")
    order = CHUNK_POSITION.search(document.get("chunk_id", ""))
    if None in scope or order is None or (column_years(text) and get_default_unit(text)):
        return document

    preceding = {}
    for candidate in evidence:
        if tuple(candidate.get(field) for field in fields) != scope:
            continue
        match = CHUNK_POSITION.search(candidate.get("chunk_id", ""))
        if match:
            preceding[tuple(map(int, match.groups()))] = candidate

    page, chunk = map(int, order.groups())
    context = text
    context_ids = []
    for _ in range(3):
        if chunk:
            chunk -= 1
        else:
            page -= 1
            chunk = max((c for p, c in preceding if p == page), default=-1)
        if (page, chunk) not in preceding:
            break
        candidate = preceding[page, chunk]
        context = candidate["text"] + "\n" + context
        context_ids.append(candidate["chunk_id"])
        if column_years(context) and get_default_unit(context):
            # Only the cited chunk can supply amounts.
            return {
                **document, "text": context, "row_text": text,
                "context_chunk_ids": context_ids,
            }
    return document
