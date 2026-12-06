import re
from decimal import Decimal

ROWS = {
    "revenue": "Total revenue",
    "cost_of_revenue": "Total cost of revenue",
    "gross_profit": "Gross margin",
    "operating_income": "Operating income",
    "net_income": "Net income",
}

AMOUNT = r"(?:\d{1,3}(?:,\d{3})+|\d+)"

def extract_fragmented_statement(documents):
    if not documents:
        return None

    scope = {
        (d["ticker"], d["fiscal_year"], d["source"])
        for d in documents
    }

    if len(scope) != 1:
        return None

    docs = sorted(
        documents,
        key=lambda d: (
            d["page"],
            int(d["chunk_id"].rsplit("-c", 1)[-1])
        )
    )

    pages = sorted({d["page"] for d in docs})

    if pages != list(range(pages[0], pages[-1] + 1)):
        return None

    text = "\n".join(d["text"] for d in docs)

    heading = re.search(
        r"(?im)^INCOME STATEMENTS\s*$",
        text
    )

    if not heading:
        return None

    text = text[heading.end():]

    text = re.split(
        r"(?im)^COMPREHENSIVE INCOME STATEMENTS\s*$",
        text,
        maxsplit=1
    )[0]

    if not re.search(
        r"\(In millions,\s*except per share amounts\)",
        text,
        re.I
    ):
        return None

    header = re.search(
        r"Year Ended June 30,\s*"
        r"(\d{4})\s+(\d{4})\s+(\d{4})",
        text,
        re.I
    )

    if not header:
        return None

    years = tuple(map(int, header.groups()))

    ticker, filing_year, source = next(iter(scope))

    if years != (
        filing_year,
        filing_year - 1,
        filing_year - 2
    ):
        return None

    values = {}

    for metric, label in ROWS.items():
        pattern = (
            rf"(?im)^{re.escape(label)}[ \t]*\n"
            rf"\s*\$?\s*({AMOUNT})"
            rf"\s*\$?\s*({AMOUNT})"
            rf"\s*\$?\s*({AMOUNT})"
            r"[ \t]*(?=\n|$)"
        )

        matches = list(re.finditer(pattern, text))

        if len(matches) != 1:
            return None

        values[metric] = {
            year: Decimal(value.replace(",", ""))
            for year, value in zip(
                years, matches[0].groups()
            )
        }

    for year in years:
        if (
            values["revenue"][year]
            - values["cost_of_revenue"][year]
            != values["gross_profit"][year]
        ):
            return None

    return {
        "ticker": ticker,
        "filing_year": filing_year,
        "source": source,
        "unit": "USD millions",
        "years": years,
        "values": values,
        "chunk_ids": [d["chunk_id"] for d in docs],
    }
