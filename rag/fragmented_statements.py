from bisect import bisect_right
from itertools import accumulate, pairwise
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

STATEMENT_TOTAL_ROWS = {
    "total_assets": r"total assets",
    "operating_cash_flow": (
        r"(?:net )?cash (?:(?:(?:provided|generated) by|from) "
        r"operating activities|from operations)"
    ),
}

TOTAL_STATEMENTS = re.compile(
    r"(?im)^[ \t]*(?:consolidated )?(?:"
    r"(?P<total_assets>balance sheets?)|"
    r"(?P<operating_cash_flow>cash flows? statements?|statements? of cash flows?)"
    r")[ \t]*$"
)
STATEMENT_BOUNDARY = re.compile(
    r"(?im)^[ \t]*(?:"
    r"[^\n]*\bstatements?\b[^\n]*|(?:consolidated )?balance sheets?[^\n]*|"
    r"(?:refer|see) (?:to )?(?:the )?accompanying notes\.?|"
    r"\([^)\n]*(?:thousands?|millions?|billions?|trillions?)[^)\n]*\)[^\n]*|"
    r"(?:as of |years? ended )?[A-Za-z]+ \d{1,2},[^\n]*|"
    r"(?:19|20)\d{2}(?:[ \t]+(?:19|20)\d{2}){1,2}[ \t]*|"
    r"liabilities(?: and (?:stockholders|shareholders)[’'] equity)?[ \t]*:?|"
    r"(?:financing|investing)(?: activities)?[ \t]*:?"
    r")[ \t]*$"
)
SIGNED_AMOUNT = rf"(?:\(\s*\$?\s*{AMOUNT}\s*\)|[-\u2212]?\$?\s*{AMOUNT})"


def extract_statement_totals(documents):
    """Reconstruct a total only across consecutive fragments of its statement."""
    if not documents:
        return
    scope = {(d["ticker"], d["fiscal_year"], d["source"]) for d in documents}
    if len(scope) != 1:
        return
    ticker, filing_year, source = next(iter(scope))

    def position(doc):
        return doc["page"], int(doc["chunk_id"].rsplit("-c", 1)[-1])

    docs = sorted(documents, key=position)
    starts = list(accumulate((len(doc["text"]) + 1 for doc in docs), initial=0))
    text = "\n".join(doc["text"] for doc in docs)

    for heading in TOTAL_STATEMENTS.finditer(text):
        metric = heading.lastgroup
        if metric == "total_assets":
            period, section, count = r"(?:as of )?", "assets", 2
        else:
            period, section, count = r"years? ended ", r"operations|operating activities", 3

        year_fields = r"\s+".join([r"((?:19|20)\d{2})"] * count)
        header = re.compile(
            rf"(?i)\s*\(in (?:USD )?millions\)\s+{period}[A-Za-z]+ \d{{1,2}},"
            rf"\s*{year_fields}\s+(?:{section})[ \t]*:?(?=\n|$)"
        ).match(text, heading.end())
        if header is None:
            continue
        years = tuple(map(int, header.groups()))
        if set(years) != set(range(filing_year - count + 1, filing_year + 1)):
            continue

        boundary = STATEMENT_BOUNDARY.search(text, header.end())
        row_fields = r"\s+".join([rf"({SIGNED_AMOUNT})"] * count)
        rows = list(re.compile(
            rf"(?im)^[ \t]*(?:{STATEMENT_TOTAL_ROWS[metric]})\s+{row_fields}[ \t]*$"
        ).finditer(text, header.end(), boundary.start() if boundary else len(text)))
        if len(rows) != 1:
            continue
        row = rows[0]
        if "$" not in text[header.end():row.end()]:
            continue

        first = bisect_right(starts, heading.start()) - 1
        header_last = bisect_right(starts, header.end() - 1) - 1
        row_first = bisect_right(starts, row.start()) - 1
        last = bisect_right(starts, row.end() - 1) - 1
        proof = docs[first:last + 1]
        if any(
            (next_page, next_chunk) not in {(page, chunk + 1), (page + 1, 0)}
            for (page, chunk), (next_page, next_chunk) in pairwise(map(position, proof))
        ):
            continue

        values = []
        for field in row.groups():
            raw = re.sub(r"[\s$,]", "", field).replace("\u2212", "-")
            value = Decimal(raw.strip("()"))
            values.append(-value if raw.startswith("(") else value)
        citations = dict.fromkeys(
            doc["chunk_id"]
            for doc in docs[first:header_last + 1] + docs[row_first:last + 1]
        )
        yield metric, {
            "ticker": ticker,
            "filing_year": filing_year,
            "source": source,
            "unit": "USD millions",
            "years": years,
            "values": {metric: dict(zip(years, values))},
            "provenance": {metric: list(citations)},
            "chunk_ids": [doc["chunk_id"] for doc in proof],
        }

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
