import re
from collections import defaultdict
from decimal import Decimal

from rag.fragmented_statements import extract_fragmented_statement, extract_statement_totals

HEADING = re.compile(
    r"(?im)^[ \t]*consolidated statements? of "
    r"(?:operations|income|earnings)[ \t]*$"
)

LABELS = {
    "revenue": r"(?:total )?(?:net sales|revenues?)",
    "cost_of_revenue": r"(?:total )?cost of (?:sales|revenues?)",
    "gross_profit": r"gross (?:profit|margin)",
    "operating_income": r"(?:operating income|income from operations)",
    "net_income": r"net (?:income|earnings)",
}

AMOUNT = r"(?:\d{1,3}(?:,\d{3})+|\d+)"

def extract_row_statement(documents):
    if not documents:
        return None

    scope = {
        (d["ticker"], d["fiscal_year"], d["source"], d["page"])
        for d in documents
    }

    if len(scope) != 1:
        return None

    ticker, filing_year, source, page = next(iter(scope))

    docs = sorted(
        documents,
        key=lambda d: int(d["chunk_id"].rsplit("-c", 1)[-1])
    )

    text = "\n".join(d["text"] for d in docs)
    heading = HEADING.search(text)

    if not heading:
        return None

    text = text[heading.end():]

    if not re.search(
        r"\(\s*in millions\b", text, re.I
    ):
        return None

    years = None

    for line in text.splitlines():
        line = line.strip()

        if re.fullmatch(r"\d{4}(?:\s+\d{4}){2}", line):
            candidate = tuple(map(int, line.split()))
        else:
            candidate = tuple(map(
                int,
                re.findall(
                    r"[A-Za-z]+\s+\d{1,2},\s*(20\d{2})",
                    line
                )
            ))

        if (
            len(candidate) == 3
            and set(candidate) == {
                filing_year,
                filing_year - 1,
                filing_year - 2
            }
        ):
            years = candidate
            break

    if years is None:
        return None

    values = {}
    provenance = {}

    for metric, label in LABELS.items():
        pattern = re.compile(
            rf"(?im)^[ \t]*(?:{label})[ \t]+"
            rf"\$?[ \t]*({AMOUNT})[ \t]+"
            rf"\$?[ \t]*({AMOUNT})[ \t]+"
            rf"\$?[ \t]*({AMOUNT})[ \t]*$"
        )

        matches = list(pattern.finditer(text))

        rows = {
            tuple(Decimal(x.replace(",", "")) for x in m.groups())
            for m in matches
        }

        if len(rows) > 1:
            return None

        if not rows:
            continue

        values[metric] = dict(zip(years, next(iter(rows))))

        provenance[metric] = [
            d["chunk_id"] for d in docs
            if pattern.search(d["text"])
        ]

    if not {"revenue", "cost_of_revenue"} <= values.keys():
        return None

    calculated = {
        y: values["revenue"][y] - values["cost_of_revenue"][y]
        for y in years
    }

    if "gross_profit" in values:
        if values["gross_profit"] != calculated:
            return None
    else:
        values["gross_profit"] = calculated
        provenance["gross_profit"] = list(dict.fromkeys(
            provenance["revenue"] +
            provenance["cost_of_revenue"]
        ))

    return {
        "ticker": ticker,
        "filing_year": filing_year,
        "source": source,
        "unit": "USD millions",
        "years": years,
        "values": values,
        "provenance": provenance,
        "chunk_ids": [d["chunk_id"] for d in docs],
    }


def build_statement_catalog(documents):
    filings = defaultdict(list)

    for doc in documents:
        key = (
            doc["ticker"],
            doc["fiscal_year"],
            doc["source"]
        )
        filings[key].append(doc)

    candidates = defaultdict(list)
    totals = defaultdict(list)

    for (ticker, year, source), docs in filings.items():
        for metric, statement in extract_statement_totals(docs):
            totals[ticker, year, metric].append(statement)

        pages = defaultdict(list)

        for doc in docs:
            pages[doc["page"]].append(doc)

        if ticker == "MSFT":
            for page, chunks in pages.items():
                text = "\n".join(d["text"] for d in chunks)

                if not re.search(
                    r"(?im)^INCOME STATEMENTS[ \t]*$",
                    text
                ):
                    continue

                window = [
                    d for d in docs
                    if page <= d["page"] <= page + 20
                ]

                result = extract_fragmented_statement(window)

                if result:
                    candidates[(ticker, year)].append(result)
        else:
            for chunks in pages.values():
                result = extract_row_statement(chunks)

                if result:
                    candidates[(ticker, year)].append(result)

    catalog = {
        key: results[0]
        for key, results in candidates.items()
        if len(results) == 1
    }
    for (ticker, year, metric), statements in totals.items():
        reference = statements[0]
        if any(
            (item["source"], item["unit"], item["values"])
            != (reference["source"], reference["unit"], reference["values"])
            for item in statements[1:]
        ):
            continue
        # Prefer the most compact complete disclosure when the filing repeats it.
        statement = min(statements, key=lambda item: len(item["chunk_ids"]))
        catalog.setdefault((ticker, year), {}).setdefault("totals", {})[metric] = statement
    return catalog
