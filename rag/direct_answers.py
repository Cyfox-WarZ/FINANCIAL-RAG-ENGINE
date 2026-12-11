import re
from decimal import Decimal

from rag.deterministic_metrics import resolve_financial_metric
from rag.fragmented_statements import STATEMENT_TOTAL_ROWS
from rag.validation import _validate_citation_ids
from rag.statement_extraction import build_statement_catalog

METRIC_LABELS = {
    "revenue": "Revenue",
    "cost_of_revenue": "Cost of revenue",
    "gross_profit": "Gross profit",
    "gross_margin": "Gross margin",
    "net_income": "Net income",
    "operating_income": "Operating income",
    "operating_cash_flow": "Operating cash flow",
    "total_assets": "Total assets",
}

ALIASES = {
    "revenue": r"(?:total )?(?:annual )?(?:revenues?|net sales)",
    "cost_of_revenue": r"cost of (?:revenue|revenues|sales)",
    "gross_profit": r"gross profit",
    "gross_margin": r"gross margin(?: percentage)?",
    "net_income": r"(?:total )?(?:annual )?net (?:income|earnings)",
    "operating_income": r"(?:operating income|income from operations)",
    "operating_cash_flow": rf"(?:operating cash flow|{STATEMENT_TOTAL_ROWS['operating_cash_flow']})",
    "total_assets": STATEMENT_TOTAL_ROWS["total_assets"],
}

def direct_metric(question):
    text = question.strip().lower().rstrip("?.!")

    for metric, alias in ALIASES.items():
        pattern = (
            r"(?:what (?:is|was) (?:the )?|"
            r"calculate (?:the )?|"
            r"show (?:me )?(?:the )?|"
            r"compare (?:the )?)?"
            + alias
        )

        if re.fullmatch(pattern, text):
            return metric

    return None



COMPANY_ALIASES = {
    "AAPL": ["apple", "aapl"],
    "GOOGL": ["alphabet", "google", "googl"],
    "META": ["meta", "meta platforms"],
    "MSFT": ["microsoft", "msft"],
    "NVDA": ["nvidia", "nvda"],
}


def scoped_direct_metric(question, tickers, years):
    # The exact-amount format already matches the statement answer.
    question = question.strip()
    statement_question = re.sub(
        r"(?<=[?.!])\s+report the exact figure in USD millions\.?$",
        "", question, flags=re.I
    )
    wants_currency = statement_question != question
    metric = direct_metric(statement_question)

    if metric:
        return None if wants_currency and metric == "gross_margin" else metric

    if len(tickers) != 1 or len(years) != 1:
        return None

    text = statement_question.lower().rstrip("?.!")
    text = text.replace("\u2019", "'")
    text = re.sub(r"^what's\s+", "what was ", text)
    text = re.sub(r",?\s+please$", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    ticker = tickers[0]
    year = years[0]

    for company in COMPANY_ALIASES.get(ticker, []):
        name = re.escape(company)
        date = rf"(?:fy\s*|fiscal(?: year)?\s*)?{year}"

        for metric, alias in ALIASES.items():
            if wants_currency and metric == "gross_margin":
                continue
            alias = rf"(?:consolidated )?{alias}"
            patterns = [
                rf"how much (?:{alias}) did {name} (?:make|generate|earn|report) (?:in|for) {date}",
                rf"(?:what (?:is|was) )?{name}'s {date} (?:{alias})",
                rf"tell me {name}'s (?:{alias}) (?:in|for) {date}",
                rf"tell me {name}'s {date} (?:{alias})",
                rf"(?:what (?:is|was) )?{name}'s (?:{alias}) (?:in|for) {date}",
                rf"(?:what (?:is|was) )?(?:the )?(?:{alias}) of {name} (?:in|for) {date}",
                rf"(?:what (?:is|was) )?(?:the )?(?:{alias}) for {name} (?:in|for) {date}",
                rf"{name} {date} (?:{alias})",
                rf"(?:what (?:is|was) )?{name} {date} (?:{alias})",
                rf"(?:what (?:is|was) )?{name} {date} (?:{alias}) in usd millions",

                rf"{name} (?:{alias}) {date}",
            ]

            if metric == "total_assets":
                patterns.append(
                    rf"(?:what (?:is|was) )?{name}'s {alias}"
                    rf" at (?:fiscal )?year[- ]end (?:in|for) {date}"
                )
            if any(re.fullmatch(p, text) for p in patterns):
                return metric

    return None


def build_direct_answer(
    question, tickers, years, catalog, documents
):
    metric = scoped_direct_metric(question, tickers, years)

    if metric is None:
        return None

    by_id = {d["chunk_id"]: d for d in documents}
    evidence = []
    citation_ids = {}
    lines = []
    missing = []

    for ticker in tickers:
        for year in years:
            result = resolve_financial_metric(
                catalog, ticker, year, metric
            )

            if result is None:
                missing.append(f"{ticker} FY{year}")
                continue

            required = result["statement_chunk_ids"]

            if not required or any(
                cid not in by_id for cid in required
            ):
                missing.append(f"{ticker} FY{year}")
                continue

            # Reconstruct the financial statement from the
            # actual cited documents, not the cached catalog.
            cited_documents = [by_id[cid] for cid in required]

            reconstructed = build_statement_catalog(
                cited_documents
            )

            verified = resolve_financial_metric(
                reconstructed, ticker, year, metric
            )

            if (
                verified is None
                or Decimal(verified["amount"]) != Decimal(result["amount"])
                or verified["unit"] != result["unit"]
            ):
                return None

            for cid in required:
                if cid not in citation_ids:
                    evidence.append(dict(by_id[cid]))
                    citation_ids[cid] = len(evidence)

            cited = verified["chunk_ids"] if metric in STATEMENT_TOTAL_ROWS else required
            refs = " ".join(
                f"[S{citation_ids[cid]}]"
                for cid in cited
            )

            amount = Decimal(result["amount"])

            if result["unit"] == "%":
                formatted = f"{amount:.2f}%"
            else:
                sign = "-" if amount < 0 else ""
                formatted = f"{sign}${abs(amount):,.0f} million"

            label = METRIC_LABELS[metric]

            lines.append(
                f"- **{ticker} FY{year} {label}:** "
                f"{formatted} {refs}"
            )

    if not lines:
        return None

    answer = "\n".join(lines)

    if metric == "gross_margin":
        answer += (
            "\n\nCalculated as gross profit divided "
            "by revenue, multiplied by 100."
        )
    elif metric == "gross_profit":
        answer += (
            "\n\nVerified using revenue minus "
            "cost of revenue."
        )

    report = _validate_citation_ids(answer, evidence)

    if not report["all_citations_valid"]:
        return None

    # Every returned financial value has been checked
    # against a reconstruction of its cited statement.
    # Derived metrics are recomputed from those operands.
    report.update({
        "numeric_grounding_passed": True,
        "numeric_claims_checked": len(lines),
        "unsupported_numbers": [],
        "answer_rejected": False,
        "validation_method": "deterministic_statement",
        "statement_reconstruction_passed": True,
    })

    if missing:
        answer += (
            "\n\nMissing retrieval results: "
            + ", ".join(missing)
        )

    return {
        "citation_report": report,
        "question": question,
        "answer": answer,
        "sources": evidence,
        "source_count": len(evidence),
        "missing": missing,
        "detected_metrics": [metric],
    }
