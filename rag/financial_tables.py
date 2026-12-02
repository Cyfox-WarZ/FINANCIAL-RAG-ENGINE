import re


METRIC_PATTERNS = {
    "revenue": r"^(total\s+revenue|revenue|total\s+net\s+sales|net\s+sales)\b",
    "net_income": r"^(net\s+income|net\s+earnings|net\s+profit)\b",
    "gross_profit": r"^(gross\s+profit|gross\s+margin)\b",
    "operating_income": r"^(income\s+from\s+operations|operating\s+income|operating\s+profit)\b",
    "operating_cash_flow": r"^(net\s+cash\s+provided\s+by\s+operating\s+activities|cash\s+from\s+operations)\b",
    "total_assets": r"^total\s+assets\b"
}


def detect_metrics(question):

    question = question.lower()
    metrics = []

    aliases = {
        "revenue": ["revenue", "sales", "turnover"],
        "net_income": ["net income", "net profit", "net earnings"],
        "gross_profit": ["gross profit", "gross margin"],
        "operating_income": ["operating income", "operating profit", "operating margin"],
        "operating_cash_flow": ["operating cash flow", "cash from operations"],
        "total_assets": ["total assets"]
    }

    for metric, terms in aliases.items():

        if any(term in question for term in terms):
            metrics.append(metric)

    if "margin" in question:
        if "revenue" not in metrics:
            metrics.append("revenue")

    return metrics


def financial_score(text, metric):

    pattern = METRIC_PATTERNS[metric]

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    score = 0

    for i, line in enumerate(lines):

        if not re.match(pattern, line, re.I):
            continue

        score += 3

        if line.lower().startswith("total"):
            score += 4

        numbers = re.findall(
            r"\b\d{1,3}(?:,\d{3})+\b",
            line
        )

        for following in lines[i+1:i+10]:

            if not re.fullmatch(
                r"[\d,.$%()\s-]+",
                following
            ):
                break

            numbers.extend(
                re.findall(
                    r"\b\d{1,3}(?:,\d{3})+\b",
                    following
                )
            )

        if len(numbers) >= 2:
            score += 10

        if len(numbers) >= 3:
            score += 3

    if re.search(r"in millions", text, re.I):
        score += 2

    if re.search(r"year ended", text, re.I):
        score += 2

    if re.search(r"cost of revenue|gross profit", text, re.I):
        score += 2

    return score


def retrieve_financial_tables(
    documents,
    ticker,
    fiscal_year,
    metric,
    top_k=3
):

    candidates = []

    for document in documents:

        if ticker and document["ticker"] != ticker:
            continue

        if fiscal_year and document["fiscal_year"] != fiscal_year:
            continue

        score = financial_score(
            document["text"], metric
        )

        if score < 9:
            continue

        result = document.copy()
        result["financial_score"] = score
        result["retrieval_method"] = "financial_table"

        candidates.append(result)

    return sorted(
        candidates,
        key=lambda d: d["financial_score"],
        reverse=True
    )[:top_k]
