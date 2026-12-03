import re


METRIC_PATTERNS = {
    "revenue": r"^(total\s+revenues?|revenues?|total\s+net\s+sales|net\s+sales)\b",
    "net_income": r"^(net\s+income|net\s+earnings|net\s+profit)\b",
    "gross_profit": r"^(gross\s+profit|gross\s+margin)\b",
    "operating_income": r"^(income\s+from\s+operations|operating\s+income|operating\s+profit)\b",
    "operating_cash_flow": r"^(?:net\s+)?cash\s+(?:(?:provided|generated)\s+by\s+)?(?:from\s+)?(?:operating\s+activities|operations)\b",
    "total_assets": r"^total\s+assets\b",
    "cost_of_revenue": r"^(?:total\s+)?cost\s+of\s+(?:revenues?|sales)\b"
}


METRIC_ALIASES = {
    "revenue": [
        "revenue", "revenues", "sales",
        "net sales", "turnover", "top line"
    ],
    "net_income": [
        "net income", "net profit", "net earnings",
        "net loss", "net margin", "net profit margin",
        "bottom line"
    ],
    "gross_profit": [
        "gross profit", "gross margin"
    ],
    "operating_income": [
        "operating income", "operating profit",
        "operating margin", "operating loss",
        "income from operations"
    ],
    "operating_cash_flow": [
        "operating cash flow",
        "cash from operations",
        "cash flow from operations",
        "cash from operating activities",
        "cash provided by operating activities",
        "cash generated from operations"
    ],
    "total_assets": [
        "total assets", "total asset value"
    ]
}


def detect_metrics(question):

    question = question.lower()
    metrics = []

    for metric, terms in METRIC_ALIASES.items():

        if any(
            re.search(
                r"\b" + re.escape(term) + r"\b",
                question
            )
            for term in terms
        ):
            metrics.append(metric)

    margin_patterns = {
        "gross_profit": r"\bgross\s+(?:profit\s+)?margin\b",
        "net_income": r"\bnet\s+(?:profit\s+)?margin\b",
        "operating_income": r"\boperating\s+(?:profit\s+)?margin\b"
    }

    for metric, pattern in margin_patterns.items():

        if re.search(pattern, question):

            if metric not in metrics:
                metrics.append(metric)

            if "revenue" not in metrics:
                metrics.append("revenue")

    return metrics


FINANCIAL_NUMBER_PATTERN = re.compile(
    r"(?<![\w.,])"
    r"\(?[-+]?\s*\$?\s*"
    r"(?:\d{1,3}(?:,\d{3})+|\d+)"
    r"(?:\.\d+)?"
    r"\s*%?\)?"
    r"(?![\w.,])"
)

NUMERIC_ROW_PATTERN = re.compile(
    r"[\d,.$%()\s+\-\u2212\u2013\u2014]+"
)


def extract_financial_numbers(text):

    numbers = []

    for match in FINANCIAL_NUMBER_PATTERN.finditer(text):

        value = match.group().strip()

        normalized = value.replace(",", "")

        # Exclude bare calendar/fiscal years.
        if re.fullmatch(r"(?:19|20)\d{2}", value):
            continue

        numbers.append(value)

    return numbers


def financial_score(text, metric):

    pattern = METRIC_PATTERNS[metric]

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    score = 0
    metric_found = False

    for i, line in enumerate(lines):

        match = re.match(pattern, line, re.I)

        if not match:
            continue

        metric_found = True
        score += 3

        if line.lower().startswith("total"):
            score += 4

        tail = line[match.end():].strip()

        numbers = []

        if tail and NUMERIC_ROW_PATTERN.fullmatch(tail):
            numbers.extend(
                extract_financial_numbers(tail)
            )

        for following in lines[i+1:i+10]:

            if not NUMERIC_ROW_PATTERN.fullmatch(following):
                break

            numbers.extend(
                extract_financial_numbers(following)
            )

        if len(numbers) >= 2:
            score += 10

        if len(numbers) >= 3:
            score += 3

    if not metric_found:
        return 0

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


def retrieve_metric_evidence(
    documents,
    ticker,
    fiscal_year,
    metric,
    top_k=3
):

    if metric != "gross_profit":
        return retrieve_financial_tables(
            documents,
            ticker,
            fiscal_year,
            metric,
            top_k=top_k
        )

    direct = retrieve_financial_tables(
        documents, ticker, fiscal_year,
        "gross_profit", top_k=top_k
    )

    revenue = retrieve_financial_tables(
        documents, ticker, fiscal_year,
        "revenue", top_k=top_k
    )

    costs = retrieve_financial_tables(
        documents, ticker, fiscal_year,
        "cost_of_revenue", top_k=top_k
    )

    combined = []
    seen = set()

    for rank in range(top_k):
        for group in [direct, revenue, costs]:

            if rank >= len(group):
                continue

            doc = group[rank]

            if doc["chunk_id"] in seen:
                continue

            seen.add(doc["chunk_id"])
            combined.append(doc)

    return combined
