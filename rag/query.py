def enrich_query(question, company, ticker, year):

    query = (
        f"{question}\n"
        f"Focus on {company} ({ticker}) "
        f"for fiscal year {year}."
    )

    question_lower = question.lower()

    if "revenue" in question_lower:
        query += (
            " Total annual revenue, total net sales, "
            "consolidated statements of income "
            "or statements of operations."
        )

    if "risk" in question_lower:
        query += (
            " Item 1A Risk Factors. "
            "Material business risks, competition, "
            "regulatory risks, operational risks, "
            "economic risks and cybersecurity."
        )

    return query
