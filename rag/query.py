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


def is_explanatory_question(question):
    import re

    return bool(re.search(
        r"\b(?:why|what factors|drivers?|causes?|reasons?)\b"
        r"|\b(?:what drove|what influenced|what contributed)\b",
        question,
        re.I
    ))


def narrative_query(query):
    return (
        query
        + " Management discussion and analysis."
        + " Results of operations. Business performance."
        + " Reasons for changes, demand, market conditions,"
        + " and management explanations of growth."
    )
