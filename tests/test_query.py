from rag.query import enrich_query


def test_company_and_ticker():
    query = enrich_query("Annual revenue?", "Microsoft", "MSFT", 2024)
    assert "Microsoft (MSFT)" in query


def test_fiscal_year():
    query = enrich_query("Net income?", "Apple", "AAPL", 2023)
    assert "fiscal year 2023" in query


def test_revenue_enrichment():
    query = enrich_query("Total REVENUE?", "NVIDIA", "NVDA", 2025)
    assert "total net sales" in query
    assert "statements of operations" in query


def test_risk_enrichment():
    query = enrich_query("Major business risks?", "Microsoft", "MSFT", 2025)
    assert "Item 1A Risk Factors" in query
    assert "cybersecurity" in query


def test_original_question_preserved():
    question = "Describe the business strategy."
    query = enrich_query(question, "Alphabet", "GOOGL", 2024)
    assert query.startswith(question)
    assert "total net sales" not in query
    assert "Item 1A Risk Factors" not in query
