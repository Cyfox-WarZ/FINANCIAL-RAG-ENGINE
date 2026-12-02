from rag.financial_tables import (
    detect_metrics,
    financial_score,
    retrieve_financial_tables
)
from rag.validation import validate_citations


def test_revenue_detection():
    assert "revenue" in detect_metrics(
        "Compare annual revenue"
    )


def test_multiple_metrics():
    metrics = detect_metrics(
        "Calculate gross profit margin using revenue"
    )
    assert "revenue" in metrics
    assert "gross_profit" in metrics


def test_qualitative_question():
    assert detect_metrics(
        "Explain the major business risks"
    ) == []


def test_horizontal_table():
    text = "Total revenue $ 281,724 $ 245,122 $ 211,915"
    assert financial_score(text, "revenue") >= 20


def test_vertical_table():
    text = "Total revenue\n\n281,724\n\n245,122\n\n211,915"
    assert financial_score(text, "revenue") >= 20


def test_irrelevant_text():
    text = "The company develops software and cloud services."
    assert financial_score(text, "revenue") == 0


def test_financial_metadata_filter():

    documents = [
        {
            "ticker": "MSFT",
            "fiscal_year": 2025,
            "text": "Total revenue 281,724 245,122"
        },
        {
            "ticker": "AAPL",
            "fiscal_year": 2025,
            "text": "Total revenue 416,161 391,035"
        },
        {
            "ticker": "MSFT",
            "fiscal_year": 2024,
            "text": "Total revenue 245,122 211,915"
        }
    ]

    results = retrieve_financial_tables(
        documents,
        "MSFT",
        2025,
        "revenue"
    )

    assert len(results) == 1
    assert results[0]["ticker"] == "MSFT"
    assert results[0]["fiscal_year"] == 2025


def test_valid_citations():
    result = validate_citations(
        "Revenue increased [S1, S2].",
        [{}, {}]
    )

    assert result["all_citations_valid"]
    assert result["unique_citations"] == 2


def test_invalid_citations():
    result = validate_citations(
        "Revenue increased [S1, S99].",
        [{}, {}]
    )

    assert not result["all_citations_valid"]
    assert result["invalid_ids"] == [99]


def test_missing_citations():
    result = validate_citations(
        "Revenue increased.",
        [{}]
    )

    assert not result["has_citations"]


def test_zero_citation():
    result = validate_citations(
        "Revenue increased [S0].",
        [{}]
    )

    assert result["invalid_ids"] == [0]
