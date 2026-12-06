from rag.validation import validate_citations


def test_temporal_year_not_financial_claim():
    report = validate_citations(
        "In 2024, Apple faced supply chain risks [S1].",
        [{"text": "Apple faced supply chain risks."}]
    )

    assert report["numeric_grounding_passed"]


def test_year_in_heading_not_financial_claim():
    report = validate_citations(
        "Apple's business risks in 2024:\n"
        "Supply chain disruptions [S1].",
        [{"text": "Supply chain disruptions."}]
    )

    assert report["numeric_grounding_passed"]


def test_four_digit_financial_amount_still_checked():
    report = validate_citations(
        "Revenue was $2024 million [S1].",
        [{"text": "Amounts in millions. Revenue 5000"}]
    )

    assert not report["numeric_grounding_passed"]

def test_filing_year_reference():
    report = validate_citations(
        "Based on Apple's 2024 Form 10-K filing:\n"
        "Supply chain risks [S1].",
        [{"text": "Supply chain risks."}]
    )

    assert report["numeric_grounding_passed"]


def test_filing_reference_does_not_hide_amount():
    report = validate_citations(
        "Apple's 2024 Form 10-K reports "
        "revenue of $2024 million [S1].",
        [{"text": "Amounts in millions. Revenue 5000"}]
    )

    assert not report["numeric_grounding_passed"]
