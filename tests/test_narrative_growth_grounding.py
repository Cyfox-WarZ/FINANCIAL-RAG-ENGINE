from rag.validation import validate_citations


def test_narrative_growth_percentage_cited_in_filing_is_supported():
    evidence = [{
        "ticker": "NVDA",
        "fiscal_year": 2024,
        "source": "nvidia-fy2024.pdf",
        "page": 36,
        "text": (
            "Data Center revenue for fiscal year 2024 was up 217%. "
            "Strong demand was driven by enterprise and AI workloads."
        ),
    }]
    answer = (
        "Data Center revenue grew 217% in fiscal 2024 [S1]."
    )
    report = validate_citations(answer, evidence)
    assert report["numeric_grounding_passed"], report["unsupported_numbers"]


def test_narrative_growth_percentage_must_match_cited_source():
    evidence = [{
        "ticker": "NVDA",
        "fiscal_year": 2024,
        "source": "nvidia-fy2024.pdf",
        "page": 36,
        "text": "Data Center revenue for fiscal year 2024 was up 217%.",
    }]
    report = validate_citations(
        "Data Center revenue grew 999% in fiscal 2024 [S1].",
        evidence,
    )
    assert report["numeric_grounding_passed"] is False
    assert report["unsupported_numbers"]


def test_narrative_growth_percentage_cannot_use_uncited_chunk():
    evidence = [
        {
            "ticker": "NVDA", "fiscal_year": 2024,
            "source": "nvidia-fy2024.pdf", "page": 36,
            "text": "Data Center revenue was up 217%.",
        },
        {
            "ticker": "NVDA", "fiscal_year": 2024,
            "source": "nvidia-fy2024.pdf", "page": 37,
            "text": "Growth was driven by AI workload demand.",
        },
    ]
    report = validate_citations(
        "Data Center revenue was up 217% [S2].",
        evidence,
    )
    assert report["numeric_grounding_passed"] is False


def test_fiscal_year_is_not_interpreted_as_financial_number():
    report = validate_citations(
        "Growth in fiscal 2024 was driven by AI demand [S1].",
        [{"text": "Growth was driven by AI demand."}],
    )
    assert report["numeric_claims_checked"] == 0


def test_explicit_amount_in_fiscal_year_sentence_remains_checked():
    report = validate_citations(
        "Revenue in fiscal 2024 was $999 million [S1].",
        [{"text": "Revenue in fiscal 2024 was $500 million."}],
    )
    assert report["numeric_grounding_passed"] is False
