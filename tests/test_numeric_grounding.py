from rag.validation import validate_citations


def test_fabricated_revenue_rejected():
    evidence = [{
        "text": "Amounts in millions. Total net sales 383,285 365,817"
    }]

    answer = "Apple's FY2023 revenue was $999,999 million [S1]."

    report = validate_citations(answer, evidence)

    assert report.get(
        "numeric_grounding_passed",
        report["all_citations_valid"]
    ) is False

    assert report["unsupported_numbers"]


def test_supported_revenue_accepted():
    evidence = [{
        "ticker": "AAPL",
        "fiscal_year": 2023,
        "text": (
            "(in millions)\n"
            "2023 2022 2021\n"
            "Total net sales 383,285 394,328 365,817"
        )
    }]

    answer = "Apple's FY2023 revenue was $383,285 million [S1]."

    report = validate_citations(answer, evidence)

    assert report["numeric_grounding_passed"] is True
    assert not report["unsupported_numbers"]


def test_number_in_wrong_source_rejected():
    evidence = [
        {"text": "Amounts in millions. Total net sales 383,285"},
        {"text": "Amounts in millions. Total net sales 999,999"},
    ]

    answer = "Revenue was $999,999 million [S1]."

    report = validate_citations(answer, evidence)

    assert report["numeric_grounding_passed"] is False


def test_incorrect_units_rejected():
    evidence = [{
        "text": "Amounts in millions. Total net sales 383,285"
    }]

    answer = "Revenue was $383,285 billion [S1]."

    report = validate_citations(answer, evidence)

    assert report["numeric_grounding_passed"] is False


def test_equivalent_unit_conversion_accepted():
    evidence = [{
        "text": "Amounts in millions. Total net sales 383,285"
    }]

    answer = "Revenue was $383.285 billion [S1]."

    report = validate_citations(answer, evidence)

    assert report["numeric_grounding_passed"] is True


def test_uncited_financial_claim_rejected():
    evidence = [{
        "text": "Amounts in millions. Total net sales 383,285"
    }]

    answer = "Revenue was $383,285 million."

    report = validate_citations(answer, evidence)

    assert report["numeric_grounding_passed"] is False


def test_decimal_not_confused_with_integer():
    report = validate_citations(
        "Revenue was $391.5 million [S1].",
        [{"text": "Amounts in millions. Revenue 391"}]
    )

    assert not report["numeric_grounding_passed"]


def test_percentage_not_confused_with_amount():
    report = validate_citations(
        "Gross margin was 45% [S1].",
        [{"text": "Revenue was 45 million"}]
    )

    assert not report["numeric_grounding_passed"]


def test_negative_not_confused_with_positive():
    report = validate_citations(
        "Net income was -500 million [S1].",
        [{"text": "Amounts in millions. Net income 500"}]
    )

    assert not report["numeric_grounding_passed"]


def test_accounting_negative_supported():
    report = validate_citations(
        "Net income was -500 million [S1].",
        [{"text": "Amounts in millions. Net income (500)"}]
    )

    assert report["numeric_grounding_passed"]


def test_citation_identifiers_not_financial_numbers():
    report = validate_citations(
        "The filing discusses revenue [S1].",
        [{"text": "Revenue discussion"}]
    )

    assert report["numeric_claims_checked"] == 0


def test_citations_do_not_leak_between_lines():
    report = validate_citations(
        "Revenue was 100 million [S1].\n"
        "Operating income was 200 million.",
        [{"text": "Amounts in millions. Revenue 100. Income 200"}]
    )

    assert not report["numeric_grounding_passed"]


def test_unknown_unit_not_assumed():
    report = validate_citations(
        "Revenue was 500 billion [S1].",
        [{"text": "Revenue 500"}]
    )

    assert not report["numeric_grounding_passed"]
