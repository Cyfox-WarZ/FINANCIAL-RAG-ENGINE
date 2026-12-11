import pytest

from rag.context import ContextExpander
from rag.direct_answers import scoped_direct_metric
from rag.validation import guard_answer, validate_citations


def filing_chunk(ticker, page, chunk, text):
    return {
        "ticker": ticker,
        "fiscal_year": 2024,
        "source": f"{ticker}-2024.pdf",
        "page": page,
        "chunk_id": f"{ticker}-2024-p{page}-c{chunk}",
        "text": text,
    }


@pytest.mark.parametrize("answer, expected", [
    ("Alphabet FY2024 revenue was $350,018 million [S2].", True),
    ("Alphabet FY2024 revenue was **$350,018** million [S2].", True),
    ("Alphabet FY2024 revenue was $350,018 (in USD millions) [S2].", True),
    ("Alphabet FY2024 revenue was $350,018 [S2].", False),
    ("Alphabet FY2024 revenue was $350,018 billion [S2].", False),
    ("Alphabet FY2023 revenue was $350,018 million [S2].", False),
    ("Alphabet FY2024 operating income was $350,018 million [S2].", False),
    ("Alphabet FY2024 revenue was $350,018 million [S1].", False),
    ("Apple FY2024 revenue was $350,018 million [S2].", False),
    ("Alphabet FY2024 revenue was $23,018 million [S2].", False),
    ("Alphabet FY2024 revenue was $350,018 million [S2].\nExtra cash was $17 million.", False),
])
def test_split_unit_and_column_context(answer, expected):
    evidence = [
        filing_chunk("GOOGL", 89, 1, "Amounts in millions:"),
        filing_chunk(
            "GOOGL", 89, 2,
            "Year Ended December 31,\n 2022 2023 2024\n"
            "Google Cloud $ 20,018 $ 21,018 $ 23,018\n"
            "Total revenues $ 282,836 $ 307,394 $ 350,018",
        ),
    ]
    assert validate_citations(answer, evidence)["numeric_grounding_passed"] is expected


@pytest.mark.parametrize("year, amount, expected", [
    (2024, "$88,136 million", True),
    (2023, "$88,136 million", False),
    (2024, "-$88,136 million", False),
    (2024, "$88,136 billion", False),
])
def test_vertical_income_statement(year, amount, expected):
    evidence = [
        filing_chunk("MSFT", 193, 0, "Comprehensive Income Statements\n(In millions)"),
        filing_chunk("MSFT", 194, 0, "Year Ended June 30,\n\n2024\n\n2023\n\n2022"),
        filing_chunk("MSFT", 195, 0, "Net income\n\n$\n88,136\n\n$\n72,361\n\n$\n72,738"),
    ]
    report = validate_citations(f"Microsoft FY{year} net income was {amount} [S3].", evidence)
    assert report["numeric_grounding_passed"] is expected


def test_balance_sheet_dates_in_preceding_chunk():
    evidence = [
        filing_chunk("NVDA", 52, 1, "(In millions, except par value)\nJan 28, 2024 Jan 29, 2023"),
        filing_chunk("NVDA", 52, 2, "Property and equipment 3,914 3,807"),
        {**filing_chunk("NVDA", 52, 3, "Total assets $65,728 $41,182"),
         "retrieval_method": "financial_table"},
    ]
    expanded = ContextExpander(evidence).expand([evidence[-1]])
    assert [doc["chunk_id"] for doc in expanded] == [doc["chunk_id"] for doc in evidence]
    assert validate_citations(
        "NVIDIA FY2024 total assets were $65,728 million [S3].", expanded
    )["numeric_grounding_passed"]
    assert not validate_citations(
        "NVIDIA FY2023 total assets were $65,728 million [S3].", expanded
    )["numeric_grounding_passed"]


@pytest.mark.parametrize("statement,rejected", [
    ("Strong demand was driven by enterprise software and consumer internet applications [S1].", False),
    ("Growth was driven by product launches [S1].", True),
    ("Revenue growth drivers: The filing describes product launches [S1].", True),
    ("The growth was driven by:\n- New product launches [S1].", True),
    ("Strong demand was not driven by enterprise software and consumer internet applications [S1].", True),
    ("The cited passage does not identify a cause for the increase.", False),
])
def test_causal_attribution_with_supported_percentage(statement, rejected):
    evidence = [filing_chunk(
        "NVDA", 36, 2,
        "Data Center revenue in fiscal year 2024 was up 217%. "
        "Strong demand was driven by enterprise software and consumer internet applications. "
        "We launched new products."
    )]
    _, report = guard_answer(
        f"NVIDIA Data Center revenue grew 217% in fiscal 2024 [S1].\n{statement}",
        evidence,
    )
    assert report["numeric_grounding_passed"]
    assert report["answer_rejected"] is rejected


def test_exact_amount_instruction_preserves_scoped_statement_routing():
    question = "What was Apple's total annual revenue in fiscal year 2023?"
    suffix = " Report the exact figure in USD millions."
    assert scoped_direct_metric(question + suffix, ["AAPL"], [2023]) == "revenue"
    assert scoped_direct_metric(question + suffix, ["MSFT"], [2023]) is None
    assert scoped_direct_metric(
        "What was Microsoft's total annual net income in fiscal year 2024?" + suffix,
        ["MSFT"], [2024],
    ) == "net_income"
    assert scoped_direct_metric("What was Apple's FY2023 gross margin?" + suffix, ["AAPL"], [2023]) is None


def test_cash_generated_by_operating_activities_uses_statement_units():
    evidence = [filing_chunk(
        "AAPL", 36, 2,
        "(In millions)\n2024 2023 2022\n"
        "Cash generated by operating activities 118,254 110,543 122,151\n"
        "Cash generated by investing activities 12,001 13,002 14,003",
    )]
    assert validate_citations(
        "Apple FY2024 cash generated by operating activities: $118,254 million [S1].",
        evidence,
    )["numeric_grounding_passed"]
    assert not validate_citations(
        "Apple FY2024 cash generated by operating activities: $12,001 million [S1].",
        evidence,
    )["numeric_grounding_passed"]
