import pytest

from rag.vector_store import load_index
from rag.statement_extraction import build_statement_catalog
from rag.direct_answers import (
    build_direct_answer,
    direct_metric,
)

@pytest.fixture(scope="module")
def dataset():
    try:
        _, documents, _ = load_index()
    except FileNotFoundError as exc:
        if str(exc) != "Index missing. Run python build_index.py first.":
            raise
        pytest.skip("Local financial index missing; run build_index.py")
    return build_statement_catalog(documents), documents

@pytest.mark.parametrize("question,metric", [
    ("What was the revenue?", "revenue"),
    ("Calculate gross margin", "gross_margin"),
    ("Gross profit", "gross_profit"),
    ("Cost of revenue", "cost_of_revenue"),
    ("Compare revenue", "revenue"),
])
def test_direct_routing(question, metric):
    assert direct_metric(question) == metric

@pytest.mark.parametrize("question", [
    "Why did revenue increase?",
    "What percentage of revenue comes from services?",
    "Compare revenue growth",
    "What are the risks?",
    "What was Apple's revenue?",
])
def test_complex_question_not_intercepted(question):
    assert direct_metric(question) is None

@pytest.mark.parametrize("question,ticker,year,expected", [
    ("Revenue", "AAPL", 2024, "$391,035 million"),
    ("Gross profit", "AAPL", 2024, "$180,683 million"),
    ("Gross margin", "AAPL", 2024, "46.21%"),
    ("Gross profit", "GOOGL", 2023, "$174,062 million"),
    ("Revenue", "MSFT", 2025, "$281,724 million"),
    ("Gross profit", "NVDA", 2025, "$97,858 million"),
])
def test_direct_answer(
    dataset, question, ticker, year, expected
):
    catalog, documents = dataset

    result = build_direct_answer(
        question, [ticker], [year],
        catalog, documents
    )

    assert result is not None
    assert expected in result["answer"]
    assert result["missing"] == []
    assert result["source_count"] > 0

    report = result["citation_report"]

    assert report["all_citations_valid"]
    assert report["numeric_grounding_passed"]
    assert not report["answer_rejected"]

def test_multi_company(dataset):
    catalog, documents = dataset

    result = build_direct_answer(
        "Compare revenue",
        ["AAPL", "MSFT"],
        [2024, 2025],
        catalog, documents
    )

    for value in [
        "391,035", "416,161",
        "245,122", "281,724"
    ]:
        assert value in result["answer"]

    assert result["missing"] == []

def test_missing_company(dataset):
    catalog, documents = dataset

    result = build_direct_answer(
        "Revenue",
        ["AAPL", "TSLA"],
        [2024],
        catalog, documents
    )

    assert result["missing"] == ["TSLA FY2024"]

def test_missing_provenance(dataset):
    catalog, documents = dataset

    assert build_direct_answer(
        "Revenue", ["AAPL"], [2024],
        catalog, []
    ) is None

@pytest.mark.parametrize("question,ticker,year,expected", [
    ("What was Apple's revenue in FY2024?",
     "AAPL", 2024, "revenue"),
    ("What was Apple's gross margin in 2024?",
     "AAPL", 2024, "gross_margin"),
    ("What was the gross profit of Alphabet in 2023?",
     "GOOGL", 2023, "gross_profit"),
    ("Microsoft revenue 2025",
     "MSFT", 2025, "revenue"),
    ("What was Apple's revenue in FY2023?",
     "AAPL", 2024, None),
    ("What was Microsoft's revenue in FY2024?",
     "AAPL", 2024, None),
    ("Why did Apple's revenue increase in 2024?",
     "AAPL", 2024, None),
    ("What was Apple's services revenue in 2024?",
     "AAPL", 2024, None),
])
def test_scoped_natural_language(
    question, ticker, year, expected
):
    from rag.direct_answers import scoped_direct_metric

    assert scoped_direct_metric(
        question, [ticker], [year]
    ) == expected

def test_legacy_mcp_question():
    from rag.direct_answers import scoped_direct_metric

    assert scoped_direct_metric(
        "What was Apple FY2024 revenue in USD millions?",
        ["AAPL"], [2024]
    ) == "revenue"
