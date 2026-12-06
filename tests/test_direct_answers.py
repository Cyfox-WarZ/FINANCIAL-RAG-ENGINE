import pytest

from rag.vector_store import load_index
from rag.statement_extraction import build_statement_catalog
from rag.direct_answers import (
    build_direct_answer,
    direct_metric,
)

@pytest.fixture(scope="module")
def dataset():
    _, documents, _ = load_index()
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
