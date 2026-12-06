import pytest
from decimal import Decimal

from rag.vector_store import load_index
from rag.statement_extraction import build_statement_catalog
from rag.deterministic_metrics import resolve_financial_metric

@pytest.fixture(scope="module")
def catalog():
    try:
        _, documents, _ = load_index()
    except FileNotFoundError as exc:
        if str(exc) != "Index missing. Run python build_index.py first.":
            raise
        pytest.skip("Local financial index missing; run build_index.py")
    return build_statement_catalog(documents)

@pytest.mark.parametrize("ticker,year,metric,expected", [
    ("AAPL", 2024, "revenue", "391035"),
    ("AAPL", 2024, "gross_profit", "180683"),
    ("AAPL", 2024, "gross_margin", "46.21"),
    ("GOOGL", 2023, "gross_profit", "174062"),
    ("MSFT", 2025, "gross_profit", "193893"),
    ("NVDA", 2025, "gross_profit", "97858"),
    ("META", 2025, "gross_profit", "164791"),
])
def test_deterministic_metric(
    catalog, ticker, year, metric, expected
):
    result = resolve_financial_metric(
        catalog, ticker, year, metric
    )

    assert result is not None
    assert Decimal(result["amount"]) == Decimal(expected)
    assert result["chunk_ids"]
    assert result["statement_chunk_ids"]
    assert result["source"]

def test_unknown_company(catalog):
    assert resolve_financial_metric(
        catalog, "TSLA", 2024, "revenue"
    ) is None

def test_unknown_year(catalog):
    assert resolve_financial_metric(
        catalog, "AAPL", 1900, "revenue"
    ) is None

def test_unsupported_metric(catalog):
    assert resolve_financial_metric(
        catalog, "AAPL", 2024, "unknown"
    ) is None
