import pytest

from rag.vector_store import load_index
from rag.statement_extraction import build_statement_catalog

EXPECTED = {
    ("AAPL", 2023): (383285, 214137),
    ("AAPL", 2024): (391035, 210352),
    ("AAPL", 2025): (416161, 220960),
    ("GOOGL", 2023): (307394, 133332),
    ("GOOGL", 2024): (350018, 146306),
    ("GOOGL", 2025): (402836, 162535),
    ("META", 2023): (134902, 25959),
    ("META", 2024): (164501, 30161),
    ("META", 2025): (200966, 36175),
    ("NVDA", 2023): (26974, 11618),
    ("NVDA", 2024): (60922, 16621),
    ("NVDA", 2025): (130497, 32639),
    ("MSFT", 2023): (211915, 65863),
    ("MSFT", 2024): (245122, 74114),
    ("MSFT", 2025): (281724, 87831),
}

@pytest.fixture(scope="module")
def catalog():
    try:
        _, documents, _ = load_index()
    except FileNotFoundError as exc:
        if str(exc) != "Index missing. Run python build_index.py first.":
            raise
        pytest.skip("Local financial index missing; run build_index.py")
    return build_statement_catalog(documents)

@pytest.mark.parametrize("ticker,year", sorted(EXPECTED))
def test_statement_values(catalog, ticker, year):
    assert (ticker, year) in catalog, (
        f"Statement not extracted: {ticker} FY{year}"
    )

    statement = catalog[(ticker, year)]
    revenue, cost = EXPECTED[(ticker, year)]
    values = statement["values"]

    assert statement["unit"] == "USD millions"
    assert values["revenue"][year] == revenue
    assert values["cost_of_revenue"][year] == cost
    assert values["gross_profit"][year] == revenue - cost

    print(
        f"{ticker} FY{year}: "
        f"Revenue={revenue:,}, "
        f"Cost={cost:,}, "
        f"Gross profit={revenue-cost:,}"
    )
