from copy import deepcopy
from decimal import Decimal

import pytest

from rag.vector_store import load_index
from rag.statement_extraction import build_statement_catalog
from rag.direct_answers import build_direct_answer


@pytest.fixture(scope="module")
def dataset():
    try:
        _, documents, _ = load_index()
    except FileNotFoundError as exc:
        if str(exc) != "Index missing. Run python build_index.py first.":
            raise
        pytest.skip("Local financial index missing; run build_index.py")
    return build_statement_catalog(documents), documents


@pytest.mark.parametrize("metric,field", [
    ("Revenue", "revenue"),
    ("Cost of revenue", "cost_of_revenue"),
    ("Gross profit", "gross_profit"),
    ("Gross margin", "gross_profit"),
])
def test_corrupted_catalog_rejected(dataset, metric, field):
    original, documents = dataset
    catalog = deepcopy(original)

    catalog[("AAPL", 2024)]["values"][field][2024] = (
        Decimal("999999")
    )

    result = build_direct_answer(
        metric,
        ["AAPL"],
        [2024],
        catalog,
        documents,
    )

    if result is None:
        return

    report = result["citation_report"]

    assert not (
        report["numeric_grounding_passed"]
        and not report["answer_rejected"]
    ), result["answer"]
