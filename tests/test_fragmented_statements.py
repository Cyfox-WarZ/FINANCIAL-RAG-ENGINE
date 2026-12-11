import json
from pathlib import Path
from copy import deepcopy

import pytest

from rag.fragmented_statements import (
    extract_fragmented_statement
)

DATA = json.loads(
    (Path(__file__).parent / "fixtures"
     / "msft_income_statements.json")
    .read_text(encoding="utf-8")
)

EXPECTED = {
    2023: (211915, 65863, 146052, 88523, 72361),
    2024: (245122, 74114, 171008, 109433, 88136),
    2025: (281724, 87831, 193893, 128528, 101832),
}

METRICS = [
    "revenue",
    "cost_of_revenue",
    "gross_profit",
    "operating_income",
    "net_income",
]

@pytest.mark.parametrize("year", [2023, 2024, 2025])
@pytest.mark.parametrize("metric", METRICS)
def test_real_statement(year, metric):
    result = extract_fragmented_statement(
        DATA[str(year)]
    )
    assert result is not None
    expected = EXPECTED[year][METRICS.index(metric)]
    assert result["values"][metric][year] == expected

def test_mixed_filings_rejected():
    docs = DATA["2023"] + DATA["2024"]
    assert extract_fragmented_statement(docs) is None

def test_missing_page_rejected():
    docs = deepcopy(DATA["2024"])
    del docs[5]
    assert extract_fragmented_statement(docs) is None

def test_wrong_units_rejected():
    docs = deepcopy(DATA["2024"])
    docs[0]["text"] = docs[0]["text"].replace(
        "In millions", "In billions"
    )
    assert extract_fragmented_statement(docs) is None

def test_wrong_year_header_rejected():
    docs = deepcopy(DATA["2024"])
    docs[1]["text"] = docs[1]["text"].replace(
        "2024", "2025"
    )
    assert extract_fragmented_statement(docs) is None

def test_inconsistent_gross_profit_rejected():
    docs = deepcopy(DATA["2024"])
    for doc in docs:
        doc["text"] = doc["text"].replace(
            "171,008", "999,999"
        )
    assert extract_fragmented_statement(docs) is None

def test_shuffled_chunks():
    docs = list(reversed(DATA["2025"]))
    result = extract_fragmented_statement(docs)
    assert result is not None
    assert result["values"]["revenue"][2025] == 281724

def test_empty_documents():
    assert extract_fragmented_statement([]) is None
