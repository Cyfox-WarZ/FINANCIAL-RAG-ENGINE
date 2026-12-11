from copy import deepcopy

import pytest

from rag.direct_answers import build_direct_answer
from rag.statement_extraction import build_statement_catalog
from rag.vector_store import load_index


TOTAL_ASSETS = "What was Microsoft's total assets at fiscal year-end for fiscal year 2024?"
OPERATING_CASH_FLOW = "What was Microsoft's operating cash flow for fiscal year 2024?"
EXACT_UNITS = " Report the exact figure in USD millions."


@pytest.fixture(scope="module")
def filing_documents():
    _, documents, _ = load_index()
    return [
        document for document in documents
        if (document["ticker"], document["fiscal_year"]) == ("MSFT", 2024)
    ]


@pytest.fixture
def balance_sheet(filing_documents):
    return [
        document for document in filing_documents
        if 201 <= document["page"] <= 209
    ]


@pytest.fixture
def cash_flow_statement(filing_documents):
    return [
        document for document in filing_documents
        if 221 <= document["page"] <= 232
    ]


def answer(documents, question, year=2024, catalog=None):
    return build_direct_answer(
        question + EXACT_UNITS, ["MSFT"], [year],
        build_statement_catalog(documents) if catalog is None else catalog,
        documents,
    )


@pytest.mark.parametrize("question, amount, cited_pages", [
    (TOTAL_ASSETS, "$512,163 million", {201, 209}),
    (OPERATING_CASH_FLOW, "$118,548 million", {221, 222, 232}),
])
def test_reconstruct_and_cite_the_original_filing(filing_documents, question, amount, cited_pages):
    result = answer(filing_documents, question)
    assert result is not None
    assert "MSFT FY2024" in result["answer"] and amount in result["answer"]
    report = result["citation_report"]
    assert report["numeric_grounding_passed"] and not report["answer_rejected"]
    assert {result["sources"][i - 1]["page"] for i in report["valid_ids"]} == cited_pages
    assert len(result["sources"]) == max(cited_pages) - min(cited_pages) + 1


@pytest.mark.parametrize("replacement", [
    "CASH FLOWS STATEMENTS\n(In millions)\nYear Ended June 30,\n2022\n2023\n2024",
    "(In thousands)\nJune 30,\n2023\n2024",
])
def test_intervening_statement_or_unit_change_prevents_linking(balance_sheet, replacement):
    documents = deepcopy(balance_sheet)
    documents[-2]["text"] = replacement
    assert answer(documents, TOTAL_ASSETS) is None


def test_header_from_another_filing_cannot_prove_row(cash_flow_statement):
    documents = deepcopy(cash_flow_statement)
    documents[0]["source"] = "different-filing.pdf"
    assert answer(documents, OPERATING_CASH_FLOW) is None


def test_missing_intermediate_fragment_prevents_reconstruction(balance_sheet):
    assert answer(balance_sheet[:3] + balance_sheet[4:], TOTAL_ASSETS) is None


@pytest.mark.parametrize("original, replacement", [
    ("2024", "2022"),
    ("2024\n\n\n\n2023", "2023\n\n\n\n2024"),
    ("In millions", "In thousands"),
])
def test_stale_claim_rejected_after_header_changes(balance_sheet, original, replacement):
    catalog = build_statement_catalog(balance_sheet)
    documents = deepcopy(balance_sheet)
    before = documents[0]["text"]
    documents[0]["text"] = before.replace(original, replacement)
    assert documents[0]["text"] != before
    assert answer(documents, TOTAL_ASSETS, catalog=catalog) is None


def test_stale_positive_claim_rejected_for_accounting_negative(cash_flow_statement):
    catalog = build_statement_catalog(cash_flow_statement)
    documents = deepcopy(cash_flow_statement)
    documents[-1]["text"] = documents[-1]["text"].replace("118,548", "(118,548\n)")
    assert answer(documents, OPERATING_CASH_FLOW, catalog=catalog) is None
    assert "-$118,548 million" in answer(documents, OPERATING_CASH_FLOW)["answer"]


@pytest.mark.parametrize("other_amount", ["512,163", "512,164"])
def test_duplicate_complete_disclosures_must_agree(balance_sheet, other_amount):
    duplicate = {
        **balance_sheet[0],
        "page": 211,
        "chunk_id": "MSFT-2024-p211-c0",
        "text": (
            "Balance Sheets\n(In millions)\nJune 30,\n2024\n2023\nAssets\n"
            "Total assets $" + other_amount + " $411,976"
        ),
    }
    result = answer(balance_sheet + [duplicate], TOTAL_ASSETS)
    if other_amount == "512,163":
        assert [source["page"] for source in result["sources"]] == [211]
    else:
        assert result is None
