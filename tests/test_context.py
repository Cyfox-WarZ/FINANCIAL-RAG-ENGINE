from rag.context import ContextExpander


def make_doc(page, ticker="MSFT", year=2024,
             method="hybrid", chunk=0):

    return {
        "chunk_id": f"{ticker}-{year}-p{page}-c{chunk}",
        "ticker": ticker,
        "fiscal_year": year,
        "source": f"{ticker}-{year}.pdf",
        "page": page,
        "text": f"Content from page {page}",
        "retrieval_method": method
    }


def test_neighbor_expansion():

    documents = [
        make_doc(113),
        make_doc(114, method="financial_table"),
        make_doc(115)
    ]

    result = ContextExpander(documents).expand(
        [documents[1]]
    )

    assert [d["page"] for d in result] == [
        113, 114, 115
    ]


def test_no_duplicate_chunks():

    documents = [
        make_doc(113),
        make_doc(114, method="financial_table"),
        make_doc(115)
    ]

    result = ContextExpander(documents).expand(
        [documents[1], documents[0]]
    )

    ids = [d["chunk_id"] for d in result]

    assert len(ids) == len(set(ids))
    assert len(result) == 3


def test_filing_isolation():

    documents = [
        make_doc(113, ticker="AAPL"),
        make_doc(114, method="financial_table"),
        make_doc(115, year=2023)
    ]

    result = ContextExpander(documents).expand(
        [documents[1]]
    )

    assert len(result) == 1


def test_document_order():

    documents = [
        make_doc(113, method="financial_table"),
        make_doc(114, method="financial_table"),
        make_doc(115)
    ]

    result = ContextExpander(documents).expand(
        [documents[1], documents[0]]
    )

    assert [d["page"] for d in result] == [
        113, 114, 115
    ]


def test_hybrid_not_expanded():

    documents = [
        make_doc(113),
        make_doc(114),
        make_doc(115)
    ]

    result = ContextExpander(documents).expand(
        [documents[1]]
    )

    assert len(result) == 1


def test_original_metadata_preserved():

    documents = [
        make_doc(113),
        make_doc(114, method="financial_table")
    ]

    result = ContextExpander(documents).expand(
        [documents[1]]
    )

    assert result[0]["retrieval_method"] == "page_context"
    assert result[0]["page"] == 113
    assert result[0]["parent_chunk_id"] == documents[1]["chunk_id"]
    assert documents[0]["retrieval_method"] == "hybrid"


def test_expansion_limit():

    documents = [
        make_doc(113),
        make_doc(114, method="financial_table"),
        make_doc(115)
    ]

    result = ContextExpander(documents).expand(
        [documents[1]], max_extra=1
    )

    assert len(result) == 2
