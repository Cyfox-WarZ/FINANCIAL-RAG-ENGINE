from rag import generator
from rag.validation import guard_answer


def make_document(ticker, year, index, size=1000):
    return {
        "company": ticker,
        "ticker": ticker,
        "fiscal_year": year,
        "source": f"{ticker}-{year}.pdf",
        "page": index,
        "chunk_id": f"{ticker}-{year}-{index}",
        "text": "x" * size,
    }


def test_context_preserves_company_year_coverage(monkeypatch):
    monkeypatch.setattr(
        generator, "MAX_CONTEXT_CHARS", 10000
    )

    evidence = [
        make_document(ticker, year, i)
        for ticker in ["AAPL", "GOOGL", "MSFT", "META"]
        for year in [2023, 2024]
        for i in range(10)
    ]

    selected = generator.limit_evidence(evidence)

    expected = {
        (d["ticker"], d["fiscal_year"])
        for d in evidence
    }

    actual = {
        (d["ticker"], d["fiscal_year"])
        for d in selected
    }

    assert actual == expected


def test_context_respects_budget(monkeypatch):
    monkeypatch.setattr(
        generator, "MAX_CONTEXT_CHARS", 10000
    )

    evidence = [
        make_document("AAPL", 2024, i)
        for i in range(30)
    ]

    selected = generator.limit_evidence(evidence)

    size = sum(
        len(generator.format_evidence(i, d)) + 7
        for i, d in enumerate(selected, 1)
    )

    assert size <= 10000


def test_oversized_chunk_does_not_block_other_evidence(monkeypatch):
    monkeypatch.setattr(
        generator, "MAX_CONTEXT_CHARS", 5000
    )

    evidence = [
        make_document("AAPL", 2024, 1, 10000),
        make_document("MSFT", 2024, 1, 1000),
    ]

    selected = generator.limit_evidence(evidence)

    assert any(d["ticker"] == "MSFT" for d in selected)


def test_numeric_rejection_preserves_citation_validity():
    answer, report = guard_answer(
        "Revenue was $999,999 million [S1].",
        [{"text": "Amounts in millions. Revenue 383,285"}]
    )

    assert report["answer_rejected"] is True
    assert report["numeric_grounding_passed"] is False
    assert report["all_citations_valid"] is True
    assert "999,999" not in answer


def test_invalid_citation_still_rejected():
    answer, report = guard_answer(
        "Revenue increased [S99].",
        [{"text": "Revenue discussion"}]
    )

    assert report["answer_rejected"] is True
    assert report["all_citations_valid"] is False
