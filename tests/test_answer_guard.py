from rag.validation import guard_answer


def test_fabricated_answer_is_withheld():
    answer, report = guard_answer(
        "Revenue was $999,999 million [S1].",
        [{"text": "Amounts in millions. Revenue 383,285"}]
    )

    assert "999,999" not in answer
    assert report["answer_rejected"] is True
    assert report["numeric_grounding_passed"] is False
    assert report["has_citations"] is False


def test_supported_answer_preserved():
    original = "Revenue was $383,285 million [S1]."

    answer, report = guard_answer(
        original,
        [{"text": "Amounts in millions. Revenue 383,285"}]
    )

    assert answer == original
    assert report["answer_rejected"] is False


def test_invalid_citation_answer_withheld():
    answer, report = guard_answer(
        "Revenue increased [S99].",
        [{"text": "Revenue discussion"}]
    )

    assert "[S99]" not in answer
    assert report["answer_rejected"] is True
