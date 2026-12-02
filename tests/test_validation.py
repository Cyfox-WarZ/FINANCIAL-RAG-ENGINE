import pytest

from rag.validation import validate_citations


@pytest.mark.parametrize(
    "citation",
    [
        "[S1-S4]",
        "[S1\u2013S4]",
        "[S1\u2014S4]"
    ]
)
def test_citation_ranges(citation):

    result = validate_citations(
        citation, [{}] * 4
    )

    assert result["valid_ids"] == [1, 2, 3, 4]
    assert result["all_citations_valid"]


def test_mixed_citations():

    result = validate_citations(
        "[S1, S3-S5]", [{}] * 5
    )

    assert result["valid_ids"] == [1, 3, 4, 5]


def test_reversed_range():

    result = validate_citations(
        "[S4-S1]", [{}] * 4
    )

    assert not result["all_citations_valid"]


def test_out_of_bounds_range():

    result = validate_citations(
        "[S1-S999999]", [{}] * 5
    )

    assert not result["all_citations_valid"]
    assert 999999 in result["invalid_ids"]


def test_unbracketed_identifier():

    result = validate_citations(
        "The product is called S99.", [{}]
    )

    assert not result["has_citations"]


def test_duplicate_citations():

    result = validate_citations(
        "[S1, S2] and [S1]", [{}, {}]
    )

    assert result["citation_count"] == 3
    assert result["unique_citations"] == 2


def test_malformed_citation():

    result = validate_citations(
        "[S1, invalid]", [{}]
    )

    assert not result["all_citations_valid"]


def test_refusal_without_citations():

    result = validate_citations(
        "Insufficient evidence.", []
    )

    assert not result["has_citations"]
    assert result["all_citations_valid"]
