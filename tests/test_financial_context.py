import pytest
from rag.validation import validate_citations

EVIDENCE = [
    {
        "ticker": "GOOGL",
        "fiscal_year": 2024,
        "source": "alphabet.pdf",
        "page": 54,
        "chunk_id": "GOOGL-2024-p54-c0",
        "text": "(in millions)\n2022 2023 2024",
    },
    {
        "ticker": "GOOGL",
        "fiscal_year": 2024,
        "source": "alphabet.pdf",
        "page": 54,
        "chunk_id": "GOOGL-2024-p54-c1",
        "text": (
            "Revenues 282,836 307,394 350,018\n"
            "Cost of revenues 126,203 133,332 146,306"
        ),
    },
]

COMBINED = [{
    **EVIDENCE[0],
    "text": EVIDENCE[0]["text"] + "\n" + EVIDENCE[1]["text"],
}]


@pytest.mark.parametrize("answer,evidence,expected", [
    (
        "Alphabet's revenue in 2024 was $350,018 million [S2]",
        EVIDENCE, True,
    ),
    (
        "Alphabet's revenue in 2024 was $350.0 billion [S1]",
        COMBINED, True,
    ),
    (
        "Alphabet's revenue in 2024 was approximately $350 billion [S1]",
        COMBINED, True,
    ),
    (
        "Alphabet's revenue in 2024 was approximately $351 billion [S1]",
        COMBINED, False,
    ),
    (
        "Alphabet's revenue for the year ended December 31, 2024 was $350,018 million [S1]",
        COMBINED, True,
    ),
    (
        "Alphabet's revenue in 2023 was $350,018 million [S2]",
        EVIDENCE, False,
    ),
    (
        "Alphabet's revenue in 2024 was $146,306 million [S2]",
        EVIDENCE, False,
    ),
])
def test_financial_context(answer, evidence, expected):
    report = validate_citations(answer, evidence)
    assert report["numeric_grounding_passed"] == expected, report
