import pytest
from rag.validation import validate_citations

EVIDENCE = [{
    "ticker": "GOOGL",
    "fiscal_year": 2024,
    "text": (
        "(in millions)\n"
        "2022 2023 2024\n"
        "Revenues 282,836 307,394 350,018\n"
        "Cost of revenues 126,203 133,332 146,306\n"
    )
}]

@pytest.mark.parametrize("answer,expected", [
    ("Alphabet's revenue in 2024 was $350,018 million [S1]", True),
    ("Alphabet's revenue in 2022 was $350,018 million [S1]", False),
    ("Alphabet's revenue in 2024 was $146,306 million [S1]", False),
    ("Alphabet's revenue in 2024 was $999,999 million [S1]", False),
    ("Alphabet's revenue in 2022 was $282,836 million [S1]", True),
    ("Alphabet's cost of revenue in 2024 was $146,306 million [S1]", True),
    ("Alphabet's cost of revenue in 2024 was $350,018 million [S1]", False),
])
def test_metric_year_grounding(answer, expected):
    report = validate_citations(answer, EVIDENCE)
    assert report["numeric_grounding_passed"] == expected
