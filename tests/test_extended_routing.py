import pytest

from rag.direct_answers import scoped_direct_metric


@pytest.mark.parametrize("question,expected", [
    ("How much revenue did Alphabet make in 2024?", "revenue"),
    ("What's Alphabet's gross margin in 2024?", "gross_margin"),
    ("Alphabet's FY2024 revenues, please", "revenue"),
    ("Alphabet's revenue for fiscal 2024", "revenue"),
    ("How much revenue did Apple make in 2024?", None),
    ("How much revenue did Alphabet make in 2023?", None),
    ("How much advertising revenue did Alphabet make in 2024?", None),
    ("Why did Alphabet's revenue increase in 2024?", None),
    ("Alphabet's revenue growth in 2024", None),
])
def test_extended_routing(question, expected):
    assert scoped_direct_metric(
        question, ["GOOGL"], [2024]
    ) == expected
