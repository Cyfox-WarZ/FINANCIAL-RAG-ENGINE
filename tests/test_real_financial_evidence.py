from rag.validation import validate_citations


APPLE_REVENUE = """
CONSOLIDATED STATEMENTS OF OPERATIONS
(In millions, except number of shares, which are reflected
in thousands, and per-share amounts)

Years ended
                         2024       2023       2022
Net sales:
Products              294,866    298,085    316,199
Services               96,169     85,200     78,129
Total net sales       391,035    383,285    394,328
"""

ALPHABET_REVENUE = """
The following table presents revenues (in millions):
Year Ended December 31,
                         2021       2022       2023
Total revenues        257,637    282,836    307,394
"""


def test_apple_mixed_unit_heading():
    report = validate_citations(
        "Revenue was $391,035 million [S1].",
        [{"text": APPLE_REVENUE}]
    )
    assert report["numeric_grounding_passed"]


def test_apple_wrong_scale_still_rejected():
    report = validate_citations(
        "Revenue was $391,035 billion [S1].",
        [{"text": APPLE_REVENUE}]
    )
    assert not report["numeric_grounding_passed"]


def test_alphabet_rounded_conversion():
    report = validate_citations(
        "Revenue was approximately $307.39 billion [S1].",
        [{"text": ALPHABET_REVENUE}]
    )
    assert report["numeric_grounding_passed"]


def test_alphabet_incorrect_rounding():
    report = validate_citations(
        "Revenue was approximately $307.49 billion [S1].",
        [{"text": ALPHABET_REVENUE}]
    )
    assert not report["numeric_grounding_passed"]


def test_explicit_unit_followed_by_comma():
    report = validate_citations(
        "Costs increased by $1.9 billion [S1].",
        [{"text": "Costs increased by $1.9 billion, reflecting higher expenses."}]
    )
    assert report["numeric_grounding_passed"]


def test_year_header_not_scaled_as_money():
    report = validate_citations(
        "Revenue was $2024 million [S1].",
        [{"text": APPLE_REVENUE}]
    )
    assert not report["numeric_grounding_passed"]
