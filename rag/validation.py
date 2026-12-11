import re

from rag.narrative_grounding import validate_causal_grounding


def _validate_citation_ids(answer, evidence):

    citation_ids = []
    malformed = []
    limit = len(evidence)

    for group in re.findall(r"\[([^\[\]\n]+)\]", answer):

        if not re.match(r"\s*S\d", group):
            continue

        for item in group.split(","):

            item = item.strip()

            match = re.fullmatch(
                r"S(\d+)(?:\s*[-\u2013\u2014]\s*S(\d+))?",
                item
            )

            if not match:
                malformed.append(item)
                continue

            start = int(match.group(1))
            end = int(match.group(2) or start)

            if start > end:
                malformed.append(item)
                continue

            if start < 1 or end > limit:
                citation_ids.extend(
                    [start, end] if start != end else [start]
                )
                continue

            citation_ids.extend(range(start, end + 1))

    unique_ids = sorted(set(citation_ids))

    invalid_ids = [
        n for n in unique_ids
        if n < 1 or n > limit
    ]

    valid_ids = [
        n for n in unique_ids
        if 1 <= n <= limit
    ]

    return {
        "citation_count": len(citation_ids),
        "unique_citations": len(unique_ids),
        "valid_ids": valid_ids,
        "invalid_ids": invalid_ids,
        "malformed_citations": malformed,
        "has_citations": bool(citation_ids or malformed),
        "all_citations_valid": not invalid_ids and not malformed
    }


def validate_citations(answer, evidence):
    from rag.numeric_grounding import validate_numeric_grounding

    report = _validate_citation_ids(answer, evidence)

    report.update(
        validate_numeric_grounding(
            answer,
            evidence,
            _validate_citation_ids
        )
    )
    report.update(validate_causal_grounding(answer, evidence, _validate_citation_ids))

    return report


def guard_answer(answer, evidence):
    report = validate_citations(answer, evidence)

    rejected = (
        not report["all_citations_valid"]
        or not report["numeric_grounding_passed"]
        or not report["narrative_grounding_passed"]
    )

    if rejected:
        return (
            "Unable to provide a verified financial answer "
            "from the retrieved evidence. "
            "One or more claims failed validation.",
            {
                **report,
                "answer_rejected": True,
                "has_citations": False,
                "rejection_reasons": [
                    reason
                    for reason, failed in [
                        (
                            "invalid_citations",
                            not report["all_citations_valid"],
                        ),
                        (
                            "unsupported_numbers",
                            not report["numeric_grounding_passed"],
                        ),
                        (
                            "unsupported_causal_claims",
                            not report["narrative_grounding_passed"],
                        ),
                    ]
                    if failed
                ],
            }
        )

    return answer, {
        **report,
        "answer_rejected": False,
    }
