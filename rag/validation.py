import re


def validate_citations(answer, evidence):

    citation_ids = [
        int(value)
        for value in re.findall(r"\bS(\d+)\b", answer)
    ]

    unique_ids = sorted(set(citation_ids))

    invalid_ids = [
        value
        for value in unique_ids
        if value < 1 or value > len(evidence)
    ]

    valid_ids = [
        value
        for value in unique_ids
        if 1 <= value <= len(evidence)
    ]

    return {
        "citation_count": len(citation_ids),
        "unique_citations": len(unique_ids),
        "valid_ids": valid_ids,
        "invalid_ids": invalid_ids,
        "has_citations": bool(citation_ids),
        "all_citations_valid": not invalid_ids
    }
