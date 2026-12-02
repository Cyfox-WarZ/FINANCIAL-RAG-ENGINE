import re


def validate_citations(answer, evidence):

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
