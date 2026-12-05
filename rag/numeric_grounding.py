import re
from decimal import Decimal

SCALES = {
    "thousand": Decimal("1000"),
    "million": Decimal("1000000"),
    "billion": Decimal("1000000000"),
    "trillion": Decimal("1000000000000"),
}

NUMBER = re.compile(
    r"(?<![\w.,])"
    r"(?P<open>\()?"
    r"(?P<sign>[-\u2212])?"
    r"\s*(?P<currency>\$)?\s*"
    r"(?P<value>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s*(?P<unit>thousands?|millions?|billions?|trillions?|%)?"
    r"(?P<close>\))?"
    r"(?![\w,])",
    re.IGNORECASE,
)

CITATION = re.compile(r"\[\s*S\d[^\]\n]*\]")

UNIT_HEADER = re.compile(
    r"\b(?:in|amounts\s+in)\s+"
    r"(?:USD\s+|U\.S\.\s+dollars\s+)?"
    r"(thousands?|millions?|billions?|trillions?)\b",
    re.IGNORECASE,
)


def extract_numbers(text, default_unit=None):
    text = CITATION.sub("", text)

    text = re.sub(
        r"\bFY\s*(?:19|20)\d{2}\b",
        "",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"\bForm\s+10-K\b",
        "",
        text,
        flags=re.IGNORECASE,
    )

    for match in NUMBER.finditer(text):
        value = Decimal(match.group("value").replace(",", ""))

        if match.group("sign") or (
            match.group("open") and match.group("close")
        ):
            value = -value

        unit = match.group("unit")

        if unit:
            unit = unit.lower().rstrip("s")
        else:
            unit = default_unit

        if unit == "%":
            kind = "percentage"
        elif unit in SCALES:
            value *= SCALES[unit]
            kind = "scaled"
        else:
            kind = "unscaled"

        yield {
            "raw": match.group(0).strip(),
            "value": value,
            "kind": kind,
        }


def evidence_numbers(document):
    text = document.get("text", "")

    headers = {
        m.lower().rstrip("s")
        for m in UNIT_HEADER.findall(text)
    }

    default_unit = next(iter(headers)) if len(headers) == 1 else None

    return {
        (number["kind"], number["value"])
        for number in extract_numbers(text, default_unit)
    }


def validate_numeric_grounding(answer, evidence, citation_validator):
    unsupported = []
    checked = 0

    source_numbers = [
        evidence_numbers(document)
        for document in evidence
    ]

    # Validate each answer line against citations on that line.
    for line in answer.splitlines():
        line = re.sub(r"^\s*\d+[.)]\s+", "", line)

        report = citation_validator(line, evidence)
        ids = report["valid_ids"]

        supported = set()

        for source_id in ids:
            supported.update(source_numbers[source_id - 1])

        for number in extract_numbers(line):
            checked += 1

            key = (number["kind"], number["value"])

            if key not in supported:
                unsupported.append({
                    "number": number["raw"],
                    "normalized_value": str(number["value"]),
                    "kind": number["kind"],
                    "cited_sources": ids,
                    "reason": (
                        "not_found_in_cited_evidence"
                        if ids else "missing_citation"
                    ),
                })

    return {
        "numeric_grounding_passed": not unsupported,
        "numeric_claims_checked": checked,
        "unsupported_numbers": unsupported,
    }
