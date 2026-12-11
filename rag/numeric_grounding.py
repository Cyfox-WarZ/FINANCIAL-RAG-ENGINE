import re
from decimal import Decimal, ROUND_HALF_UP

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
    r"(?!\w)",
    re.IGNORECASE,
)

CITATION = re.compile(r"\[\s*S\d[^\]\n]*\]")

UNIT_HEADER = re.compile(
    r"\b(?:in|amounts\s+in)\s+"
    r"(?:USD\s+|U\.S\.\s+dollars\s+)?"
    r"(thousands?|millions?|billions?|trillions?)\b",
    re.IGNORECASE,
)



def remove_temporal_years(text):
    text = re.sub(
        r"\b(?:January|February|March|April|May|June|July|"
        r"August|September|October|November|December)"
        r"\s+\d{1,2},?\s+(?:19|20)\d{2}\b",
        "",
        text,
        flags=re.I,
    )

    text = re.sub(
        r"\b(?:19|20)\d{2}\s+Form\s+10-K\b",
        "Form 10-K",
        text,
        flags=re.I,
    )

    return re.sub(
        r"\b(in|during|for|as of|fiscal(?:\s+year)?)\s+"
        r"((?:19|20)\d{2})\b"
        r"(?!\s*(?:thousand|million|billion|trillion|%))",
        r"\1",
        text,
        flags=re.I,
    )


def extract_numbers(text, default_unit=None):
    text = remove_temporal_years(text)
    text = CITATION.sub("", text)
    text = text.replace("**", "").replace("__", "")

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
            "precision": (
                SCALES[unit].scaleb(
                    Decimal(match.group("value").replace(",", ""))
                    .as_tuple().exponent
                )
                if unit in SCALES
                and match.group("unit")

                else None
            ),
        }



PRIMARY_HEADER = re.compile(
    r"\(\s*(?:dollars\s+)?in\s+"
    r"(thousands?|millions?|billions?|trillions?)"
    r"\s*(?:,\s*except|\))",
    re.IGNORECASE,
)


def get_default_unit(text):
    primary = {
        m.lower().rstrip("s")
        for m in PRIMARY_HEADER.findall(text)
    }

    if len(primary) == 1:
        return next(iter(primary))

    if len(primary) > 1:
        return None

    headers = {
        m.lower().rstrip("s")
        for m in UNIT_HEADER.findall(text)
    }

    return next(iter(headers)) if len(headers) == 1 else None


def evidence_numbers(document):
    text = document.get("text", "")


    default_unit = get_default_unit(text)

    # Remove pure year-column headings, not monetary
    # amounts that happen to have four digits.
    text = re.sub(
        r"(?m)^\s*(?:(?:19|20)\d{2}[ \t]+)+"
        r"(?:19|20)\d{2}[ \t]*$",
        "",
        text,
    )

    # Do not apply the monetary scale to per-share
    # or share-count rows.
    text = "\n".join(
        line for line in text.splitlines()
        if not re.match(
            r"\s*(?:earnings per share|"
            r"weighted.average shares|shares outstanding)",
            line,
            re.I,
        )
    )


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

        from rag.metric_grounding import evidence_for_claim, scoped_values

        cited = evidence_for_claim(line, [evidence[i - 1] for i in ids])
        eligible = {id(document) for document in cited}
        supported = {
            value for source_id in ids
            if id(evidence[source_id - 1]) in eligible
            for value in source_numbers[source_id - 1]
        }

        scoped = scoped_values(
            line,
            cited, evidence
        )

        # Statement-column scope applies to monetary metrics, not to
        # percentages appearing in narrative MD&A discussions.
        # A rate such as Data Center revenue growth of 217% is not a
        # revenue amount from an income statement row.
        if scoped is not None:
            monetary_support = scoped
        else:
            monetary_support = None

        for number in extract_numbers(line, get_default_unit(line)):
            checked += 1

            key = (number["kind"], number["value"])

            claim_support = (
                monetary_support
                if monetary_support is not None
                and number["kind"] != "percentage"
                else supported
            )

            matched = key in claim_support

            precision = number.get("precision")

            if (
                not matched
                and precision is not None
                and (
                    re.search(
                        r"\b(?:approximately|about|roughly|around)\b",
                        line,
                        re.I,
                    )
                    or (
                        scoped is not None
                        and "." in number["raw"]
                        and precision >= Decimal("1000000")
                    )
                )
            ):
                for kind, value in claim_support:
                    if kind != number["kind"]:
                        continue

                    rounded = (
                        (value / precision).quantize(
                            Decimal("1"),
                            rounding=ROUND_HALF_UP
                        ) * precision
                    )

                    if rounded == number["value"]:
                        matched = True
                        break

            if not matched:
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
