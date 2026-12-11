import re


CAUSE = re.compile(
    r"\b(?:driven by|due to|caused by|attributable to|attributed to|resulted from)\b",
    re.I,
)
CAUSE_LABEL = re.compile(
    r"\b(?:drivers?|causes?|reasons?)\s*:", re.I
)
SENTENCE_END = re.compile(r"[.!?](?=\s|$)")
CITATION = re.compile(r"\[\s*S\d[^\]\n]*\]")


def normalized_words(text):
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


def causal_clauses(text):
    for sentence in SENTENCE_END.split(text):
        if match := CAUSE.search(sentence):
            subject = normalized_words(sentence[:match.start()].rsplit(":", 1)[-1])
            cause = normalized_words(sentence[match.end():])
            if subject and cause:
                yield subject, cause


def validate_causal_grounding(answer, evidence, citation_validator):
    unsupported = []
    for line in answer.splitlines():
        text = CITATION.sub("", line)
        claims = list(causal_clauses(text))
        ids = citation_validator(line, evidence)["valid_ids"]
        if not claims:
            if CAUSE_LABEL.search(text) or CAUSE.search(text):
                unsupported.append({"claim": line, "cited_sources": ids})
            continue
        cited_clauses = [
            clause for source_id in ids
            for clause in causal_clauses(evidence[source_id - 1].get("text", ""))
        ]
        for subject, cause in claims:
            # Require the cited passage to identify the same effect and
            # explicitly give the explanation, including any qualifiers.
            if not any(
                subject == cited_subject and cause == cited_cause
                for cited_subject, cited_cause in cited_clauses
            ):
                unsupported.append({"claim": line, "cited_sources": ids})
    return {
        "narrative_grounding_passed": not unsupported,
        "unsupported_causal_claims": unsupported,
    }
