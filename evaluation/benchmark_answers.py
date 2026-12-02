import json
import re
import time
from decimal import Decimal
from pathlib import Path

from rag.pipeline import RAGPipeline


def contains_number(text, expected):

    normalized = text.replace(",", "")

    return bool(re.search(
        rf"(?<![\d.]){re.escape(str(expected))}(?![\d.])",
        normalized
    ))


def answer_value_found(answer, expected):

    pattern = (
        r"(?<![\d.])"
        r"(\d[\d,]*(?:\.\d+)?)"
        r"\s*(trillion|billion|million|tn|bn|mn|[TBM])?"
        r"\b"
    )

    multipliers = {
        "trillion": Decimal("1000000"),
        "billion": Decimal("1000"),
        "million": Decimal("1"),
        "tn": Decimal("1000000"),
        "bn": Decimal("1000"),
        "mn": Decimal("1"),
        "t": Decimal("1000000"),
        "b": Decimal("1000"),
        "m": Decimal("1")
    }

    for match in re.finditer(pattern, answer, re.I):

        value = Decimal(
            match.group(1).replace(",", "")
        )

        unit = (match.group(2) or "").lower()

        if unit:
            value *= multipliers[unit]

        if value == Decimal(expected):
            return True

    return False


questions = json.loads(
    Path("evaluation/questions.json").read_text(
        encoding="utf-8"
    )
)

print("Loading RAG pipeline...")
pipeline = RAGPipeline()

results = []

output = Path(
    "evaluation/end_to_end_v21_expanded.json"
)

for i, q in enumerate(questions, 1):

    print(
        f"\n[{i}/{len(questions)}] {q['id']}",
        flush=True
    )

    start = time.perf_counter()

    try:

        result = pipeline.ask(
            q["question"] +
            " Report the exact figure in USD millions.",
            [q["ticker"]],
            [q["fiscal_year"]]
        )

        elapsed = time.perf_counter() - start

        answer = result["answer"]
        sources = result["sources"]
        citations = result["citation_report"]

        expected = q["expected_value"]

        value_found = answer_value_found(
            answer, expected
        )

        required = q.get(
            "required_values", [expected]
        )

        remaining = set(required)
        cited_matches = []

        for source_id in citations["valid_ids"]:

            source = sources[source_id - 1]

            matched = [
                value for value in required
                if contains_number(source["text"], value)
            ]

            if matched:

                remaining.difference_update(matched)

                cited_matches.append({
                    "source_id": source_id,
                    "page": source["page"],
                    "chunk_id": source["chunk_id"],
                    "matched_values": matched,
                    "text": source["text"]
                })

        evidence_complete = not remaining

        passed = (
            value_found
            and evidence_complete
            and citations["has_citations"]
            and citations["all_citations_valid"]
        )

        row = {
            "id": q["id"],
            "split": q["split"],
            "expected_value": expected,
            "answer": answer,
            "value_found": value_found,
            "citation_number_match": evidence_complete,
            "required_values": required,
            "missing_cited_values": sorted(remaining),
            "reference_type": q.get("reference_type", "reported"),
            "citation_report": citations,
            "matching_cited_sources": cited_matches,
            "source_count": len(sources),
            "automated_pass": passed,
            "latency_seconds": round(elapsed, 3),
            "error": None
        }

        print(
            f"Value: {value_found} | "
            f"Cited evidence: {evidence_complete} | "
            f"Pass: {passed} | "
            f"Time: {elapsed:.2f}s"
        )

    except Exception as error:

        row = {
            "id": q["id"],
            "split": q["split"],
            "automated_pass": False,
            "latency_seconds": round(
                time.perf_counter() - start, 3
            ),
            "error": type(error).__name__
        }

        print(f"ERROR: {type(error).__name__}")

    results.append(row)

    output.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8"
    )

    time.sleep(1)


print("\n" + "=" * 60)
print("END-TO-END BENCHMARK")
print("=" * 60)

for split in [
    "all",
    "development",
    "additional_evaluation",
    "expanded_evaluation"
]:

    subset = [
        r for r in results
        if split == "all" or r["split"] == split
    ]

    count = len(subset)

    passed = sum(
        r["automated_pass"] for r in subset
    )

    errors = sum(
        bool(r["error"]) for r in subset
    )

    latency = sum(
        r["latency_seconds"] for r in subset
    ) / count

    print(
        f"{split}: "
        f"{passed}/{count} passed | "
        f"Errors: {errors} | "
        f"Mean latency: {latency:.2f}s"
    )

print(f"\nResults saved to {output}")
