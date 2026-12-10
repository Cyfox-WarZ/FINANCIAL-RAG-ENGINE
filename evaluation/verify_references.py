import argparse
import json
import re
from pathlib import Path
from rag.vector_store import load_index
from evaluation.benchmark_io import output_argument, output_path


def contains_number(text, value):

    pattern = (
        rf"(?<![\d.])"
        rf"{re.escape(str(value))}"
        rf"(?![\d.])"
    )

    return bool(
        re.search(pattern, text.replace(",", ""))
    )


parser = argparse.ArgumentParser(description="Verify numerical presence of reference operands")
output_argument(parser, "references.json")
output = output_path(parser, parser.parse_args())
_, documents, _ = load_index()

questions = json.loads(
    Path("evaluation/questions.json").read_text(
        encoding="utf-8"
    )
)

report = []

for q in questions:

    required = q.get(
        "required_values",
        [q["expected_value"]]
    )

    filing = [
        d for d in documents
        if d["ticker"] == q["ticker"]
        and d["fiscal_year"] == q["fiscal_year"]
    ]

    evidence = []

    for value in required:

        matches = [
            d for d in filing
            if contains_number(d["text"], value)
        ]

        evidence.append({
            "value": value,
            "found": bool(matches),
            "match_count": len(matches),
            "pages": sorted({
                d["page"] for d in matches
            }),
            "sources": sorted({
                d["source"] for d in matches
            }),
            "chunk_ids": [
                d["chunk_id"] for d in matches
            ]
        })

    complete = all(
        item["found"] for item in evidence
    )

    row = {
        "id": q["id"],
        "ticker": q["ticker"],
        "fiscal_year": q["fiscal_year"],
        "metric": q["metric"],
        "expected_value": q["expected_value"],
        "unit": q["unit"],
        "reference_type": q.get(
            "reference_type", "reported"
        ),
        "numerical_presence_verified": complete,
        "semantic_verification": "pending",
        "evidence": evidence
    }

    report.append(row)

    print(
        f"{q['id']:32} | "
        f"Required: {required} | "
        f"Located: {complete}"
    )

with output.open("x", encoding="utf-8") as stream:
    json.dump(report, stream, indent=2)

count = sum(
    row["numerical_presence_verified"]
    for row in report
)

print(
    f"\nNumerical reference coverage: "
    f"{count}/{len(questions)}"
)

print("Semantic verification remains separate.")
print(f"Report saved to {output}")
