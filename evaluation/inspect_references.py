import json
import re
from pathlib import Path

from rag.vector_store import load_index
from rag.financial_tables import financial_score


index, documents, info = load_index()

questions = json.loads(
    Path("evaluation/questions.json").read_text(
        encoding="utf-8-sig"
    )
)

report = []

for q in questions:

    expected = str(q["expected_value"])
    pattern = rf"(?<![\d.]){re.escape(expected)}(?![\d.])"

    filing = [
        d for d in documents
        if d["ticker"] == q["ticker"]
        and d["fiscal_year"] == q["fiscal_year"]
    ]

    matches = [
        d for d in filing
        if re.search(
            pattern,
            d["text"].replace(",", "")
        )
    ]

    matches.sort(
        key=lambda d: financial_score(
            d["text"], q["metric"]
        ),
        reverse=True
    )

    report.append("=" * 80)
    report.append(q["id"])
    report.append(q["question"])
    report.append(
        f"Expected: {q['expected_value']:,} {q['unit']}"
    )
    report.append(f"Matching chunks: {len(matches)}")

    for d in matches[:3]:

        report.append("-" * 60)
        report.append(f"Source: {d['source']}")
        report.append(f"PDF page: {d['page']}")
        report.append(f"Chunk: {d['chunk_id']}")
        report.append(
            f"Financial score: "
            f"{financial_score(d['text'], q['metric'])}"
        )

        neighbors = [
            n for n in filing
            if n["source"] == d["source"]
            and abs(n["page"] - d["page"]) <= 1
        ]

        neighbors.sort(
            key=lambda n: (
                n["page"],
                int(n["chunk_id"].rsplit("-c", 1)[1])
            )
        )

        for n in neighbors:
            report.append(
                f"\nPAGE {n['page']} | {n['chunk_id']}"
            )
            report.append(n["text"])

    report.append("")

output = Path("evaluation/reference_evidence.txt")

output.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print(f"Reference evidence generated for {len(questions)} questions.")
print(f"Saved to {output}")
