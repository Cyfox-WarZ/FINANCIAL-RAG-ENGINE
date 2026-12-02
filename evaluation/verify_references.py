import json
import re
from pathlib import Path
from rag.vector_store import load_index

index, documents, info = load_index()

questions = json.loads(
    Path("evaluation/questions.json").read_text(
        encoding="utf-8"
    )
)

found_count = 0

for q in questions:

    expected = str(q["expected_value"])
    pattern = rf"(?<!\d){expected}(?!\d)"

    matches = [
        d for d in documents
        if d["ticker"] == q["ticker"]
        and d["fiscal_year"] == q["fiscal_year"]
        and re.search(
            pattern,
            d["text"].replace(",", "")
        )
    ]

    pages = sorted({
        d["page"] for d in matches
    })

    found_count += bool(matches)

    print(
        f"{q['id']:30} | "
        f"{q['expected_value']:>8,} | "
        f"Matches: {len(matches):3} | "
        f"Pages: {pages}"
    )

print(
    f"\nReference values located: "
    f"{found_count}/{len(questions)}"
)
