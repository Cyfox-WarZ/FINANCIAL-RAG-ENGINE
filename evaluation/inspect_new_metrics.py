from pathlib import Path

from rag.vector_store import load_index
from rag.financial_tables import retrieve_financial_tables

index, documents, info = load_index()

tickers = ["AAPL", "GOOGL", "MSFT", "NVDA", "META"]

metrics = [
    "gross_profit",
    "operating_income",
    "operating_cash_flow",
    "total_assets"
]

report = []

for ticker in tickers:

    for metric in metrics:

        report.append("=" * 80)
        report.append(f"{ticker} | FY2024 | {metric}")

        results = retrieve_financial_tables(
            documents,
            ticker,
            2024,
            metric,
            top_k=5
        )

        report.append(f"Candidates: {len(results)}")

        for d in results:

            report.append("-" * 60)
            report.append(f"Source: {d['source']}")
            report.append(f"PDF page: {d['page']}")
            report.append(f"Score: {d['financial_score']}")

            neighbors = [
                n for n in documents
                if n["ticker"] == ticker
                and n["fiscal_year"] == 2024
                and n["source"] == d["source"]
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

output = Path("evaluation/expanded_metric_evidence.txt")

output.write_text(
    "\n".join(report),
    encoding="utf-8"
)

print(f"Saved to {output}")
