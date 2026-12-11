import argparse
import csv
import json
import re
import time
from pathlib import Path

from rag.embeddings import load_embedding_model
from rag.vector_store import load_index
from rag.retriever import Retriever
from rag.query import enrich_query
from rag.financial_tables import retrieve_financial_tables, retrieve_metric_evidence
from evaluation.benchmark_io import (
    matching_rank as required_rank, output_argument, output_path
)


def matching_rank(results, expected):
    pattern = rf"(?<!\d){expected}(?!\d)"

    for rank, doc in enumerate(results, 1):
        if re.search(pattern, doc["text"].replace(",", "")):
            return rank

    return 0


def combine(tables, hybrid, limit=5):
    results = []
    seen = set()

    for doc in tables + hybrid:
        chunk_id = doc["chunk_id"]

        if chunk_id not in seen:
            seen.add(chunk_id)
            results.append(doc)

        if len(results) >= limit:
            break

    return results


parser = argparse.ArgumentParser(description="Compare mixed and pure reranking at five chunks")
output_argument(parser, "reranking.csv")
output = output_path(parser, parser.parse_args())
questions = json.loads(
    Path("evaluation/questions.json").read_text(
        encoding="utf-8-sig"
    )
)

print("Loading models and index...")

index, documents, info = load_index()
model = load_embedding_model()
retriever = Retriever(model, index, documents)

rows = []

for i, q in enumerate(questions):

    ticker = q["ticker"]
    year = q["fiscal_year"]

    query = enrich_query(
        q["question"], q["company"], ticker, year
    )

    start = time.perf_counter()

    tables = retrieve_metric_evidence(
        documents,
        ticker,
        year,
        q["metric"],
        top_k=3
    )

    table_time = time.perf_counter() - start

    legacy_tables = retrieve_financial_tables(
        documents, ticker, year, q["metric"], top_k=3
    )

    modes = (
        ["mixed", "pure"]
        if i % 2 == 0
        else ["pure", "mixed"]
    )

    ranks = {}

    for mode in modes:

        start = time.perf_counter()

        hybrid = retriever.retrieve(
            query,
            ticker=ticker,
            fiscal_year=year,
            top_k=20,
            rerank_k=5,
            selection_mode=mode
        )

        hybrid_time = time.perf_counter() - start

        start = time.perf_counter()

        combined = combine(tables, hybrid)

        combined_time = (
            hybrid_time
            + table_time
            + time.perf_counter() - start
        )

        configurations = [
            (f"hybrid_{mode}", hybrid, hybrid, hybrid_time),
            (f"financial_{mode}", combined, combine(legacy_tables, hybrid), combined_time),
        ]
        required = q.get("required_values", [q["expected_value"]])
        for method, results, legacy_results, elapsed in configurations:
            rank = required_rank(results, required)
            ranks[method] = rank

            rows.append({
                "question_id": q["id"],
                "split": q["split"],
                "metric": q["metric"],
                "method": method,
                "hit_at_5": int(rank > 0),
                "rank": rank,
                "legacy_rank": matching_rank(legacy_results, q["expected_value"]),
                "reciprocal_rank": 1 / rank if rank else 0,
                "latency_seconds": round(elapsed, 4)
            })

    print(
        f"{q['id']:30} | "
        f"HM: {ranks['hybrid_mixed']} | "
        f"HP: {ranks['hybrid_pure']} | "
        f"FM: {ranks['financial_mixed']} | "
        f"FP: {ranks['financial_pure']}"
    )



with output.open("x", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file, fieldnames=list(rows[0])
    )
    writer.writeheader()
    writer.writerows(rows)


methods = [
    "hybrid_mixed",
    "hybrid_pure",
    "financial_mixed",
    "financial_pure"
]

for split in ["all", "development", "additional_evaluation", "expanded_evaluation"]:

    print(f"\nDATASET: {split}")
    print("=" * 65)

    for method in methods:

        subset = [
            r for r in rows
            if r["method"] == method
            and (split == "all" or r["split"] == split)
        ]

        count = len(subset)
        hits = sum(r["hit_at_5"] for r in subset)

        mrr = sum(
            r["reciprocal_rank"] for r in subset
        ) / count

        latency = sum(
            r["latency_seconds"] for r in subset
        ) / count

        print(
            f"{method:20} | "
            f"Hit@5: {hits}/{count} ({100*hits/count:.1f}%) | "
            f"MRR: {mrr:.3f} | "
            f"Latency: {latency:.3f}s"
        )

print(f"\nResults saved to {output}")
