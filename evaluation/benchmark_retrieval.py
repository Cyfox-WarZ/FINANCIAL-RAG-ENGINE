import argparse
import json
import re
import csv
import time
from pathlib import Path

from rag.embeddings import load_embedding_model
from rag.vector_store import load_index
from rag.retriever_baseline import Retriever as BaselineRetriever
from rag.retriever import Retriever as HybridRetriever
from rag.financial_tables import retrieve_metric_evidence
from rag.query import enrich_query
from evaluation.benchmark_io import output_argument, output_path


def matching_rank(results, question):

    required = question.get(
        "required_values",
        [question["expected_value"]]
    )

    remaining = set(required)

    for rank, doc in enumerate(results, 1):

        normalized = doc["text"].replace(",", "")

        for value in list(remaining):

            pattern = (
                rf"(?<![\d.])"
                rf"{re.escape(str(value))}"
                rf"(?![\d.])"
            )

            if re.search(pattern, normalized):
                remaining.remove(value)

        if not remaining:
            return rank

    return 0


def combine_results(tables, hybrid, limit=5):

    combined = []
    seen = set()

    for doc in tables + hybrid:

        chunk_id = doc["chunk_id"]

        if chunk_id in seen:
            continue

        seen.add(chunk_id)
        combined.append(doc)

        if len(combined) >= limit:
            break

    return combined


parser = argparse.ArgumentParser(description="Benchmark dense, hybrid and table-aware retrieval")
output_argument(parser, "retrieval.csv")
output = output_path(parser, parser.parse_args())
questions = json.loads(
    Path("evaluation/questions.json").read_text(
        encoding="utf-8"
    )
)

print("Loading index and models...")

index, documents, info = load_index()
model = load_embedding_model()

baseline = BaselineRetriever(
    model, index, documents
)

hybrid = HybridRetriever(
    model, index, documents
)

rows = []

for q in questions:

    ticker = q["ticker"]
    year = q["fiscal_year"]
    query = enrich_query(
        q["question"],
        q["company"],
        ticker,
        year
    )
    metric = q["metric"]
    expected = q["expected_value"]

    start = time.perf_counter()

    baseline_results = baseline.retrieve(
        query,
        ticker=ticker,
        fiscal_year=year,
        top_k=20,
        rerank_k=5
    )

    baseline_time = time.perf_counter() - start

    start = time.perf_counter()

    hybrid_results = hybrid.retrieve(
        query,
        ticker=ticker,
        fiscal_year=year,
        top_k=20,
        rerank_k=5
    )

    hybrid_time = time.perf_counter() - start

    start = time.perf_counter()

    table_results = retrieve_metric_evidence(
        documents,
        ticker,
        year,
        metric,
        top_k=3
    )

    v2_results = combine_results(
        table_results,
        hybrid_results,
        limit=5
    )

    v2_time = (
        hybrid_time
        + time.perf_counter() - start
    )

    methods = [
        ("baseline", baseline_results, baseline_time),
        ("hybrid", hybrid_results, hybrid_time),
        ("v2", v2_results, v2_time)
    ]

    ranks = []

    for method, results, elapsed in methods:

        rank = matching_rank(results, q)
        ranks.append(rank)

        rows.append({
            "question_id": q["id"],
            "split": q["split"],
            "metric": metric,
            "method": method,
            "hit_at_5": int(rank > 0),
            "rank": rank,
            "reciprocal_rank": 1 / rank if rank else 0,
            "latency_seconds": round(elapsed, 4)
        })

    print(
        f"{q['id']:30} | "
        f"Baseline: {ranks[0]} | "
        f"Hybrid: {ranks[1]} | "
        f"V2: {ranks[2]}"
    )


with output.open(
    "x",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(rows[0])
    )

    writer.writeheader()
    writer.writerows(rows)


print("\n" + "=" * 65)
print("RETRIEVAL BENCHMARK")
print("=" * 65)

for split in [
    "all",
    "development",
    "additional_evaluation",
    "expanded_evaluation"
]:

    print(f"\nDataset: {split}")

    for method in ["baseline", "hybrid", "v2"]:

        subset = [
            row for row in rows
            if row["method"] == method
            and (
                split == "all"
                or row["split"] == split
            )
        ]

        hits = sum(r["hit_at_5"] for r in subset)
        count = len(subset)

        mrr = sum(
            r["reciprocal_rank"] for r in subset
        ) / count

        latency = sum(
            r["latency_seconds"] for r in subset
        ) / count

        print(
            f"{method:10} | "
            f"Hit@5: {hits}/{count} "
            f"({100*hits/count:.1f}%) | "
            f"MRR@5: {mrr:.3f} | "
            f"Latency: {latency:.3f}s"
        )

print(f"\nResults saved to {output}")
