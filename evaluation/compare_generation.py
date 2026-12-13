"""Exercise the same retrieved evidence and guard with three prompt variants."""
import argparse
import json
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

from evaluation.benchmark_io import output_argument, output_path
from rag import generator
from rag.pipeline import RAGPipeline
from rag.validation import guard_answer


CASES = [
    (
        "nvidia-growth", "NVDA", 2024,
        "By what percentage did NVIDIA's Data Center revenue grow year over year in "
        "fiscal 2024, and what drove that growth? Cite the FY2024 filing.",
    ),
    (
        "alphabet-revenue", "GOOGL", 2024,
        "What was Alphabet's revenue in fiscal year 2024? Give the exact amount in "
        "USD millions and cite the supporting statement row.",
    ),
]


def load_variant(source):
    namespace = {"__file__": generator.__file__, "__name__": "benchmark_variant"}
    exec(compile(source, generator.__file__, "exec"), namespace)
    return namespace["generate_answer"]


def run_case(pipeline, generate, ticker, year, question):
    diagnostic = {}

    def capture(candidate, evidence):
        diagnostic["candidate"] = candidate
        diagnostic["candidate_source_ids"] = [document["chunk_id"] for document in evidence]
        return guard_answer(candidate, evidence)

    start = time.perf_counter()
    try:
        with (
            patch("rag.pipeline.generate_answer", side_effect=generate),
            patch("rag.pipeline.guard_answer", side_effect=capture),
        ):
            result = pipeline.ask(question, [ticker], [year])
        report = result["citation_report"]
        diagnostic.update(
            answer=result["answer"],
            citation_report=report,
            missing_numeric_citations=sum(
                item["reason"] == "missing_citation" for item in report["unsupported_numbers"]
            ),
        )
    except Exception as error:
        diagnostic["error"] = type(error).__name__
    diagnostic["latency_seconds"] = round(time.perf_counter() - start, 3)
    return diagnostic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    output_argument(parser, "generation-comparison.json")
    args = parser.parse_args()
    output = output_path(parser, args)
    root = Path(__file__).resolve().parent.parent
    source = subprocess.check_output(
        ["git", "show", "c2813ff:rag/generator.py"], cwd=root, encoding="utf-8"
    )
    anchor = "16. Do not infer column mappings without supporting evidence."
    inline = (
        "\n17. Use unnumbered bullets for lists. Cite sources inline and\n"
        "    omit a separate source list with page numbers or filing dates."
    )
    variants = [
        ("deployment", load_variant(source)),
        ("inline-only", load_variant(source.replace(anchor, anchor + inline, 1))),
        ("review", generator.generate_answer),
    ]
    pipeline = RAGPipeline()
    results = []
    for name, ticker, year, question in CASES:
        for label, generate in variants:
            print(f"{name} {label}", flush=True)
            results.append({
                "case": name, "variant": label,
                **run_case(pipeline, generate, ticker, year, question),
            })
    with output.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2)


if __name__ == "__main__":
    main()
