from rag.query import is_explanatory_question, narrative_query
from rag.query import enrich_query
from rag.embeddings import load_embedding_model
from rag.vector_store import load_index
from rag.retriever import Retriever
from rag.generator import generate_answer, limit_evidence
from rag.context import ContextExpander
from rag.validation import guard_answer
from rag.statement_extraction import build_statement_catalog
from rag.direct_answers import build_direct_answer

from rag.financial_tables import (
    detect_metrics,
    retrieve_metric_evidence
)


class RAGPipeline:

    def __init__(self):

        self.index, self.documents, self.info = load_index()
        self.statement_catalog = build_statement_catalog(
            self.documents
        )
        self.model = load_embedding_model()
        self.context_expander = ContextExpander(self.documents)

        self.retriever = Retriever(
            self.model,
            self.index,
            self.documents
        )

        self.companies = {
            doc["ticker"]: doc["company"]
            for doc in self.documents
        }

        self.available_pairs = {
            (doc["ticker"], doc["fiscal_year"])
            for doc in self.documents
        }

    def enrich_query(self, question, ticker, year):

        return enrich_query(
            question,
            self.companies[ticker],
            ticker,
            year
        )

    def ask(self, question, tickers, years):

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        if not tickers or not years:
            raise ValueError("Select companies and fiscal years.")

        tickers = list(dict.fromkeys(tickers))
        years = list(dict.fromkeys(years))

        direct = build_direct_answer(
            question,
            tickers,
            years,
            getattr(self, "statement_catalog", {}),
            self.documents
        )

        if direct is not None:
            return direct

        metrics = detect_metrics(question)

        evidence = []
        missing = []
        seen = set()

        for ticker in tickers:

            for year in years:

                if (ticker, year) not in self.available_pairs:

                    missing.append(f"{ticker} FY{year}")
                    continue

                query = self.enrich_query(
                    question, ticker, year
                )

                selected = []

                for metric in metrics:

                    tables = retrieve_metric_evidence(
                        self.documents,
                        ticker,
                        year,
                        metric,
                        top_k=3
                    )

                    selected.extend(tables)

                hybrid_results = self.retriever.retrieve(
                    query,
                    ticker=ticker,
                    fiscal_year=year,
                    rerank_k=5
                )

                for doc in hybrid_results:

                    doc["retrieval_method"] = "hybrid"

                selected.extend(hybrid_results)

                # Retrieve management explanations for causal questions
                # without changing the standard numerical retrieval path.
                if is_explanatory_question(question):
                    narrative_results = self.retriever.retrieve(
                        narrative_query(query),
                        ticker=ticker,
                        fiscal_year=year,
                        rerank_k=5
                    )

                    for doc in narrative_results:
                        doc["retrieval_method"] = "narrative"

                    selected.extend(narrative_results)

                if not selected:
                    missing.append(f"{ticker} FY{year}")

                for doc in selected:

                    chunk_id = doc["chunk_id"]

                    if chunk_id in seen:
                        continue

                    seen.add(chunk_id)
                    evidence.append(doc)

        company_names = [
            self.companies.get(ticker, ticker)
            for ticker in tickers
        ]

        scoped_question = (
            f"{question}\n\n"
            f"Selected companies: {', '.join(company_names)}.\n"
            f"Selected fiscal years: "
            f"{', '.join(map(str, years))}.\n"
            "Restrict the answer to these companies and years. "
            "For numerical comparisons, cover every requested "
            "company-year combination. "
            "Use historical figures inside filings only when "
            "they correspond to the selected fiscal years. "
            "Do not assume missing units or year headings. "
            "Clearly mark any unsupported figures. "
            "Gross profit may be calculated as revenue minus cost of revenue. "
            "Use operands from the same company, fiscal year and units. "
            "Explicitly distinguish calculated figures from reported figures. "
            "Cite the evidence for every operand. "
            "Prefer directly reported figures over derived figures. "
            "Do not introduce unnecessary calculations or unrelated metrics. "
            "Check every arithmetic operation before presenting it. "
            "Ensure component values belong to the same accounting category. "
            "Treat calculations based on rounded percentages as estimates, never exact figures. "
            "Do not infer customer rankings unless explicitly supported. "
            "Distinguish missing retrieved evidence from proof that something does not exist. "
            "Use individual citation identifiers rather than citation ranges. "
            "Use plain-text arithmetic for calculations. "
            "Do not use LaTeX, math delimiters or backslash commands. "
            "Use ordinary Markdown tables and readable equations."
        )

        evidence = self.context_expander.expand(evidence)

        before_budget = {
            (d["ticker"], d["fiscal_year"])
            for d in evidence
        }

        evidence = limit_evidence(evidence)

        after_budget = {
            (d["ticker"], d["fiscal_year"])
            for d in evidence
        }

        context_omitted = [
            f"{ticker} FY{year}"
            for ticker, year in sorted(
                before_budget - after_budget
            )
        ]

        missing = list(dict.fromkeys(
            missing + context_omitted
        ))

        if context_omitted:
            scoped_question += (
                "\nEvidence omitted by context budget: "
                + ", ".join(context_omitted)
                + ". Do not answer for these omitted pairs."
            )
        answer = generate_answer(
            scoped_question,
            evidence
        )

        answer, citation_report = guard_answer(
            answer, evidence
        )

        if missing:

            answer += (
                "\n\nMissing retrieval results: "
                + ", ".join(missing)
            )

        return {
            "citation_report": citation_report,
            "question": question,
            "answer": answer,
            "sources": evidence,
            "source_count": len(evidence),
            "missing": missing,
            "context_omitted": context_omitted,
            "detected_metrics": metrics
        }
