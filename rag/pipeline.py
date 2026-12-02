from rag.embeddings import load_embedding_model
from rag.vector_store import load_index
from rag.retriever import Retriever
from rag.generator import generate_answer
from rag.context import ContextExpander
from rag.validation import validate_citations

from rag.financial_tables import (
    detect_metrics,
    retrieve_financial_tables
)


class RAGPipeline:

    def __init__(self):

        self.index, self.documents, self.info = load_index()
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

        company = self.companies[ticker]

        query = (
            f"{question}\n"
            f"Focus on {company} ({ticker}) "
            f"for fiscal year {year}."
        )

        if "revenue" in question.lower():

            query += (
                " Total annual revenue, total net sales, "
                "consolidated statements of income "
                "or statements of operations."
            )

        if "risk" in question.lower():
            query += (
                " Item 1A Risk Factors. "
                "Material business risks, competition, "
                "regulatory risks, operational risks, "
                "economic risks and cybersecurity."
            )

        return query

    def ask(self, question, tickers, years):

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        if not tickers or not years:
            raise ValueError("Select companies and fiscal years.")

        tickers = list(dict.fromkeys(tickers))
        years = list(dict.fromkeys(years))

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

                    tables = retrieve_financial_tables(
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
            "Use plain-text arithmetic for calculations. "
            "Do not use LaTeX, math delimiters or backslash commands. "
            "Use ordinary Markdown tables and readable equations."
        )

        evidence = self.context_expander.expand(evidence)
        answer = generate_answer(
            scoped_question,
            evidence
        )

        if missing:

            answer += (
                "\n\nMissing retrieval results: "
                + ", ".join(missing)
            )

        citation_report = validate_citations(
            answer, evidence
        )

        return {
            "citation_report": citation_report,
            "question": question,
            "answer": answer,
            "sources": evidence,
            "source_count": len(evidence),
            "missing": missing,
            "detected_metrics": metrics
        }
