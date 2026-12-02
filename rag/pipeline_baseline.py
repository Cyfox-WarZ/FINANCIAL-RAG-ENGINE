from rag.embeddings import load_embedding_model
from rag.vector_store import load_index
from rag.retriever import Retriever
from rag.generator import generate_answer


class RAGPipeline:

    def __init__(self):

        self.index, self.documents, self.info = load_index()

        self.model = load_embedding_model()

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

        return query

    def ask(self, question, tickers, years):

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        if not tickers or not years:
            raise ValueError("Select companies and fiscal years.")

        evidence = []
        missing = []

        for ticker in dict.fromkeys(tickers):

            for year in dict.fromkeys(years):

                if (ticker, year) not in self.available_pairs:
                    missing.append(f"{ticker} FY{year}")
                    continue

                query = self.enrich_query(
                    question, ticker, year
                )

                results = self.retriever.retrieve(
                    query,
                    ticker=ticker,
                    fiscal_year=year
                )

                if not results:
                    missing.append(f"{ticker} FY{year}")

                evidence.extend(results)

        answer = generate_answer(question, evidence)

        if missing:
            answer += (
                "\n\nMissing retrieval results: "
                + ", ".join(missing)
            )

        return {
            "question": question,
            "answer": answer,
            "sources": evidence,
            "source_count": len(evidence),
            "missing": missing
        }
