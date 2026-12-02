import numpy as np
from sentence_transformers import CrossEncoder

from config import (
    RERANKER_MODEL,
    RETRIEVAL_TOP_K,
    RERANK_TOP_K
)

from rag.embeddings import embed_query


class Retriever:

    def __init__(self, model, index, documents):
        self.model = model
        self.index = index
        self.documents = documents
        self.reranker = CrossEncoder(RERANKER_MODEL)

    def retrieve(
        self,
        query,
        ticker=None,
        fiscal_year=None,
        top_k=RETRIEVAL_TOP_K,
        rerank_k=RERANK_TOP_K
    ):
        query_vector = embed_query(self.model, query)

        distances, indices = self.index.search(
            query_vector,
            self.index.ntotal
        )

        candidates = []

        for score, idx in zip(distances[0], indices[0]):

            if idx < 0:
                continue

            document = self.documents[int(idx)]

            if ticker and document["ticker"] != ticker:
                continue

            if fiscal_year and document["fiscal_year"] != fiscal_year:
                continue

            candidate = document.copy()
            candidate["similarity_score"] = float(score)

            candidates.append(candidate)

            if len(candidates) >= top_k:
                break

        if not candidates:
            return []

        pairs = [
            [query, document["text"]]
            for document in candidates
        ]

        scores = self.reranker.predict(pairs)

        ranked_indices = np.argsort(scores)[::-1][:rerank_k]

        results = []

        for idx in ranked_indices:
            result = candidates[int(idx)].copy()
            result["rerank_score"] = float(scores[idx])
            results.append(result)

        return results

    def retrieve_multiple(self, query, tickers, years):

        results = []

        for ticker in tickers:
            for year in years:
                matches = self.retrieve(
                    query,
                    ticker=ticker,
                    fiscal_year=year
                )

                results.extend(matches)

        return results
