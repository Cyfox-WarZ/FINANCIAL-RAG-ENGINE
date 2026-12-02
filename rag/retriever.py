import re
import numpy as np

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from config import (
    RERANKER_MODEL,
    RETRIEVAL_TOP_K,
    RERANK_TOP_K
)

from rag.embeddings import embed_query


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class Retriever:

    def __init__(self, model, index, documents):

        self.model = model
        self.index = index
        self.documents = documents
        self.reranker = CrossEncoder(RERANKER_MODEL)

        self.bm25_indexes = {}

    def get_bm25(self, ticker, fiscal_year):

        key = (ticker, fiscal_year)

        if key not in self.bm25_indexes:

            ids = [
                i for i, doc in enumerate(self.documents)
                if (not ticker or doc["ticker"] == ticker)
                and (
                    not fiscal_year
                    or doc["fiscal_year"] == fiscal_year
                )
            ]

            if not ids:
                return None, []

            corpus = [
                tokenize(self.documents[i]["text"])
                for i in ids
            ]

            self.bm25_indexes[key] = (
                BM25Okapi(corpus), ids
            )

        return self.bm25_indexes[key]

    def retrieve(
        self,
        query,
        ticker=None,
        fiscal_year=None,
        top_k=RETRIEVAL_TOP_K,
        rerank_k=RERANK_TOP_K,
        selection_mode="mixed"
    ):

        candidate_k = max(40, top_k)

        # Stage 1: Semantic retrieval

        vector = embed_query(self.model, query)

        distances, indices = self.index.search(
            vector, self.index.ntotal
        )

        semantic_ids = []
        semantic_scores = {}

        for score, idx in zip(
            distances[0], indices[0]
        ):

            idx = int(idx)

            if idx < 0:
                continue

            doc = self.documents[idx]

            if ticker and doc["ticker"] != ticker:
                continue

            if fiscal_year and doc["fiscal_year"] != fiscal_year:
                continue

            semantic_ids.append(idx)
            semantic_scores[idx] = float(score)

            if len(semantic_ids) >= candidate_k:
                break

        # Stage 2: BM25 keyword retrieval

        bm25, valid_ids = self.get_bm25(
            ticker, fiscal_year
        )

        if bm25 is None:
            return []

        lexical_scores = bm25.get_scores(
            tokenize(query)
        )

        lexical_order = np.argsort(
            lexical_scores
        )[::-1][:candidate_k]

        lexical_ids = [
            valid_ids[int(i)]
            for i in lexical_order
            if lexical_scores[i] > 0
        ]

        # Stage 3: Reciprocal Rank Fusion

        fusion_scores = {}

        for ranking in [semantic_ids, lexical_ids]:

            for rank, idx in enumerate(ranking, 1):

                fusion_scores[idx] = (
                    fusion_scores.get(idx, 0.0)
                    + 1.0 / (60 + rank)
                )

        fused_ids = sorted(
            fusion_scores,
            key=fusion_scores.get,
            reverse=True
        )

        candidate_ids = fused_ids[:candidate_k]

        if not candidate_ids:
            return []

        # Stage 4: Cross-encoder reranking

        pairs = [
            [query, self.documents[i]["text"]]
            for i in candidate_ids
        ]

        scores = self.reranker.predict(pairs)

        ranked = np.argsort(scores)[::-1]

        score_map = {
            idx: float(score)
            for idx, score in zip(candidate_ids, scores)
        }

        # Stage 5: Evidence selection

        if rerank_k < 1:
            raise ValueError("rerank_k must be positive.")

        if selection_mode == "pure":

            selected = [
                candidate_ids[int(i)]
                for i in ranked[:rerank_k]
            ]

        elif selection_mode == "mixed":

            cross_encoder_count = max(1, rerank_k - 2)

            selected = [
                candidate_ids[int(i)]
                for i in ranked[:cross_encoder_count]
            ]

            for idx in candidate_ids:

                if len(selected) >= rerank_k:
                    break

                if idx not in selected:
                    selected.append(idx)

        else:
            raise ValueError(
                f"Unknown selection mode: {selection_mode}"
            )

        results = []

        for idx in selected:

            doc = self.documents[idx].copy()

            embedding = self.index.reconstruct(idx)

            doc["similarity_score"] = float(
                np.dot(vector[0], embedding)
            )

            doc["rerank_score"] = score_map[idx]
            doc["fusion_score"] = fusion_scores[idx]

            results.append(doc)

        return results

    def retrieve_multiple(self, query, tickers, years):

        results = []

        for ticker in tickers:
            for year in years:

                results.extend(
                    self.retrieve(
                        query,
                        ticker=ticker,
                        fiscal_year=year
                    )
                )

        return results
