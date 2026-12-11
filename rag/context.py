from collections import defaultdict

from rag.metric_grounding import inherit_statement_context


class ContextExpander:

    def __init__(self, documents):

        self.pages = defaultdict(list)

        for doc in documents:

            key = (
                doc["ticker"],
                doc["fiscal_year"],
                doc["source"],
                doc["page"]
            )

            self.pages[key].append(doc)

    @staticmethod
    def filing_key(doc):

        return (
            doc["ticker"],
            doc["fiscal_year"],
            doc["source"]
        )

    def expand(self, evidence, max_extra=2):

        expanded = list(evidence)

        seen = {
            doc["chunk_id"]
            for doc in evidence
        }

        for doc in evidence:

            if doc.get("retrieval_method") != "financial_table":
                continue

            nearby = {
                candidate["chunk_id"]: candidate
                for offset in (-2, -1, 0)
                for candidate in self.pages.get(
                    self.filing_key(doc) + (doc["page"] + offset,), []
                )
            }
            contextualized = inherit_statement_context(doc, nearby.values())
            for chunk_id in contextualized.get("context_chunk_ids", []):
                if chunk_id not in seen:
                    expanded.append({
                        **nearby[chunk_id],
                        "retrieval_method": "page_context",
                        "parent_chunk_id": doc["chunk_id"],
                    })
                    seen.add(chunk_id)

            added = 0

            for offset in [-1, 1]:

                if added >= max_extra:
                    break

                page = doc["page"] + offset

                if page < 1:
                    continue

                key = self.filing_key(doc) + (page,)

                neighbors = self.pages.get(key, [])

                if not neighbors:
                    continue

                neighbor = (
                    neighbors[-1]
                    if offset == -1
                    else neighbors[0]
                )

                if neighbor["chunk_id"] in seen:
                    continue

                result = neighbor.copy()

                result["retrieval_method"] = "page_context"
                result["parent_chunk_id"] = doc["chunk_id"]

                expanded.append(result)
                seen.add(result["chunk_id"])
                added += 1

        return self.order_evidence(expanded)

    def order_evidence(self, evidence):

        ordered = []
        used = set()

        for doc in evidence:

            if doc["chunk_id"] in used:
                continue

            if doc.get("retrieval_method") == "financial_table":

                filing = self.filing_key(doc)
                pages = {doc["page"]}

                available_pages = {
                    d["page"]
                    for d in evidence
                    if self.filing_key(d) == filing
                }

                while min(pages) - 1 in available_pages:
                    pages.add(min(pages) - 1)

                while max(pages) + 1 in available_pages:
                    pages.add(max(pages) + 1)

                group = [
                    d for d in evidence
                    if self.filing_key(d) == filing
                    and d["page"] in pages
                    and d["chunk_id"] not in used
                ]

                group.sort(
                    key=lambda d: (
                        d["page"],
                        int(d["chunk_id"].rsplit("-c", 1)[1])
                    )
                )

                for item in group:
                    ordered.append(item)
                    used.add(item["chunk_id"])

            else:
                ordered.append(doc)
                used.add(doc["chunk_id"])

        return ordered
