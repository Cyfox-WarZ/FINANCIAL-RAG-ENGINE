import time
import streamlit as st

from rag.pipeline import RAGPipeline


st.set_page_config(
    page_title="Financial RAG Engine V2.3.0",
    page_icon="📊",
    layout="wide"
)


@st.cache_resource
def load_pipeline():
    return RAGPipeline()


st.title("Financial RAG Engine V2.3.0")

st.caption(
    "AI-powered financial research across "
    "15 annual filings from five technology companies."
)


try:
    pipeline = load_pipeline()

except Exception as error:
    st.error(f"Pipeline initialization failed: {error}")
    st.stop()


company_options = pipeline.companies

available_years = sorted({
    document["fiscal_year"]
    for document in pipeline.documents
})


with st.sidebar:

    st.header("Research Filters")

    selected_tickers = st.multiselect(
        "Companies",
        options=list(company_options.keys()),
        default=["AAPL", "NVDA"],
        format_func=lambda ticker: (
            f"{company_options[ticker]} ({ticker})"
        )
    )

    selected_years = st.multiselect(
        "Fiscal years",
        options=available_years,
        default=[2024]
    )

    st.divider()

    st.header("Dataset")

    st.metric(
        "Indexed filings",
        pipeline.info["total_filings"]
    )

    st.metric(
        "Document chunks",
        f"{len(pipeline.documents):,}"
    )

    st.metric(
        "Embedding dimensions",
        pipeline.info["dimension"]
    )

    st.caption(
        "Embedding model: "
        + pipeline.info["embedding_model"]
    )


with st.form("research_form"):

    question = st.text_input(
        "Ask a financial question",
        placeholder=(
            "Compare the annual revenue of Apple "
            "and NVIDIA in fiscal year 2024."
        )
    )

    submitted = st.form_submit_button(
        "Analyze",
        type="primary"
    )


if submitted:

    if not question.strip():

        st.warning("Please enter a question.")

    elif not selected_tickers or not selected_years:

        st.warning(
            "Select at least one company and fiscal year."
        )

    else:

        try:

            with st.spinner(
                "Retrieving financial evidence and generating answer..."
            ):

                start = time.perf_counter()

                result = pipeline.ask(
                    question,
                    selected_tickers,
                    selected_years
                )

                elapsed = time.perf_counter() - start

                st.session_state["research_result"] = result
                st.session_state["query_latency"] = elapsed

        except Exception as error:

            st.session_state.pop("research_result", None)
            st.session_state.pop("query_latency", None)

            st.error(f"Research failed: {error}")


if "research_result" in st.session_state:

    result = st.session_state["research_result"]

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Query latency",
        f"{st.session_state['query_latency']:.2f}s"
    )

    col2.metric(
        "Retrieved sources",
        result["source_count"]
    )

    col3.metric(
        "Companies represented",
        len({
            source["ticker"]
            for source in result["sources"]
        })
    )

    st.subheader("Financial Analysis")

    st.caption(result["question"])

    safe_answer = result["answer"].replace("$", r"\$")

    st.markdown(safe_answer)

    report = result.get("citation_report", {})

    if not report.get("has_citations"):
        st.caption("No source citations in this response.")

    elif report.get("all_citations_valid"):
        cited = ", ".join(
            f"[S{i}]" for i in report["valid_ids"]
        )
        st.caption(f"Citation IDs validated: {cited}")

    else:
        st.warning(
            f"Invalid citation IDs: "
            f"{report['invalid_ids']}"
        )

    st.caption(
        "Citation validation checks source identifiers, "
        "not factual accuracy."
    )

    metrics = result.get("detected_metrics", [])

    if metrics:
        st.caption(
            "Detected financial metrics: "
            + ", ".join(
                metric.replace("_", " ")
                for metric in metrics
            )
        )

    st.divider()

    st.subheader("Supporting Evidence")

    for i, source in enumerate(
        result["sources"], start=1
    ):

        label = (
            f"[S{i}] {source['company']} | "
            f"FY{source['fiscal_year']} | "
            f"PDF page {source['page']}"
        )

        with st.expander(label):

            st.caption(
                f"Source file: {source['source']}"
            )

            st.caption(
                f"Chunk ID: {source['chunk_id']}"
            )

            st.text(source["text"])

            if source.get("retrieval_method") == "financial_table":
                st.caption(
                    f"Financial table score: "
                    f"{source['financial_score']}"
                )
            elif source.get("retrieval_method") == "page_context":
                st.caption(
                    "Neighboring-page context"
                )

            elif (
                "similarity_score" in source
                and "rerank_score" in source
            ):
                st.caption(
                    f"Similarity: "
                    f"{source['similarity_score']:.4f} | "
                    f"Rerank score: "
                    f"{source['rerank_score']:.4f}"
                )

            else:
                st.caption("Additional supporting evidence")


st.divider()

st.caption(
    "AI-generated financial research based on indexed "
    "annual filings. Verify important figures against "
    "the original source documents."
)
