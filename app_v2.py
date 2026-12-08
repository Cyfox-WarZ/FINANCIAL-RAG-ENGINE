import time
from integrations.mcp_runtime import execute_tool
import streamlit as st

from integrations.runtime import build_runtime, execute_query


st.set_page_config(
    page_title="Financial RAG Engine V2.3.0",
    page_icon="📊",
    layout="wide"
)


@st.cache_resource
def load_pipeline():
    return build_runtime()


st.title("Financial RAG Engine V2.3.0")

st.caption(
    "AI-powered financial research across "
    "15 annual filings from five technology companies."
)


try:
    pipeline, gateway, gateway_app = load_pipeline()

except Exception as error:
    st.error("Service initialization failed. Check deployment logs.")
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
        default=["AAPL"],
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

    st.header("Redis Cache")

    if st.button("Reconnect Redis"):
        load_pipeline.clear()
        st.rerun()


    try:
        st.caption("Connected" if gateway.redis.ping() else "Unavailable")
    except Exception:
        st.caption("Unavailable - queries bypass cache")

    with st.expander("Redis diagnostics"):
        try:
            url = st.secrets.get("REDIS_URL", "")
            st.write("Secret present:", bool(url))
            st.write("TLS URL:", url.startswith("rediss://"))

            if hasattr(gateway.redis, "reason"):
                st.write("Initialization error:", gateway.redis.reason)
            else:
                try:
                    st.write("Redis ping:", gateway.redis.ping())
                except Exception as exc:
                    st.write("Connection error:", type(exc).__name__)
        except Exception as exc:
            st.write("Configuration error:", type(exc).__name__)

    stats = gateway.stats()
    st.metric("Cache hits", stats["hits"])
    st.metric("Cache misses", stats["misses"])
    st.metric("Hit rate", f"{stats['hit_rate']:.1%}")
    st.caption("Statistics since service startup")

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
        max_chars=2000,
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

                result, cache_status = execute_query(
                    gateway,
                    question,
                    selected_tickers,
                    selected_years
                )

                elapsed = time.perf_counter() - start

                st.session_state["research_result"] = result
                st.session_state["query_latency"] = elapsed
                st.session_state["cache_status"] = cache_status

        except Exception as error:

            st.session_state.pop("research_result", None)
            st.session_state.pop("query_latency", None)

            st.error("Research failed. Please retry or check your selected scope.")


if "research_result" in st.session_state:

    result = st.session_state["research_result"]

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    col4.metric("Cache status", st.session_state.get("cache_status", "N/A"))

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


st.divider()
st.header("MCP Tool Playground")

st.caption(
    "Execute real MCP protocol calls through an in-memory "
    "client/server session connected to the Redis gateway."
)

tool_name = st.selectbox(
    "MCP tool",
    ["list_filings", "financial_query"]
)

arguments = {}

if tool_name == "financial_query":
    mcp_question = st.text_input(
        "Financial question",
        value="What was Apple's total revenue in fiscal year 2024?",
        max_chars=2000,
        key="mcp_question"
    )

    arguments = {
        "question": mcp_question,
        "tickers": selected_tickers,
        "years": selected_years
    }

    st.caption("Uses the company and year filters in the sidebar.")

if st.button("Execute MCP tool"):
    try:
        with st.spinner("Executing MCP protocol request..."):
            start = time.perf_counter()

            output = execute_tool(
                gateway_app,
                tool_name,
                arguments
            )

            st.session_state["mcp_output"] = output
            st.session_state["mcp_latency"] = (
                time.perf_counter() - start
            )

    except Exception:
        st.session_state.pop("mcp_output", None)
        st.error("MCP execution failed. Check scope or retry.")

if "mcp_output" in st.session_state:
    output = st.session_state["mcp_output"]
    response = output["response"]

    st.metric(
        "MCP execution latency",
        f"{st.session_state['mcp_latency']:.3f}s"
    )

    st.caption(
        "Discovered tools: "
        + ", ".join(output["discovered_tools"])
    )

    if response.get("isError"):
        st.warning("MCP tool returned an error.")
    else:
        st.success("MCP protocol execution successful.")

    st.json(response, expanded=False)
