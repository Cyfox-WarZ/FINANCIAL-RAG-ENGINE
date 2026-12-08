import json
import time
import streamlit as st

from integrations.runtime import build_runtime, execute_query
from integrations.mcp_runtime import execute_tool


st.set_page_config(
    page_title="Financial Intelligence Platform",
    page_icon="??",
    layout="wide"
)


@st.cache_resource
def load_pipeline():
    return build_runtime()


st.title("Financial Intelligence Platform")

st.caption(
    "SEC 10-K Research | Redis Cache Gateway | MCP Tools"
)

try:
    pipeline, gateway, gateway_app = load_pipeline()
except Exception:
    st.error("Service initialization failed. Please retry later.")
    st.stop()


company_options = pipeline.companies

available_years = sorted({
    document["fiscal_year"]
    for document in pipeline.documents
})

with st.sidebar:
    st.header("Financial Intelligence")

    page = st.radio(
        "Navigation",
        [
            "Financial Research",
            "Cache Analytics",
            "MCP Playground"
        ],
        label_visibility="collapsed"
    )

    st.divider()
    st.header("Research Filters")

    selected_tickers = st.multiselect(
        "Companies",
        options=list(company_options.keys()),
        default=["AAPL"],
        max_selections=5,
        format_func=lambda ticker: (
            f"{company_options[ticker]} ({ticker})"
        )
    )

    selected_years = st.multiselect(
        "Fiscal years",
        options=available_years,
        default=[2024],
        max_selections=3
    )

    st.divider()
    st.header("Dataset")

    st.metric("Indexed filings", pipeline.info["total_filings"])
    st.metric("Document chunks", f"{len(pipeline.documents):,}")
    st.metric("Embedding dimensions", pipeline.info["dimension"])

    st.caption(
        "Embedding model: " + pipeline.info["embedding_model"]
    )

    st.divider()
    st.header("Source Code")

    st.markdown(
        "[Financial RAG Engine]"
        "(https://github.com/Cyfox-WarZ/FINANCIAL-RAG-ENGINE)"
    )
    st.markdown(
        "[Redis API Cache]"
        "(https://github.com/Cyfox-WarZ/REDIS-API-CACHE)"
    )
    st.markdown(
        "[Financial MCP Server]"
        "(https://github.com/Cyfox-WarZ/FINANCIAL-MCP-SERVER)"
    )

    st.caption("RAG v2.3.0 | Integrated demonstration")


c1, c2, c3 = st.columns(3)

c1.metric("Companies", len(company_options))
c2.metric("SEC filings", pipeline.info["total_filings"])
c3.metric("Indexed chunks", f"{len(pipeline.documents):,}")

if page == "Financial Research":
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

if page == "MCP Playground":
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

        if not response.get("isError"):
            payload = response.get("structuredContent")

            if not isinstance(payload, dict):
                for item in response.get("content", []):
                    if item.get("type") == "text":
                        try:
                            candidate = json.loads(item["text"])
                            if isinstance(candidate, dict):
                                payload = candidate
                                break
                        except (ValueError, KeyError, TypeError):
                            pass

            if isinstance(payload, dict):
                if "answer" in payload:
                    st.subheader("Financial Answer")
                    st.markdown(payload["answer"].replace("$", r"\$"))
                    st.caption(
                        f"Supporting sources: {payload.get('source_count', 0)}"
                    )

                    for i, source in enumerate(
                        payload.get("sources", []), start=1
                    ):
                        with st.expander(
                            f"[S{i}] {source.get('company', '')} | "
                            f"FY{source.get('fiscal_year', '')} | "
                            f"Page {source.get('page', '')}"
                        ):
                            st.text(source.get("text", ""))

                elif "companies" in payload:
                    st.subheader("Supported Companies")
                    st.dataframe(
                        [
                            {"Ticker": ticker, "Company": name}
                            for ticker, name in payload["companies"].items()
                        ],
                        hide_index=True,
                        use_container_width=True
                    )
                    st.subheader("Available Filings")
                    st.json(payload.get("available_pairs", []))

        with st.expander("Raw MCP protocol response"):
            st.json(response, expanded=False)

if page == "Cache Analytics":
    st.header("Cache Analytics")

    st.caption(
        "Live process-level statistics shared by the research "
        "interface and MCP tools."
    )

    try:
        connected = bool(gateway.redis.ping())
    except Exception:
        connected = False

    if connected:
        st.success("Cloud Redis connected")
    else:
        st.warning("Redis unavailable. Research continues without caching.")

    stats = gateway.stats()

    a, b, c, d = st.columns(4)
    a.metric("Requests", stats["requests"])
    b.metric("Cache hits", stats["hits"])
    c.metric("Cache misses", stats["misses"])
    d.metric("Hit rate", f"{stats['hit_rate']:.1%}")

    st.subheader("Request Distribution")

    if stats["requests"]:
        st.bar_chart({
            "HIT": stats["hits"],
            "MISS": stats["misses"],
            "BYPASS": stats["bypasses"]
        })
    else:
        st.info("Submit a financial query to populate cache statistics.")

    st.subheader("Gateway Reliability")

    st.dataframe(
        [
            {"Metric": "Upstream requests", "Count": stats["upstream_requests"]},
            {"Metric": "Successful stores", "Count": stats["stores"]},
            {"Metric": "Uncacheable responses", "Count": stats["uncacheable"]},
            {"Metric": "Cache bypasses", "Count": stats["bypasses"]},
            {"Metric": "Redis errors", "Count": stats["redis_errors"]},
            {"Metric": "Upstream errors", "Count": stats["upstream_errors"]},
            {"Metric": "Corrupt entries", "Count": stats["corrupt_entries"]}
        ],
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Counters are shared across users of this application process "
        "and reset when the process restarts."
    )

    st.subheader("Cache Architecture")

    st.code(
        "Research / MCP Client\n"
        "        |\n"
        "  Redis Cache Gateway\n"
        "     /          \\\n"
        "   HIT          MISS\n"
        " Upstash      RAG API\n"
        "                |\n"
        "      Retrieval / Generation",
        language="text"
    )

    st.caption(
        "Only eligible responses are cached. Cache eligibility "
        "does not establish complete factual accuracy."
    )


st.divider()

st.caption(
    "Research demonstration using indexed SEC annual filings. "
    "Verify important figures against the original documents. "
    "Not investment advice."
)
