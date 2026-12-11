# Financial RAG Engine - V2.3.0

[![Live Demo](https://img.shields.io/badge/Streamlit-Live_Demo-FF4B4B?logo=streamlit&logoColor=white)](https://financial-rag-engine-u8pxfc6k7dcqjjshxkjgwp.streamlit.app/)

**[Launch the interactive financial research application](https://financial-rag-engine-u8pxfc6k7dcqjjshxkjgwp.streamlit.app/)**

Try the live demo : https://financial-rag-engine-u8pxfc6k7dcqjjshxkjgwp.streamlit.app/

A domain-specific Retrieval-Augmented Generation (RAG)
system for researching and comparing financial information
across SEC Form 10-K filings.

The engine combines semantic retrieval, lexical search,
cross-encoder reranking, financial table-aware retrieval
and cross-page context expansion to generate answers with
page-level source citations. Supported exact statement metrics can also
be calculated or read directly from reconstructed cited statements.

## Project Highlights

- 5 companies across 3 fiscal years
- 15 SEC filings covering 3,728 PDF pages
- 10,668 indexed text chunks
- 384-dimensional normalized embeddings
- Persistent FAISS vector index
- Streamlit research interface
- FastAPI REST backend
- Integrated Redis gateway and in-process MCP playground
- 266 automated tests passed on the review branch with the prebuilt index
- Reproducible evaluation scripts

## Supported Companies

| Company | Ticker | Fiscal Years |
|---|---|---|
| Apple | AAPL | 2023-2025 |
| Alphabet | GOOGL | 2023-2025 |
| Microsoft | MSFT | 2023-2025 |
| NVIDIA | NVDA | 2023-2025 |
| Meta | META | 2023-2025 |

Fiscal years follow each company's reporting calendar.

## Architecture

```mermaid
flowchart TD
    A[SEC 10-K PDFs] --> B[PyMuPDF Extraction]
    B --> C[Page-Aware Chunking]
    C --> D[BGE Embeddings]
    D --> E[Persistent FAISS Index]
    C --> F[Document Metadata]

    G[User Question] --> H[Company and Year Filtering]
    H --> I[Dense Retrieval]
    H --> J[BM25 Retrieval]
    H --> K[Financial Table Retrieval]

    E --> I
    F --> J
    F --> K

    I --> L[Reciprocal Rank Fusion]
    J --> L
    L --> M[Cross-Encoder Reranking]
    M --> N[Evidence Selection]
    K --> N
    N --> O[Cross-Page Context Expansion]
    O --> P[Gemini Generation]
    P --> Q[Citation Validation]
    Q --> R[Answer and Supporting Evidence]
```

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| PDF extraction | PyMuPDF |
| Chunking | LangChain Text Splitters |
| Embeddings | BAAI/bge-small-en-v1.5 |
| Vector search | FAISS IndexFlatIP |
| Lexical search | BM25 |
| Rank fusion | Reciprocal Rank Fusion |
| Reranking | MS-MARCO MiniLM Cross-Encoder |
| Generation | Google Gemini |
| Frontend | Streamlit |
| Backend | FastAPI and Uvicorn |
| Testing | Pytest and HTTPX |

## Engineering Challenges

### Financial Table Retrieval

Semantic similarity alone can fail to retrieve numerical
financial statements, even when the correct values exist
in the indexed documents.

The engine includes a financial table scoring mechanism
that identifies metric-specific rows, numerical patterns,
units and financial statement terminology.

### Cross-Page Context

Financial tables may span multiple PDF pages, separating
column headings and units from numerical values.

The context expansion module retrieves neighboring
evidence and groups consecutive pages in document order,
while preserving original source metadata.

### API Reliability

The generation layer implements bounded retries for
transient API errors and rate limits, together with a
fallback model.

### Source Traceability

Retrieved evidence retains company, fiscal year, PDF
filename, page number and chunk identifier.

Generated citation identifiers are checked against the
available evidence.

## Evaluation

The evaluation uses 50 internal questions across development (17), additional
evaluation (13), and expanded evaluation (20). The corpus fingerprint,
model configuration, sample counts, per-split metrics, and case-level results
are recorded in the [2026-12-11 report](evaluation/review_2026-12-11/metrics.json).
All three splits are internal project data.

| Retrieval method | Hit@5 | MRR@5 |
|---|---:|---:|
| Dense and reranking | 23/50 | 0.342 |
| Hybrid and reranking | 24/50 | 0.334 |
| Financial table-aware | 50/50 | 0.930 |

[Rank and timing per question](evaluation/review_2026-12-11/retrieval.csv)

The mixed and pure reranking modes use the same five-chunk budget. The older
financial ablation scored only the final answer number and used direct
metric table candidates. Its two misses were derived gross-profit questions.
The aligned benchmark retrieves and scores the required operands, matching
the table-aware retrieval definition. It records `legacy_rank` from the
original definition on the same run for comparison. Financial mixed and
financial pure each reach 50/50 on the aligned definition and 48/50 on the
legacy definition. Hybrid mixed reaches 24/50 and hybrid pure reaches 23/50.
[Aligned and legacy reranking ranks](evaluation/review_2026-12-11/reranking.csv)

The [V2.1 release-candidate result](evaluation/end_to_end_v21_expanded.json)
from 2026-12-03 was 50/50, with a 2.55-second mean and zero terminal API
errors under the then-current pipeline. A later run at deployment commit
`c2813ff` plus two local edits passed 16/50. All 34 rejected answers had the
required values or operands somewhere in the cited excerpts. The earlier
report captured the final rejection text, so many original claim and
citation combinations could not be reconstructed.

The initial 2026-12-11 review passed **48/50** with zero API errors.
Microsoft's FY2024 total assets and operating cash flow were withheld
because the retrieved amounts lacked their units and fiscal-year columns.
See the initial [candidates and rejection flags](evaluation/review_2026-12-11/answers.json).

The statement-reconstruction follow-up verifies the same filing, a
recognized statement header and scale, consecutive source fragments, and
the matching subtotal row. The fresh 50-question run at `5b4addb` passed
**50/50** with zero API errors. An earlier follow-up attempt passed 49/50
and recorded a transport error on the Apple FY2024 assets case. The final
results come from one complete run with the same questions, model
configuration, and index. Both exact Microsoft queries now cite the title,
units, fiscal period, and amount. The reader can inspect the intervening
fragments as supporting evidence. Conflicting titles, units, or values and
gaps in the source leave the claim unverified.
[Follow-up metrics](evaluation/review_2026-12-11_statement_totals/metrics.json) ·
[Full run](evaluation/review_2026-12-11_statement_totals/answers.json)

On the same index and Windows process, the statement catalog build median
increased from 50.95 ms to 131.65 ms across nine warm runs per revision.
The two in-process lookups each had a median below 0.7 ms across 15
repetitions, with the pipeline already loaded.

The current check verifies the expected number, cited operands, citation
identifiers and guard result. Semantic support for each claim requires
further verification.

Citation grounding checks identified company, metric, period, scale, and sign
where the statement layout supplies those details. It can use bounded
preceding context to interpret a cited row. Complex comparisons and
unsupported table layouts can still be rejected. The causal check applies
to recognized attribution wording and driver labels and requires an explicit
cited explanation. It does not detect every possible paraphrase or validate
all narrative claims.
[Small live prompt comparison](evaluation/review_2026-12-11/prompt_comparison.json)

In the NVIDIA comparison, all three prompt variants reported 217%.
The earlier variants' answers failed the review guard. The final variant
cited the 217% rate and withheld an explanation because the retrieved
passages did not connect the growth to a cause. The filing separately
contains explicit demand commentary, which this run did not retrieve.

## Installation

Clone the repository:

```bash
git clone https://github.com/Cyfox-WarZ/FINANCIAL-RAG-ENGINE.git
cd FINANCIAL-RAG-ENGINE
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The development environment uses Python 3.14.

Copy `.env.example` to `.env` and configure a valid
Gemini API key:

```env
GEMINI_API_KEY=your_api_key_here
```

Model availability and API quotas depend on the
configured Gemini account.

## Dataset Setup

The review branch includes the prebuilt index under [storage/](storage).
It contains 10,668 chunks at 384 embedding dimensions from 15 Form 10-K
filings. Use this index to reproduce the reported results. The raw source
PDFs are excluded from Git.

Obtain the relevant Form 10-K filings from company
investor relations websites or SEC EDGAR:

https://www.sec.gov/edgar/search/

The expected directory structure and filenames are
specified in:

- `data/manifest.json`
- `data/dataset_inventory.json`

The inventory includes page counts, file sizes and
SHA-256 fingerprints of the benchmarked PDFs.

Place the filings under `data/` according to the manifest.
If using alternative PDF versions, update the manifest.

Different PDF versions may produce different page
numbers, chunks and benchmark results.

Run `python build_index.py` only when intentionally building a new index
from the source PDFs. Benchmark comparisons use the fingerprinted existing
index and do not require rebuilding it.

## Run the Streamlit Application

```bash
python -m streamlit run app_v2.py
```

Select the companies and fiscal years, enter a financial
research question and inspect the supporting evidence. The MCP Playground
uses a real MCP session in the Streamlit process. For local research without
Redis, Streamlit can start without a secrets file and the gateway reports
`BYPASS`. With a configured Streamlit `REDIS_URL` using TLS, Cache Analytics
shows the embedded gateway's Redis status. Its optional `CACHE_TTL` defaults
to 3600 seconds.

The hosted URL returned HTTP 200 during review. The last verified deployment
branch tip was `c2813ff`. The review branch was evaluated locally. The hosted
UI, actual deployed SHA, and cloud Redis were not independently verified.

Example questions:

- Compare Apple and NVIDIA revenue in fiscal year 2024.
- What was Microsoft's net income in fiscal year 2023?
- Calculate NVIDIA's gross profit margin in FY2025.
- Compare revenue growth across the supported companies.

## Run the REST API

```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Interactive API documentation:

http://127.0.0.1:8000/docs

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | API liveness |
| GET | /metadata | Available companies and fiscal years |
| POST | /query | Financial research query |

Example request body for POST /query:

```json
{
  "question": "Compare Apple and NVIDIA annual revenue.",
  "tickers": ["AAPL", "NVDA"],
  "years": [2024]
}
```

The response includes the generated answer, retrieved
sources, source count, detected financial metrics and
citation validation report.

The backend validates requests and company-year
selections, reuses a lazily initialized pipeline and
serializes query execution.

## Testing

Install development dependencies:

```bash
pip install -r requirements-dev.txt
```

Run the full RAG suite with the existing index:

```powershell
.\venv\Scripts\python.exe -m pytest tests -q
```

The follow-up passed 266 tests with 13 LangSmith deprecation warnings.
Local Streamlit Research and MCP Playground, standalone FastAPI, the
standalone Redis gateway, and stdio MCP returned the same Apple FY2024
revenue and four sources. Unavailable scope and upstream failure were
checked in the local stack.
[Redis API Cache](https://github.com/Cyfox-WarZ/REDIS-API-CACHE) ·
[Financial MCP Server](https://github.com/Cyfox-WarZ/FINANCIAL-MCP-SERVER)

## Reproduce the Evaluation

Use the existing FAISS artifacts and the repository virtual environment.

```powershell
.\venv\Scripts\python.exe -m evaluation.verify_references
.\venv\Scripts\python.exe -m evaluation.benchmark_retrieval
.\venv\Scripts\python.exe -m evaluation.benchmark_reranking
.\venv\Scripts\python.exe -m evaluation.benchmark_answers --capture-candidates
.\venv\Scripts\python.exe -m evaluation.compare_generation
```

Each run creates a fresh output under `evaluation/local_runs/`. An explicit
`--output` can select another new path. The two generation commands use
the configured Gemini key. The prompt comparison uses the `c2813ff` Git
history, so a shallow clone may need the referenced commit. Initialization
and between-question sleeps are excluded from the reported per-case
latencies. The generated answer path includes remote model time.
Use `--output` to save a new comparison run, and retain the same question
file and index fingerprints listed in the follow-up metrics.

## Repository Structure

```text
financial-rag/
|-- api.py
|-- app.py
|-- app_v2.py
|-- build_index.py
|-- config.py
|-- requirements.txt
|-- requirements-dev.txt
|-- data/
|   |-- manifest.json
|   +-- dataset_inventory.json
|-- rag/
|   |-- ingestion.py
|   |-- embeddings.py
|   |-- vector_store.py
|   |-- retriever.py
|   |-- retriever_baseline.py
|   |-- financial_tables.py
|   |-- context.py
|   |-- generator.py
|   |-- validation.py
|   |-- query.py
|   |-- pipeline.py
|   +-- pipeline_baseline.py
|-- evaluation/
|-- tests/
+-- storage/ (prebuilt files on the deployment and review branches)
```

## Current Limitations and Future Work

- Limited to the indexed companies and fiscal years.
- Financial table retrieval uses heuristic scoring.
- Context expansion can introduce irrelevant evidence.
- API performance depends on external model availability.
- The local API does not implement authentication or
  production-grade concurrency.
- The Redis cache and MCP tools support the local integration. The demo uses
  an embedded gateway and MCP session.

## Version History

- V1: Single-filing semantic RAG with cross-encoder
  reranking and Streamlit.
- V2: Multi-company retrieval, hybrid search, financial
  table retrieval, persistent indexing, context expansion,
  REST API, automated testing and evaluation.

- V2.1: Expanded financial metric retrieval, shared query
  enrichment, reranking ablation, faster model failover,
  improved citation validation, 50-question evaluation
  and 72 automated tests.

This project is intended for financial document research
and educational purposes.

## v2.2.0 - Reliability Upgrade

- Deterministic financial statement extraction across all 15 indexed SEC filings.
- Python-based revenue, cost of revenue, gross profit and gross margin calculations.
- Scoped natural-language routing for supported financial metrics.
- Numeric grounding checks and rejection of unsupported numerical claims.
- Improved Gemini fallback, bounded generation context and temperature configuration.
- 187 passing automated tests, up from 73.
- Six natural-language financial smoke checks passed, with a median warm in-process latency of 8.69 ms.

### Limitations

Deterministic routing supports a restricted set of financial questions.
Numeric grounding is not full semantic verification.
Citations may cover entire financial statements.
The latency measurement excludes initialization and HTTP overhead.
The internal benchmark is not an independent held-out accuracy evaluation.

## v2.3.0 - Correctness improvements

- Metric and fiscal-year-aware numerical grounding.
- Deterministic values checked against reconstructed evidence.
- Improved financial context, rounding and date handling.
- Expanded natural-language metric routing.
- Balanced evidence allocation across company-year pairs.
- Improved citation and rejection reporting.
- Missing-index handling for integration tests.
- 220 tests passed with the local index available.

### Limitations

Numerical grounding is not comprehensive semantic verification.
Complex claims, company attribution and growth calculations
require further validation. Internal retrieval benchmarks do
not establish general accuracy. Production authentication
and automated dataset acquisition remain outside this release.

### Review branch, 2026-12-11

The review extends statement routing for annual net income and operating
income, carries split statement context into validation, checks explicit
causal explanations, and verifies local startup without Redis secrets.
The follow-up adds exact balance-sheet and operating cash-flow totals for
verified fragmented statement layouts.
Version numbers and the deployment branch were preserved.
