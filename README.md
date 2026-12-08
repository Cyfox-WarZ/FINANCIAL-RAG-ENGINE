# Financial RAG Engine - V2.3.0

[![Live Demo](https://img.shields.io/badge/Streamlit-Live_Demo-FF4B4B?logo=streamlit&logoColor=white)](https://financial-rag-engine-u8pxfc6k7dcqjjshxkjgwp.streamlit.app/)

**[Launch the interactive financial research application](https://financial-rag-engine-u8pxfc6k7dcqjjshxkjgwp.streamlit.app/)**

A domain-specific Retrieval-Augmented Generation (RAG)
system for researching and comparing financial information
across SEC Form 10-K filings.

The engine combines semantic retrieval, lexical search,
cross-encoder reranking, financial table-aware retrieval
and cross-page context expansion to generate answers with
page-level source citations.

## Project Highlights

- 5 companies across 3 fiscal years
- 15 SEC filings covering 3,728 PDF pages
- 10,668 indexed text chunks
- 384-dimensional normalized embeddings
- Persistent FAISS vector index
- Streamlit research interface
- FastAPI REST backend
- 220 automated tests passed with the local index available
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

The V2.1 benchmark contains 50 financial questions covering
revenue, net income, gross profit, operating income,
operating cash flow and total assets.

| Retrieval Method | Numerical Hit@5 | MRR@5 | Mean Latency |
|---|---:|---:|---:|
| Dense retrieval + reranking | 46% | 0.342 | 0.392 s |
| Hybrid retrieval + reranking | 48% | 0.334 | 0.759 s |
| Financial table-aware retrieval | 100% | 0.900 | 0.765 s |

Financial table-aware retrieval improved numerical Hit@5
by 52 percentage points over hybrid retrieval on this
benchmark.

### End-to-End Evaluation

Final V2.1 release-candidate results:

| Evaluation Split | Automated Passes | Mean Latency |
|---|---:|---:|
| Development | 17/17 | 2.38 s |
| Additional evaluation | 13/13 | 3.23 s |
| Expanded evaluation | 20/20 | 2.26 s |
| Overall | 50/50 | 2.55 s |

- Zero terminal API errors.
- Successful recovery from transient API failures.
- All required numerical operands checked for calculated metrics.
- Citation identifiers validated against retrieved evidence.

### Reliability and Qualitative Testing

Eight targeted questions tested unsupported requests,
false premises, prompt injection and financial reasoning.

Two initial reasoning issues involving arithmetic and
false precision were addressed through stronger generation
instructions and targeted retests.

Citation validation supports individual identifiers,
grouped citations and citation ranges.

### Evaluation Limitations

- Numerical matching does not establish semantic correctness.
- The benchmark includes development questions and is not
  an independent external evaluation.
- Reference values have been checked for numerical presence;
  complete semantic verification remains unfinished.
- Citation validation checks identifiers, not factual entailment.
- LLM-generated arithmetic is not independently verified
  by a deterministic calculation engine.
- Calculations using rounded financial disclosures are estimates.
- Retrieval benchmarks use a five-result evidence budget,
  while the application may retrieve additional context.
- Latency depends on hardware, API availability and caching.
- Results do not guarantee hallucination-free operation.

Historical benchmark results and evaluation scripts are
retained in the evaluation directory.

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

The V2 dataset PDFs and generated FAISS index are not
included in the repository.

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

Build the persistent index:

```bash
python build_index.py
```

## Run the Streamlit Application

```bash
python -m streamlit run app_v2.py
```

Select the companies and fiscal years, enter a financial
research question and inspect the supporting evidence.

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

Run the automated test suite:

```bash
python -m pytest tests -v
```

| Test Category | Tests |
|---|---:|
| Core functionality | 11 |
| API endpoints | 11 |
| Context expansion | 7 |
| Generator reliability | 8 |
| Query enrichment | 5 |
| Financial retrieval improvements | 20 |
| Citation validation | 10 |
| Total | 72 |

API and generator tests use mocked dependencies and
do not require live Gemini requests.

## Reproduce the Evaluation

After building the index:

```bash
python -m evaluation.verify_references
python -m evaluation.benchmark_retrieval
python -m evaluation.benchmark_answers
```

The generation benchmark requires a configured Gemini
API key and may consume API quota.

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
+-- storage/ (generated locally)
```

## Current Limitations and Future Work

- Limited to the indexed companies and fiscal years.
- Financial table retrieval uses heuristic scoring.
- Context expansion can introduce irrelevant evidence.
- API performance depends on external model availability.
- The local API does not implement authentication or
  production-grade concurrency.
- Future work includes Redis-backed caching and MCP
  integration.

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
