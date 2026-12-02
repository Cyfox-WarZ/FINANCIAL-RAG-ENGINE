# Financial RAG Engine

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
- 35 passing automated tests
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

The retrieval benchmark contains 30 numerical questions
covering annual revenue and net income.

| Retrieval Method | Numerical Hit@5 | MRR@5 |
|---|---:|---:|
| Dense retrieval + reranking | 70% | 0.574 |
| Hybrid retrieval + reranking | 70% | 0.576 |
| Financial table-aware retrieval | 100% | 0.944 |

Mean retrieval latency across two benchmark runs:

| Method | Latency |
|---|---:|
| Dense baseline | 0.385 s |
| Hybrid retrieval | 0.761 s |
| Financial table-aware retrieval | 0.781 s |

The financial table-aware approach improved numerical
Hit@5 by 30 percentage points over the dense baseline.

### End-to-End Evaluation

The initial generation benchmark achieved:

- Automated passes: 28/30 (93.3%)
- Generated responses: 29/30
- API failures: 1
- Mean recorded latency: approximately 3.45 seconds

Two unsuccessful cases were investigated:

1. Missing interpretation of financial table headings
   split across PDF pages.
2. API rate-limit and fallback failure.

Both questions subsequently returned correct numerical
answers in targeted retests after reliability and context
handling improvements.

The original benchmark results are preserved.

### Evaluation Limitations

- Numerical retrieval success measures expected-value
  presence, not complete semantic relevance.
- The benchmark contains development questions.
- The additional evaluation subset is not an independent
  external benchmark.
- Citation validation checks reference identifiers, not
  complete factual entailment.
- The original benchmarks predate the final context
  expansion and retry implementation.
- A complete post-fix generation benchmark has not yet
  been performed.
- Qualitative financial research accuracy has not been
  comprehensively evaluated.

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
| Generator reliability | 6 |
| Total | 35 |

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

This project is intended for financial document research
and educational purposes.
