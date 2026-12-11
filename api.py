import logging
from functools import lru_cache
from threading import Lock

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag.pipeline import RAGPipeline


logger = logging.getLogger(__name__)

app = FastAPI(
    title="Financial RAG Engine",
    description="Multi-company SEC filing research API",
    version="2.3.0"
)

pipeline_lock = Lock()
query_lock = Lock()


@lru_cache(maxsize=1)
def get_pipeline():
    return RAGPipeline()


def load_pipeline():
    with pipeline_lock:
        return get_pipeline()


class QueryRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000
    )

    tickers: list[str] = Field(
        min_length=1,
        max_length=5
    )

    years: list[int] = Field(
        min_length=1,
        max_length=3
    )


@app.get("/health")
def health():

    return {
        "status": "ok",
        "version": "2.3.0"
    }


@app.get("/metadata")
def metadata():

    try:
        pipeline = load_pipeline()

        return {
            "companies": pipeline.companies,
            "available_pairs": [
                {
                    "ticker": ticker,
                    "fiscal_year": year
                }
                for ticker, year
                in sorted(pipeline.available_pairs)
            ]
        }

    except Exception:
        logger.exception("Metadata loading failed")

        raise HTTPException(
            status_code=503,
            detail="Pipeline unavailable."
        )


@app.post("/query")
def query(request: QueryRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question cannot be blank."
        )

    tickers = list(dict.fromkeys(
        ticker.strip().upper()
        for ticker in request.tickers
    ))

    years = list(dict.fromkeys(request.years))

    try:
        pipeline = load_pipeline()

    except Exception:
        logger.exception("Pipeline initialization failed")

        raise HTTPException(
            status_code=503,
            detail="Pipeline unavailable."
        )

    invalid_pairs = [
        f"{ticker} FY{year}"
        for ticker in tickers
        for year in years
        if (ticker, year) not in pipeline.available_pairs
    ]

    if invalid_pairs:

        raise HTTPException(
            status_code=422,
            detail={
                "message": "Unsupported company-year selection.",
                "invalid_pairs": invalid_pairs
            }
        )

    try:
        with query_lock:
            result = pipeline.ask(
                question,
                tickers,
                years
            )

        return result

    except Exception:
        logger.exception("Financial query failed")

        raise HTTPException(
            status_code=503,
            detail="Unable to complete the financial query."
        )
