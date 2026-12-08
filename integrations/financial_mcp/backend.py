"""HTTP adapter for the Financial RAG API or its Redis gateway."""
import os
import json
import httpx
from pydantic import BaseModel, Field, field_validator

class FinancialQuery(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    tickers: list[str] = Field(min_length=1, max_length=5)
    years: list[int] = Field(min_length=1, max_length=3)

    @field_validator('question')
    @classmethod
    def clean_question(cls, value):
        value = value.strip()
        if not value: raise ValueError('Question cannot be blank')
        return value

    @field_validator('tickers')
    @classmethod
    def clean_tickers(cls, value):
        value = list(dict.fromkeys(t.strip().upper() for t in value))
        if not all(value): raise ValueError('Ticker cannot be blank')
        return value

    @field_validator('years')
    @classmethod
    def clean_years(cls, value):
        return list(dict.fromkeys(value))

class BackendError(RuntimeError):
    pass

MAX_RESPONSE_BYTES = 100 * 1024


def enforce_response_limit(result):
    size = len(
        json.dumps(result, ensure_ascii=False).encode("utf-8")
    )

    if size > MAX_RESPONSE_BYTES:
        raise BackendError(
            "Financial response exceeds the MCP size limit. "
            "Query fewer companies or fiscal years."
        )

    return result


class FinancialBackend:
    def __init__(self, client):
        self.client = client

    async def request(self, method, path, **kwargs):
        try:
            response = await self.client.request(method, path, **kwargs)
        except httpx.TimeoutException:
            raise BackendError('Financial backend timed out; retry later.') from None
        except httpx.RequestError:
            raise BackendError('Financial backend unavailable; check local service.') from None
        if response.status_code == 422:
            raise BackendError('Unsupported company or fiscal year; call list_filings first.')
        if not response.is_success:
            raise BackendError('Financial backend failed to complete the request.')
        try:
            result = response.json()
        except ValueError:
            raise BackendError('Financial backend returned invalid JSON.') from None
        if not isinstance(result, dict):
            raise BackendError('Unexpected financial backend response.')
        return result

    async def list_filings(self):
        result = await self.request('GET', '/metadata')
        if not isinstance(result.get('companies'), dict) or not isinstance(result.get('available_pairs'), list):
            raise BackendError('Unexpected filing metadata.')
        return result

    async def financial_query(self, question, tickers, years):
        query = FinancialQuery(question=question, tickers=tickers, years=years)
        result = await self.request('POST', '/query', json=query.model_dump())
        if (not isinstance(result.get('answer'), str)
            or result.get('question') != query.question
            or not isinstance(result.get('sources'), list)
            or type(result.get('source_count')) is not int
            or result['source_count'] != len(result['sources'])
            or not isinstance(result.get('citation_report'), dict)
            or not isinstance(result.get('missing'), list)
            or not isinstance(result.get('detected_metrics'), list)):
            raise BackendError('Unexpected financial query response.')
        return enforce_response_limit(result)


def open_backend():
    return httpx.AsyncClient(base_url=os.getenv('FINANCIAL_API_URL', 'http://127.0.0.1:8001'), timeout=httpx.Timeout(float(os.getenv('FINANCIAL_API_TIMEOUT', '150')), connect=3), trust_env=False)
