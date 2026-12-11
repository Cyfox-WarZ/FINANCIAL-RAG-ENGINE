"""Local cache-aside HTTP gateway for the Financial RAG API."""
import hashlib
import json
import logging
import os
from collections import Counter
from contextlib import asynccontextmanager, contextmanager
from threading import Lock

import httpx
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field, field_validator

log = logging.getLogger(__name__)

class Query(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    tickers: list[str] = Field(min_length=1, max_length=5)
    years: list[int] = Field(min_length=1, max_length=3)

    @field_validator('question')
    @classmethod
    def clean_question(cls, value):
        value = value.strip()
        if not value:
            raise ValueError('Question cannot be blank')
        return value

    @field_validator('tickers')
    @classmethod
    def clean_tickers(cls, value):
        value = list(dict.fromkeys(t.strip().upper() for t in value))
        if not all(value):
            raise ValueError('Ticker cannot be blank')
        return value

    @field_validator('years')
    @classmethod
    def clean_years(cls, value):
        return list(dict.fromkeys(value))


def cache_key(query, version):
    # Preserve selection order and question case: upstream uses both in prompts.
    payload = json.dumps(query.model_dump(), sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    digest = hashlib.sha256(payload.encode()).hexdigest()
    namespace = hashlib.sha256(version.encode()).hexdigest()
    return f'financial-rag:cache:v1:{namespace}:{digest}'


def valid_result(result):
    return (isinstance(result, dict)
            and isinstance(result.get('answer'), str) and bool(result['answer'].strip())
            and isinstance(result.get('question'), str)
            and isinstance(result.get('sources'), list)
            and type(result.get('source_count')) is int
            and result['source_count'] == len(result['sources'])
            and isinstance(result.get('missing'), list)
            and isinstance(result.get('detected_metrics'), list)
            and isinstance(result.get('citation_report'), dict))


def cacheable(result):
    if not valid_result(result):
        return False
    report = result['citation_report']
    return (not result['missing'] and result['source_count'] > 0
            and report.get('has_citations') is True
            and report.get('all_citations_valid') is True
            and report.get('numeric_grounding_passed') is True
            and report.get('answer_rejected') is False)


class Gateway:
    def __init__(self, redis, upstream, version, ttl=3600):
        if ttl <= 0 or not version.strip():
            raise ValueError('Positive TTL and cache version required')
        self.redis, self.upstream, self.version, self.ttl = redis, upstream, version, ttl
        self.counts = Counter()
        self.lock = Lock()
        self.key_locks = {}
        self.key_locks_guard = Lock()

    def bump(self, key):
        with self.lock:
            self.counts[key] += 1

    def stats(self):
        with self.lock:
            stats = {k: self.counts[k] for k in ('hits', 'misses', 'bypasses', 'redis_errors', 'upstream_requests', 'upstream_errors', 'stores', 'uncacheable', 'corrupt_entries')}
        total = stats['hits'] + stats['misses'] + stats['bypasses']
        return {**stats, 'requests': total, 'hit_rate': stats['hits'] / total if total else 0.0, 'scope': 'this gateway process since startup'}

    def request(self, method, path, **kwargs):
        try:
            response = self.upstream.request(method, path, **kwargs)
        except httpx.TimeoutException:
            raise HTTPException(504, 'RAG upstream timed out') from None
        except httpx.RequestError:
            raise HTTPException(503, 'RAG upstream unavailable') from None
        if response.status_code == 422:
            raise HTTPException(422, 'Unsupported or invalid financial query')
        if not response.is_success:
            raise HTTPException(502, 'RAG upstream returned an error')
        try:
            data = response.json()
        except ValueError:
            raise HTTPException(502, 'Invalid upstream JSON') from None
        if not isinstance(data, dict):
            raise HTTPException(502, 'Invalid upstream response')
        return data

    @contextmanager
    def single_flight(self, key):
        with self.key_locks_guard:
            entry = self.key_locks.setdefault(key, [Lock(), 0])
            entry[1] += 1

        try:
            with entry[0]:
                yield
        finally:
            with self.key_locks_guard:
                entry[1] -= 1
                if entry[1] == 0:
                    del self.key_locks[key]

    def query(self, query):
        key = cache_key(query, self.version)
        with self.single_flight(key):
            return self._query(query)

    def _query(self, query):
        key = cache_key(query, self.version)
        status = 'MISS'
        try:
            raw = self.redis.get(key)
            if raw is not None:
                try:
                    cached = json.loads(raw)
                except (ValueError, UnicodeError, TypeError):
                    cached = None
                    self.bump('corrupt_entries')
                if cacheable(cached) and cached['question'] == query.question:
                    self.bump('hits')
                    return cached, 'HIT'
        except Exception as exc:
            # Cache is optional; avoid exposing connection details or credentials.
            log.warning('Cache read failed: %s', type(exc).__name__)
            self.bump('redis_errors')
            status = 'BYPASS'
        self.bump('bypasses' if status == 'BYPASS' else 'misses')
        self.bump('upstream_requests')
        try:
            result = self.request('POST', '/query', json=query.model_dump())
            if not valid_result(result) or result['question'] != query.question:
                raise HTTPException(502, 'Unexpected RAG response schema')
        except HTTPException:
            self.bump('upstream_errors')
            raise
        if not cacheable(result):
            self.bump('uncacheable')
        elif status != 'BYPASS':
            try:
                self.redis.set(key, json.dumps(result, ensure_ascii=False), ex=self.ttl)
                self.bump('stores')
            except Exception as exc:
                log.warning('Cache write failed: %s', type(exc).__name__)
                self.bump('redis_errors')
        return result, status


def create_app(gateway=None):
    @asynccontextmanager
    async def lifespan(app):
        if gateway is not None:
            app.state.gateway = gateway
            yield
            return
        import redis
        version = os.environ.get('RAG_CACHE_VERSION', '')
        if not version.strip():
            raise RuntimeError('Set RAG_CACHE_VERSION or use start.ps1')
        cache = redis.Redis.from_url(os.getenv('REDIS_URL', 'redis://127.0.0.1:6379/0'), socket_connect_timeout=0.5, socket_timeout=0.5, retry_on_timeout=False)
        upstream = httpx.Client(base_url=os.getenv('RAG_API_URL', 'http://127.0.0.1:8000'), timeout=httpx.Timeout(float(os.getenv('UPSTREAM_TIMEOUT', '120')), connect=3.0), trust_env=False)
        try:
            app.state.gateway = Gateway(cache, upstream, version, int(os.getenv('CACHE_TTL', '3600')))
            yield
        finally:
            upstream.close()
            cache.close()

    app = FastAPI(title='Redis API Cache', version='1.0.0', lifespan=lifespan)

    @app.get('/health')
    def health():
        try:
            redis_ok = bool(app.state.gateway.redis.ping())
        except Exception:
            redis_ok = False
        return {'status': 'ok', 'redis': 'up' if redis_ok else 'down'}

    @app.get('/metadata')
    def metadata():
        return app.state.gateway.request('GET', '/metadata')

    @app.get('/stats')
    def stats():
        return app.state.gateway.stats()

    @app.post('/query')
    def query(request: Query, response: Response):
        result, status = app.state.gateway.query(request)
        response.headers['X-Cache'] = status
        return result

    return app

app = create_app()
