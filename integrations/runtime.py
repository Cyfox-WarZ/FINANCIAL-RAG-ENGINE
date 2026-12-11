import hashlib
import logging
from pathlib import Path

import redis
import streamlit as st
from fastapi.testclient import TestClient
from streamlit.errors import StreamlitSecretNotFoundError

from api import app as rag_app
from api import load_pipeline
from integrations.redis_cache.gateway import Gateway, Query, create_app

log = logging.getLogger(__name__)


class UnavailableCache:
    def __init__(self, reason="Unknown"):
        self.reason = reason

    def get(self, key):
        raise ConnectionError("Redis unavailable")

    def ping(self):
        return False


def cache_version():
    root = Path(__file__).resolve().parent.parent
    digest = hashlib.sha256()

    files = [
        root / "config.py",
        root / "api.py",
        root / "requirements.txt",
        root / "integrations/redis_cache/gateway.py",
        *sorted((root / "rag").glob("*.py")),
        *sorted((root / "storage").glob("*"))
    ]

    for path in files:
        if path.is_file():
            digest.update(path.name.encode())
            digest.update(path.read_bytes())

    return digest.hexdigest()


def build_runtime():
    pipeline = load_pipeline()

    stage = "Reading secret"

    try:
        url = str(st.secrets["REDIS_URL"]).strip()

        stage = "Validating URL"

        if not url.startswith("rediss://"):
            raise ValueError("Expected TLS Redis URL")

        stage = "Creating Redis client"

        cache = redis.Redis.from_url(
            url,
            socket_connect_timeout=5,
            socket_timeout=5,
            health_check_interval=30
        )

        stage = "Testing Redis connection"
        cache.ping()

        log.info("Redis connection successful")

    except Exception as exc:
        reason = f"{stage}: {type(exc).__name__}"
        log.warning("Redis initialization failed: %s", reason)
        cache = UnavailableCache(reason)

    try:
        ttl = int(st.secrets.get("CACHE_TTL", "3600"))
    except StreamlitSecretNotFoundError:
        ttl = 3600

    upstream = TestClient(rag_app)

    gateway = Gateway(
        cache,
        upstream,
        cache_version(),
        ttl
    )

    gateway_app = create_app(gateway)
    gateway_app.state.gateway = gateway

    return pipeline, gateway, gateway_app


def execute_query(gateway, question, tickers, years):
    query = Query(
        question=question,
        tickers=tickers,
        years=years
    )
    return gateway.query(query)
