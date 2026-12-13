from unittest.mock import Mock

import pytest
from streamlit.errors import StreamlitSecretNotFoundError

from integrations import runtime


class MissingSecrets(dict):
    def __getitem__(self, key):
        raise StreamlitSecretNotFoundError("No secrets file found")

    def get(self, key, default=None):
        raise StreamlitSecretNotFoundError("No secrets file found")


@pytest.mark.parametrize("settings, ttl, connected", [
    (MissingSecrets(), 3600, False),
    ({}, 3600, False),
    ({"REDIS_URL": "rediss://localhost"}, 3600, True),
    ({"REDIS_URL": "rediss://localhost", "CACHE_TTL": "51"}, 51, True),
])
def test_runtime_cache_configuration(monkeypatch, settings, ttl, connected):
    monkeypatch.setattr(runtime.st, "secrets", settings)
    monkeypatch.setattr(runtime, "load_pipeline", Mock())
    monkeypatch.setattr(runtime, "cache_version", lambda: "test")
    cache = Mock()
    create = Mock(return_value=cache)
    monkeypatch.setattr(runtime.redis.Redis, "from_url", create)
    _, gateway, app = runtime.build_runtime()
    assert gateway.ttl == ttl
    assert app.state.gateway is gateway
    assert (gateway.redis is cache) is connected
    assert create.called is connected


def test_invalid_configured_ttl_is_reported(monkeypatch):
    monkeypatch.setattr(runtime.st, "secrets", {"CACHE_TTL": "invalid"})
    monkeypatch.setattr(runtime, "load_pipeline", Mock())
    with pytest.raises(ValueError):
        runtime.build_runtime()
