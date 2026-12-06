from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import rag.generator as generator


class FakeAPIError(Exception):

    def __init__(self, code):
        self.code = code
        super().__init__(f"API error {code}")


@pytest.fixture
def mock_generator(monkeypatch):

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    monkeypatch.setattr(
        generator.errors, "APIError", FakeAPIError
    )

    client = Mock()
    sleep = Mock()

    monkeypatch.setattr(
        generator.genai, "Client",
        lambda **kwargs: client
    )

    monkeypatch.setattr(generator.time, "sleep", sleep)

    evidence = [{
        "company": "Microsoft",
        "ticker": "MSFT",
        "fiscal_year": 2024,
        "source": "test.pdf",
        "page": 114,
        "text": "Financial evidence"
    }]

    return client, sleep, evidence


def test_successful_generation(mock_generator):

    client, sleep, evidence = mock_generator

    client.models.generate_content.return_value = (
        SimpleNamespace(text="Valid answer [S1]")
    )

    result = generator.generate_answer(
        "Test question", evidence
    )

    assert result == "Valid answer [S1]"
    assert client.models.generate_content.call_count == 1
    sleep.assert_not_called()
    client.close.assert_called_once()


def test_rate_limit_retry(mock_generator):

    client, sleep, evidence = mock_generator

    client.models.generate_content.side_effect = [
        FakeAPIError(429),
        SimpleNamespace(text="Recovered answer")
    ]

    result = generator.generate_answer(
        "Test question", evidence
    )

    assert result == "Recovered answer"
    assert client.models.generate_content.call_count == 2
    sleep.assert_not_called()

    calls = client.models.generate_content.call_args_list
    assert calls[0].kwargs["model"] == generator.PRIMARY_LLM
    assert calls[1].kwargs["model"] == generator.FALLBACK_LLM


def test_fallback_model(mock_generator):

    client, sleep, evidence = mock_generator

    client.models.generate_content.side_effect = [
        FakeAPIError(503),
        FakeAPIError(503),
        FakeAPIError(503),
        SimpleNamespace(text="Fallback answer")
    ]

    result = generator.generate_answer(
        "Test question", evidence
    )

    assert result == "Fallback answer"

    calls = client.models.generate_content.call_args_list

    assert len(calls) == 4
    assert calls[0].kwargs["model"] == generator.PRIMARY_LLM
    assert calls[-1].kwargs["model"] == generator.FALLBACK_LLM


def test_non_retryable_error(mock_generator):

    client, sleep, evidence = mock_generator

    client.models.generate_content.side_effect = (
        FakeAPIError(401)
    )

    with pytest.raises(FakeAPIError):

        generator.generate_answer(
            "Test question", evidence
        )

    assert client.models.generate_content.call_count == 1
    sleep.assert_not_called()
    client.close.assert_called_once()


def test_all_retries_exhausted(mock_generator):

    client, sleep, evidence = mock_generator

    client.models.generate_content.side_effect = (
        FakeAPIError(503)
    )

    with pytest.raises(RuntimeError):

        generator.generate_answer(
            "Test question", evidence
        )

    assert client.models.generate_content.call_count == 4
    sleep.assert_called_once_with(5)
    client.close.assert_called_once()


def test_empty_evidence():

    result = generator.generate_answer(
        "Test question", []
    )

    assert "Insufficient evidence" in result


def test_immediate_fallback_on_503(mock_generator):

    client, sleep, evidence = mock_generator

    client.models.generate_content.side_effect = [
        FakeAPIError(503),
        SimpleNamespace(text="Fallback recovered")
    ]

    result = generator.generate_answer(
        "Test question", evidence
    )

    assert result == "Fallback recovered"

    calls = client.models.generate_content.call_args_list

    assert len(calls) == 2
    assert calls[1].kwargs["model"] == generator.FALLBACK_LLM

    sleep.assert_not_called()


def test_recovery_after_both_models_fail(mock_generator):

    client, sleep, evidence = mock_generator

    client.models.generate_content.side_effect = [
        FakeAPIError(429),
        FakeAPIError(503),
        SimpleNamespace(text="Recovered on second round")
    ]

    result = generator.generate_answer(
        "Test question", evidence
    )

    assert result == "Recovered on second round"

    sleep.assert_called_once_with(5)

    calls = client.models.generate_content.call_args_list

    assert len(calls) == 3
    assert calls[2].kwargs["model"] == generator.PRIMARY_LLM

def test_model_not_found_fallback(mock_generator):
    client, sleep, evidence = mock_generator

    client.models.generate_content.side_effect = [
        FakeAPIError(404),
        SimpleNamespace(text="Fallback answer")
    ]

    assert generator.generate_answer(
        "Test", evidence
    ) == "Fallback answer"

    assert client.models.generate_content.call_count == 2
    sleep.assert_not_called()


def test_both_models_unavailable(mock_generator):
    client, sleep, evidence = mock_generator
    client.models.generate_content.side_effect = FakeAPIError(404)

    with pytest.raises(RuntimeError):
        generator.generate_answer("Test", evidence)

    assert client.models.generate_content.call_count == 2
    sleep.assert_not_called()


def test_generation_temperature(mock_generator):
    client, _, evidence = mock_generator

    client.models.generate_content.return_value = (
        SimpleNamespace(text="Answer")
    )

    generator.generate_answer("Test", evidence)

    assert client.models.generate_content.call_args.kwargs[
        "config"
    ]["temperature"] == 0


def test_context_budget(mock_generator):
    client, _, evidence = mock_generator

    evidence = [
        {**evidence[0], "text": "X" * 10000}
        for _ in range(30)
    ]

    client.models.generate_content.return_value = (
        SimpleNamespace(text="Answer")
    )

    generator.generate_answer("Test", evidence)

    prompt = client.models.generate_content.call_args.kwargs[
        "contents"
    ]

    assert len(prompt) < 105000
    assert "[S1]" in prompt
    assert "[S30]" not in prompt

def test_evidence_budget_consistency(mock_generator):
    client, _, evidence = mock_generator

    documents = [
        {**evidence[0], "text": "X" * 10000}
        for _ in range(30)
    ]

    selected = generator.limit_evidence(documents)

    assert 0 < len(selected) < len(documents)
    assert generator.limit_evidence(selected) == selected

    client.models.generate_content.return_value = (
        SimpleNamespace(text="Answer")
    )

    generator.generate_answer("Test", selected)

    prompt = client.models.generate_content.call_args.kwargs[
        "contents"
    ]

    assert f"[S{len(selected)}]" in prompt
    assert f"[S{len(selected)+1}]" not in prompt
