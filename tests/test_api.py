from fastapi.testclient import TestClient
import api


class FakePipeline:

    companies = {
        "AAPL": "Apple",
        "NVDA": "NVIDIA"
    }

    available_pairs = {
        ("AAPL", 2024),
        ("NVDA", 2024)
    }

    def ask(self, question, tickers, years):

        return {
            "question": question,
            "answer": "Mock financial answer",
            "tickers": tickers,
            "years": years,
            "sources": [],
            "source_count": 0
        }


client = TestClient(api.app)


def test_health():

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_metadata(monkeypatch):

    monkeypatch.setattr(
        api, "load_pipeline", lambda: FakePipeline()
    )

    response = client.get("/metadata")

    assert response.status_code == 200
    assert "AAPL" in response.json()["companies"]
    assert len(response.json()["available_pairs"]) == 2


def test_valid_query(monkeypatch):

    monkeypatch.setattr(
        api, "load_pipeline", lambda: FakePipeline()
    )

    response = client.post("/query", json={
        "question": "Compare revenue",
        "tickers": ["AAPL", "NVDA"],
        "years": [2024]
    })

    assert response.status_code == 200
    assert response.json()["answer"] == "Mock financial answer"


def test_blank_question():

    response = client.post("/query", json={
        "question": "   ",
        "tickers": ["AAPL"],
        "years": [2024]
    })

    assert response.status_code == 422


def test_empty_tickers():

    response = client.post("/query", json={
        "question": "What was revenue?",
        "tickers": [],
        "years": [2024]
    })

    assert response.status_code == 422


def test_empty_years():

    response = client.post("/query", json={
        "question": "What was revenue?",
        "tickers": ["AAPL"],
        "years": []
    })

    assert response.status_code == 422


def test_unsupported_ticker(monkeypatch):

    monkeypatch.setattr(
        api, "load_pipeline", lambda: FakePipeline()
    )

    response = client.post("/query", json={
        "question": "What was revenue?",
        "tickers": ["TSLA"],
        "years": [2024]
    })

    assert response.status_code == 422


def test_unsupported_year(monkeypatch):

    monkeypatch.setattr(
        api, "load_pipeline", lambda: FakePipeline()
    )

    response = client.post("/query", json={
        "question": "What was revenue?",
        "tickers": ["AAPL"],
        "years": [2030]
    })

    assert response.status_code == 422


def test_ticker_normalization(monkeypatch):

    monkeypatch.setattr(
        api, "load_pipeline", lambda: FakePipeline()
    )

    response = client.post("/query", json={
        "question": "What was revenue?",
        "tickers": [" aapl ", "AAPL"],
        "years": [2024, 2024]
    })

    assert response.status_code == 200
    assert response.json()["tickers"] == ["AAPL"]
    assert response.json()["years"] == [2024]


def test_pipeline_unavailable(monkeypatch):

    def fail():
        raise RuntimeError("Internal error")

    monkeypatch.setattr(api, "load_pipeline", fail)

    response = client.post("/query", json={
        "question": "What was revenue?",
        "tickers": ["AAPL"],
        "years": [2024]
    })

    assert response.status_code == 503
    assert response.json()["detail"] == "Pipeline unavailable."


def test_generation_failure(monkeypatch):

    class FailingPipeline(FakePipeline):

        def ask(self, question, tickers, years):
            raise RuntimeError("Generation failed")

    monkeypatch.setattr(
        api, "load_pipeline", lambda: FailingPipeline()
    )

    response = client.post("/query", json={
        "question": "What was revenue?",
        "tickers": ["AAPL"],
        "years": [2024]
    })

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "Unable to complete the financial query."
    )
