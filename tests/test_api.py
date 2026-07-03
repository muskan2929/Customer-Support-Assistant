from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ask_endpoint_returns_expected_fields():
    response = client.post("/ask", json={"question": "How do I reset my password?"})
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "sources" in data
    assert "sentiment" in data
    assert "summary" in data
    assert "next_action" in data
    assert data["next_action"] in {"Resolved", "Escalate", "Follow-up"}
