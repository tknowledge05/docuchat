from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

HANDBOOK = b"""
Leave policy. Employees get 24 days of paid leave per year. Unused leave
can be carried forward up to 10 days.

Expense policy. Travel must be booked through the company portal. Meals are
reimbursed up to 1500 rupees per day with receipts.

Security policy. Laptops must use full-disk encryption and a screen lock
after 5 minutes of inactivity.
"""


@pytest.fixture
def client(tmp_path: Path):
    settings = Settings(
        llm_provider="none", embedder="hashing", data_dir=tmp_path, chunk_size=200, chunk_overlap=40
    )
    with TestClient(create_app(settings)) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_ask_before_upload(client):
    assert client.post("/ask", json={"question": "anything?"}).status_code == 400


def test_upload_and_ask_retrieves_right_section(client):
    r = client.post("/documents", files={"file": ("handbook.txt", HANDBOOK, "text/plain")})
    assert r.status_code == 201 and r.json()["chunks"] >= 2

    r = client.post("/ask", json={"question": "How much are meals reimbursed per day?"})
    assert r.status_code == 200
    body = r.json()
    assert "1500" in body["sources"][0]["excerpt"]
    assert body["answer"]


def test_reupload_replaces_and_delete(client):
    client.post("/documents", files={"file": ("a.txt", b"first version text", "text/plain")})
    client.post("/documents", files={"file": ("a.txt", b"second version text", "text/plain")})
    assert client.get("/documents").json() == {"a.txt": 1}
    assert client.delete("/documents/a.txt").status_code == 200
    assert client.delete("/documents/a.txt").status_code == 404


def test_rejects_unsupported(client):
    r = client.post("/documents", files={"file": ("x.png", b"\x89PNG", "image/png")})
    assert r.status_code == 415


def test_store_persists_across_restarts(tmp_path: Path):
    settings = Settings(llm_provider="none", embedder="hashing", data_dir=tmp_path)
    with TestClient(create_app(settings)) as c:
        c.post("/documents", files={"file": ("h.txt", HANDBOOK, "text/plain")})
    with TestClient(create_app(settings)) as c:
        assert "h.txt" in c.get("/documents").json()
