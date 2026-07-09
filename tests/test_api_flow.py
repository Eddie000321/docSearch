import asyncio
import importlib
import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def api_client(tmp_path, monkeypatch) -> TestClient:
    data_dir = tmp_path / "store"
    monkeypatch.setenv("EVIDENCE_DATA_DIR", str(data_dir))
    monkeypatch.setenv("EVIDENCE_USE_FAKE_EMBEDDINGS", "1")

    for module in list(sys.modules):
        if module.split(".")[0] in {"app", "config", "services"}:
            sys.modules.pop(module, None)

    app_module = importlib.import_module("app")
    client = TestClient(app_module.app)
    return client


def test_ingest_and_ask_flow(api_client: TestClient):
    sample_path = Path(__file__).parent / "data" / "sample.txt"
    with sample_path.open("rb") as handle:
        response = api_client.post(
            "/api/v1/ingest",
            files={"file": ("sample.txt", handle, "text/plain")},
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["num_chunks"] > 0
    document_id = payload["document_id"]

    ask_response = api_client.post(
        "/api/v1/ask",
        json={"question": "What does the system return?", "k": 3},
    )
    assert ask_response.status_code == 200
    answer_payload = ask_response.json()
    assert answer_payload["evidence"], "Expected at least one evidence snippet"
    assert any(item["doc_id"] == document_id for item in answer_payload["evidence"])

    health_response = api_client.get("/api/v1/health")
    assert health_response.status_code == 200
    assert health_response.json()["vector_count"] >= payload["num_chunks"]


def test_ingests_synthetic_pdf_with_page_evidence(api_client: TestClient):
    sample_path = Path(__file__).parent / "data" / "synthetic-evidence.pdf"
    with sample_path.open("rb") as handle:
        response = api_client.post(
            "/api/v1/ingest",
            files={"file": (sample_path.name, handle, "application/pdf")},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["file_type"] == "pdf"
    assert payload["total_pages"] == 2
    assert payload["num_chunks"] >= 2

    ask_response = api_client.post(
        "/api/v1/ask",
        json={"question": "What does the fictional handbook describe?", "k": 20},
    )
    assert ask_response.status_code == 200
    evidence = ask_response.json()["evidence"]
    assert {item["page_or_heading"] for item in evidence} == {"Page 1", "Page 2"}
    assert all(item["file_type"] == "pdf" for item in evidence)
    assert any("SYNTHETIC TEST FIXTURE" in item["text"] for item in evidence)


def test_upload_reader_stops_at_limit(api_client: TestClient):
    app_module = importlib.import_module("app")

    class RecordingUpload:
        def __init__(self) -> None:
            self._content = b"12345"
            self._offset = 0
            self.read_sizes = []

        async def read(self, size: int) -> bytes:
            self.read_sizes.append(size)
            chunk = self._content[self._offset : self._offset + size]
            self._offset += len(chunk)
            return chunk

    upload = RecordingUpload()
    with pytest.raises(app_module.IngestionError, match="File too large"):
        asyncio.run(app_module.read_upload_with_limit(upload, max_bytes=4, chunk_bytes=2))

    assert upload.read_sizes == [2, 2, 1]


def test_rejects_unsupported_upload_type(api_client: TestClient):
    response = api_client.post(
        "/api/v1/ingest",
        files={"file": ("malware.exe", b"not a document", "application/octet-stream")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Unsupported file type: exe"
    assert "Traceback" not in response.text


def test_rejects_empty_text_document(api_client: TestClient):
    response = api_client.post(
        "/api/v1/ingest",
        files={"file": ("empty.txt", b"   \n\n  ", "text/plain")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "No text content extracted from file"
    assert "Traceback" not in response.text


def test_ask_without_index_returns_not_found(api_client: TestClient):
    response = api_client.post(
        "/api/v1/ask",
        json={"question": "What evidence exists?", "k": 3},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "No evidence found"
