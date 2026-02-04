import json
import os
import uuid
from http.client import HTTPConnection
from urllib.parse import urlparse

BASE_URL = os.environ.get("API_URL", "http://localhost:8000")
PARSED = urlparse(BASE_URL)


def _request(method, path, body=None, headers=None):
    conn = HTTPConnection(PARSED.hostname, PARSED.port or 80)
    headers = headers or {}
    conn.request(method, path, body=body, headers=headers)
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, data


def _json_request(method, path, payload):
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    status, data = _request(method, path, body=body, headers=headers)
    return status, json.loads(data.decode("utf-8"))


def _multipart_request(path, file_path, doc_id=None, metadata=None):
    boundary = "----VectorLabBoundary"
    parts = []

    def add_field(name, value):
        parts.append(
            f"--{boundary}\r\n"
            f"Content-Disposition: form-data; name=\"{name}\"\r\n\r\n"
            f"{value}\r\n"
        )

    if doc_id:
        add_field("doc_id", doc_id)
    if metadata:
        add_field("metadata", json.dumps(metadata))

    with open(file_path, "rb") as f:
        file_bytes = f.read()

    parts.append(
        f"--{boundary}\r\n"
        f"Content-Disposition: form-data; name=\"file\"; filename=\"sample.pdf\"\r\n"
        f"Content-Type: application/pdf\r\n\r\n"
    )
    body = "".join(parts).encode("utf-8") + file_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    status, data = _request("POST", path, body=body, headers=headers)
    return status, json.loads(data.decode("utf-8"))


def print_title(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def main():
    print_title("Health")
    status, data = _request("GET", "/health")
    print(status, data.decode("utf-8"))

    print_title("Reset collection")
    status, data = _json_request("POST", "/reset_collection", {})
    print(status, data)

    print_title("Ingest text (chunking)")
    big_text = (
        "Embeddings ajudam a capturar semântica. "
        "Este texto é longo o suficiente para gerar vários chunks. "
        * 40
    )
    doc_id_text = "doc-text-001"
    status, data = _json_request(
        "POST",
        "/ingest/text",
        {"doc_id": doc_id_text, "text": big_text, "metadata": {"source": "demo", "lang": "pt"}},
    )
    print(status, data)

    print_title("Ingest PDF")
    doc_id_pdf = f"doc-pdf-{uuid.uuid4().hex[:8]}"
    status, data = _multipart_request(
        "/ingest/pdf",
        os.path.join(os.path.dirname(__file__), "sample.pdf"),
        doc_id=doc_id_pdf,
        metadata={"source": "pdf", "lang": "pt"},
    )
    print(status, data)

    print_title("Search without filter")
    status, data = _json_request(
        "POST",
        "/search",
        {"query": "Embeddings semântica", "top_k": 5, "filter": None},
    )
    print(status, json.dumps(data, indent=2, ensure_ascii=False))

    print_title("Search with doc_id filter")
    status, data = _json_request(
        "POST",
        "/search",
        {"query": "Embeddings", "top_k": 5, "filter": {"doc_id": doc_id_text}},
    )
    print(status, json.dumps(data, indent=2, ensure_ascii=False))

    print_title("Search with rerank")
    status, data = _json_request(
        "POST",
        "/search",
        {"query": "Embeddings", "top_k": 5, "filter": {"doc_id": doc_id_text}, "rerank": True},
    )
    print(status, json.dumps(data, indent=2, ensure_ascii=False))

    print_title("Scroll")
    status, data = _json_request("POST", "/scroll", {"limit": 5, "scroll_id": None})
    print(status, json.dumps(data, indent=2, ensure_ascii=False))

    print_title("Delete doc and confirm")
    status, data = _request("DELETE", f"/documents/{doc_id_text}")
    print(status, data.decode("utf-8"))
    status, data = _json_request(
        "POST",
        "/search",
        {"query": "Embeddings", "top_k": 5, "filter": {"doc_id": doc_id_text}},
    )
    print(status, json.dumps(data, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
