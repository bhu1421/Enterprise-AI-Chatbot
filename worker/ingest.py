import io
import logging
from pathlib import Path
from docx import Document
from pypdf import PdfReader
from app.aws import client, embed
from app.vector import upsert
from app.config import settings
from app.db import audit
from app.observability import trace

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("atlas.worker")


def parse(blob: bytes, suffix: str):
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(blob))
        return [
            (i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)
        ]

    if suffix == ".docx":
        doc = Document(io.BytesIO(blob))
        return [(1, "\n".join(p.text for p in doc.paragraphs))]

    return [(1, blob.decode("utf-8"))]


def chunks(text, size=1200, overlap=180):
    text = " ".join(text.split())
    pos = 0
    while pos < len(text):
        yield text[pos : pos + size]
        if pos + size >= len(text):
            break
        pos += size - overlap


@trace("process_s3_key")
def process_document(conn, doc):
    # The caller holds the document lock, so an existing processing state is recoverable.
    if doc["status"] not in ("pending", "processing", "failed"):
        return doc["status"]
    s = settings()
    key = doc["s3_key"]
    suffix = Path(key).suffix.lower()
    conn.execute("UPDATE documents SET status='processing' WHERE id=%s", (doc["id"],))
    conn.commit()
    try:
        obj = client("s3").get_object(Bucket=s.s3_bucket, Key=key)
        with obj["Body"] as body:
            if obj["ContentLength"] > s.max_upload_bytes:
                raise ValueError("Upload too large")
            blob = body.read(s.max_upload_bytes + 1)
        if len(blob) > s.max_upload_bytes:
            raise ValueError("Upload too large")

        if suffix == ".pdf" and not blob.startswith(b"%PDF"):
            raise ValueError("Invalid PDF")
        pages = parse(blob, suffix)

        parts = [
            (page, part) for page, text in pages for part in chunks(text)
        ]
        if not parts:
            raise ValueError("No extractable text; scanned PDFs need Textract OCR")

        vectors = []
        for i, (page, part) in enumerate(parts):
            vectors.append(
                {
                    "id": f"{doc['id']}:{doc['current_version']}:{i}",
                    "values": embed(part),
                    "metadata": {
                        "document_id": str(doc["id"]),
                        "title": doc["title"],
                        "page": page,
                        "text": part,
                        "owner_sub": doc["owner_sub"],
                        "allowed_groups": doc["allowed_groups"],
                    },
                }
            )
        # Keep batches small; Pinecone metadata must fit the index's limits.

        for i in range(0, len(vectors), 50):
            upsert(doc["tenant_id"], vectors[i : i + 50])

        conn.execute("UPDATE documents SET status='ready' WHERE id=%s", (doc["id"],))
        audit(conn, doc["owner_sub"], doc["tenant_id"], "ingest_ready",
              {"document_id": str(doc["id"]), "chunks": len(parts)})
        conn.commit()

        log.info("Ingested document %s chunks=%d", doc["id"], len(parts))
        return "ready"
    except Exception:
        log.exception("Ingestion failed for key %s", key)
        conn.rollback()
        conn.execute("UPDATE documents SET status='failed' WHERE id=%s", (doc["id"],))
        conn.commit()
        return "failed"
