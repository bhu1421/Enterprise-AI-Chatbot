import logging
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, Depends, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, field_validator

from app.observability import initialize
from app.auth import admin_principal, optional_principal, principal, Principal, router as auth_router
from app.aws import client
from app.config import settings
from app.vector import delete_document as delete_vectors
from app.db import connection, audit
from app.graph import chat
from app.guardrails import GuardrailBlocked, GuardrailUnavailable, require_safe
from app.memory import discard_conversation, history, list_conversations, list_messages, save_turn
from worker.ingest import process_document

initialize()


BASE = Path(__file__).resolve().parent
app = FastAPI(title="Atlas Enterprise RAG", docs_url="/api/docs")
app.include_router(auth_router)
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")
templates = Jinja2Templates(directory=BASE / "templates")
log = logging.getLogger(__name__)


class Upload(BaseModel):
    filename: str = Field(min_length=1, max_length=180)


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    conversation_id: uuid.UUID | None = None


class Feedback(BaseModel):
    answer_id: int = Field(ge=1, le=2**63 - 1)
    rating: int = Field(strict=True)
    note: str = Field(default="", max_length=500)

    @field_validator("rating")
    @classmethod
    def validate_rating(cls, rating: int) -> int:
        if rating not in (-1, 1):
            raise ValueError("Rating must be -1 or 1")
        return rating


@app.middleware("http")
async def prevent_private_caching(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/", response_class=HTMLResponse)
def home(request: Request, user: Principal | None = Depends(optional_principal)):
    return templates.TemplateResponse(
        request,
        "index.html" if user else "login.html",
        {"user": user},
    )


@app.get("/health/live")
def live():
    return {"status": "alive"}


@app.get("/health/ready")
def ready():
    try:
        with connection() as conn:
            conn.execute("""
                SELECT u.id, d.status, m.owner_sub, m.sources, f.answer_id, f.superseded
                FROM auth_users u
                CROSS JOIN documents d
                CROSS JOIN chat_messages m
                CROSS JOIN feedback f
                LIMIT 0
            """)
        return {"status": "ready"}
    except Exception as exc:
        raise HTTPException(503, "Database unavailable or schema needs initialization") from exc


@app.post("/api/documents/uploads")
def create_upload(body: Upload, p: Principal = Depends(admin_principal)):
    suffix = Path(body.filename).suffix.lower()
    if suffix not in {".pdf", ".docx", ".txt", ".md"}:
        raise HTTPException(400, "Allowed types: PDF, DOCX, TXT, MD")
    if not settings().s3_bucket:
        raise HTTPException(
            503,
            "Document storage is not configured on this server (S3_BUCKET is missing).",
        )
    doc_id = str(uuid.uuid4())
    key = f"tenants/{p.tenant}/incoming/{doc_id}/v1{suffix}"
    try:
        url = client("s3").generate_presigned_url(
            "put_object",
            Params={
                "Bucket": settings().s3_bucket,
                "Key": key,
                "ContentType": "application/octet-stream",
            },
            ExpiresIn=300,
        )
    except Exception as exc:
        log.exception("Could not create a presigned document upload URL")
        raise HTTPException(
            503, "Document storage credentials or configuration are unavailable."
        ) from exc
    with connection() as conn:
        conn.execute(
            """INSERT INTO documents(id,tenant_id,title,owner_sub,allowed_groups,s3_key,status,current_version)
                        VALUES (%s,%s,%s,%s,%s,%s,'pending',1)""",
            (doc_id, p.tenant, body.filename, p.subject, ["workspace"], key),
        )
        audit(conn, p.subject, p.tenant, "upload_requested", {"document_id": doc_id})
    # Browser PUTs to S3; a separate completion request triggers synchronous ingestion.
    return {
        "document_id": doc_id,
        "upload_url": url,
        "headers": {"Content-Type": "application/octet-stream"},
    }


class CompleteUpload(BaseModel):
    document_id: uuid.UUID


@contextmanager
def _document_operation(tenant: str, document_id: uuid.UUID):
    with connection() as conn:
        # The connection holds this lock across commits and releases it if the worker exits.
        locked = conn.execute(
            "SELECT pg_try_advisory_lock(hashtextextended(%s, 0)) AS acquired",
            (f"document:{tenant}:{document_id}",),
        ).fetchone()
        if not locked["acquired"]:
            raise HTTPException(409, "This document is already being processed or deleted. Try again shortly.")
        conn.commit()
        yield conn


@app.post("/api/documents/complete")
def complete_upload(body: CompleteUpload, p: Principal = Depends(admin_principal)):
    with _document_operation(p.tenant, body.document_id) as conn:
        row = conn.execute(
            """SELECT id,tenant_id,title,owner_sub,allowed_groups,s3_key,status,current_version
               FROM documents WHERE id=%s AND tenant_id=%s""",
            (body.document_id, p.tenant),
        ).fetchone()
        if row is None:
            raise HTTPException(404, "Document not found")
        try:
            status = process_document(conn, row)
            if status == "failed" and row["status"] == "pending":
                status = process_document(conn, row)
        except Exception as exc:
            raise HTTPException(502, "Ingestion could not be completed. Check the document status and retry.") from exc
        if status == "failed":
            _delete_document_data(body.document_id, p.tenant, p.subject)
            raise HTTPException(422, "The retry failed and the partial upload was removed. Please re-upload the file.")
        if status != "ready":
            raise HTTPException(409, f"Cannot complete upload while document is {status}")
        return {"status": status}


@app.get("/api/documents")
def documents(
    status: Literal['pending', 'processing', 'ready', 'failed', 'retired'] | None = None,
    page: int = Query(1, ge=1, le=2**31 - 1),
    p: Principal = Depends(principal),
):
    page_size = 100
    with connection() as conn:
        rows = conn.execute(
            """SELECT id,title,status,current_version,created_at,allowed_groups FROM documents
            WHERE tenant_id=%s AND (
                %s OR (status='ready' AND (allowed_groups && %s::text[] OR owner_sub=%s))
            )
            AND (%s::text IS NULL OR status=%s)
            ORDER BY created_at DESC, id DESC LIMIT %s OFFSET %s""",
            (p.tenant, p.admin, list(p.groups), p.subject, status, status, page_size + 1, (page - 1) * page_size),
        ).fetchall()
    return {"documents": rows[:page_size], "has_more": len(rows) > page_size}


def _delete_document_data(document_id: uuid.UUID, tenant: str, actor: str):
    scope = (document_id, tenant)
    detail = {"document_id": str(document_id)}
    stage = "database"
    try:
        with connection() as conn:
            row = conn.execute(
                "SELECT status,s3_key FROM documents WHERE id=%s AND tenant_id=%s FOR UPDATE", scope
            ).fetchone()
            if row is None:
                raise HTTPException(404, "Document not found")
            if row["status"] == "processing":
                raise HTTPException(409, "Wait for document processing to finish before deleting")
            bucket = settings().s3_bucket
            if not bucket:
                raise HTTPException(503, "Document storage is not configured on this server")
            # Keep the row retired after a failed attempt so ingestion cannot restart.
            conn.execute("UPDATE documents SET status='retired' WHERE id=%s AND tenant_id=%s", scope)
            conn.commit()

            stage = "pinecone"
            delete_vectors(tenant, str(document_id))
            stage = "s3"
            client("s3").delete_object(Bucket=bucket, Key=row["s3_key"])
            stage = "database"
            conn.execute("DELETE FROM documents WHERE id=%s AND tenant_id=%s", scope)
            audit(conn, actor, tenant, "document_deleted", detail)
    except HTTPException:
        raise
    except Exception as exc:
        log.exception("Document deletion failed at %s for %s", stage, document_id)
        try:
            with connection() as conn:
                audit(conn, actor, tenant, "document_deletion_failed", {**detail, "stage": stage})
        except Exception:
            log.exception("Could not audit failed document deletion for %s", document_id)
        raise HTTPException(502, "Deletion could not be completed. Retry from Documents.") from exc


@app.delete("/api/documents/{document_id}", status_code=204)
def delete_document(document_id: uuid.UUID, p: Principal = Depends(admin_principal)):
    with _document_operation(p.tenant, document_id):
        _delete_document_data(document_id, p.tenant, p.subject)


@app.get("/api/chat/config")
def chat_config(p: Principal = Depends(principal)):
    config = settings()
    return {
        "model": config.groq_model,
        "min_relevance": config.min_relevance,
        "revision": config.app_revision or None,
    }


@app.post("/api/chat")
def ask(body: Ask, p: Principal = Depends(principal)):
    if not settings().groq_api_key:
        raise HTTPException(
            503, "Chat is not configured on this server (GROQ_API_KEY is missing)."
        )
    if not settings().pinecone_api_key or not settings().pinecone_index_name:
        raise HTTPException(
            503,
            "Document search is not configured on this server (Pinecone settings are missing).",
        )
    if not body.question.strip():
        raise HTTPException(400, "Enter a question.")
    try:
        require_safe(body.question, "INPUT")
    except GuardrailBlocked:
        with connection() as conn:
            audit(conn, p.subject, p.tenant, "guardrail_input_blocked", {"stage": "question"})
        raise HTTPException(400, "The workspace guardrail blocked this question.") from None
    except GuardrailUnavailable:
        raise HTTPException(503, "The workspace guardrail is unavailable.") from None

    conversation_id = body.conversation_id or uuid.uuid4()

    try:
        prior = history(p.tenant, p.subject, conversation_id) if body.conversation_id else []
        if body.conversation_id and not prior:
            raise HTTPException(404, "Conversation not found. Start a new conversation or choose another room.")
        result = chat(p, body.question, prior)
        answer_id = save_turn(
            p.tenant, p.subject, conversation_id, body.question, result["answer"], result["sources"],
            resume=bool(prior),
        )
    except GuardrailBlocked as exc:
        with connection() as conn:
            audit(
                conn,
                p.subject,
                p.tenant,
                f"guardrail_{exc.source.lower()}_blocked",
                {"conversation_id": str(conversation_id)},
            )
        return {
            "answer": "The workspace guardrail blocked this response.",
            "status": "guardrail_blocked",
            "sources": [],
            "retrieved_sources": [],
            "conversation_id": str(conversation_id),
        }
    except GuardrailUnavailable:
        raise HTTPException(503, "The workspace guardrail is unavailable.") from None
    except HTTPException:
        raise
    except Exception as exc:
        log.error("Chat request failed (%s)", type(exc).__name__)
        raise HTTPException(
            502,
            "Chat backend failed. Check the application logs for the failing dependency.",
        ) from exc
    if answer_id is None:
        raise HTTPException(409, "The conversation was deleted while the answer was being generated.")
    return {**result, "conversation_id": str(conversation_id), "answer_id": str(answer_id)}


@app.get("/api/conversations")
def conversations(p: Principal = Depends(principal)):
    return {"conversations": list_conversations(p.tenant, p.subject)}


@app.get("/api/conversations/{conversation_id}/messages")
def conversation_messages(
    conversation_id: uuid.UUID,
    p: Principal = Depends(principal),
):
    return {
        "conversation_id": str(conversation_id),
        "messages": list_messages(p.tenant, p.subject, conversation_id),
    }


@app.delete("/api/conversations/{conversation_id}/messages", status_code=204)
def delete_conversation(conversation_id: uuid.UUID, p: Principal = Depends(principal)):
    discard_conversation(p.tenant, p.subject, conversation_id)


def _owned_answer(conn, p: Principal, answer_id: int):
    row = conn.execute(
        """SELECT id FROM chat_messages
           WHERE id=%s AND tenant_id=%s AND owner_sub=%s AND role='assistant'
           FOR KEY SHARE""",
        (answer_id, p.tenant, p.subject),
    ).fetchone()
    if row is None:
        raise HTTPException(404, "Answer not found")


@app.post("/api/feedback")
def feedback(body: Feedback, p: Principal = Depends(principal)):
    with connection() as conn:
        _owned_answer(conn, p, body.answer_id)
        conn.execute(
            """INSERT INTO feedback(tenant_id,actor,rating,note,answer_id) VALUES (%s,%s,%s,%s,%s)
               ON CONFLICT (tenant_id,actor,answer_id) WHERE NOT superseded
               DO UPDATE SET rating=excluded.rating,note=excluded.note""",
            (p.tenant, p.subject, body.rating, body.note.strip(), body.answer_id),
        )
    return {"saved": True}


@app.get("/api/admin/metrics")
def metrics(p: Principal = Depends(admin_principal)):
    with connection() as conn:
        docs = conn.execute(
            "SELECT status,count(*) AS total FROM documents WHERE tenant_id=%s GROUP BY status",
            (p.tenant,),
        ).fetchall()
        fb = conn.execute(
            """SELECT rating,count(*) AS total FROM feedback
               WHERE tenant_id=%s AND NOT superseded AND rating IN (-1, 1) GROUP BY rating""",
            (p.tenant,),
        ).fetchall()
    return {"documents": docs, "feedback": fb}


@app.get("/api/admin/guardrails")
def guardrail_metrics(p: Principal = Depends(admin_principal)):
    with connection() as conn:
        rows = conn.execute(
            """SELECT action,count(*) AS total FROM audit_events
            WHERE tenant_id=%s AND action IN ('guardrail_input_blocked','guardrail_output_blocked')
            GROUP BY action ORDER BY action""",
            (p.tenant,),
        ).fetchall()
    return {
        "events": rows,
        "mode": "local_classifiers",
    }
