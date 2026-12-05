import re
import logging
import uuid
from pathlib import Path
from fastapi import FastAPI, Depends, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from app.observability import initialize
from app.auth import admin_principal, optional_principal, principal, Principal, router as auth_router
from app.aws import client
from app.config import settings
from app.vector import delete_document as delete_vectors
from app.db import connection, audit
from app.rag import chat
from app.guardrails import GuardrailBlocked, GuardrailUnavailable, require_safe
from app.memory import history, list_conversations, list_messages, save_turn
from worker.ingest import process_s3_key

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
    document_id: str | None = None
    rating: int = Field(ge=-1, le=1)
    note: str = Field(default="", max_length=500)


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
            conn.execute("SELECT id FROM auth_users LIMIT 0")
        return {"status": "ready"}
    except Exception as exc:
        raise HTTPException(503, "Database unavailable") from exc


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


@app.post("/api/documents/complete")
def complete_upload(body: CompleteUpload, p: Principal = Depends(admin_principal)):
    with connection() as conn:
        row = conn.execute(
            "SELECT s3_key,status FROM documents WHERE id=%s AND tenant_id=%s",
            (body.document_id, p.tenant),
        ).fetchone()
    if not row:
        raise HTTPException(404, "Document not found")
    if row["status"] == "ready":
        return {"status": "ready"}
    if row["status"] == "processing":
        raise HTTPException(409, "Already processing")
    try:
        process_s3_key(row["s3_key"])
    except Exception as exc:
        raise HTTPException(
            502, "Ingestion failed. Check server logs and document status."
        ) from exc
    return {"status": "ready"}


@app.get("/api/documents")
def documents(p: Principal = Depends(principal)):
    with connection() as conn:
        rows = conn.execute(
            """SELECT id,title,status,current_version,created_at,allowed_groups,
                      %s::boolean AS can_delete FROM documents
            WHERE tenant_id=%s AND (
                %s OR (status='ready' AND (allowed_groups && %s::text[] OR owner_sub=%s))
            )
            ORDER BY created_at DESC LIMIT 100""",
            (p.admin, p.tenant, p.admin, list(p.groups), p.subject),
        ).fetchall()
    return {"documents": rows}


def _delete_document_data(document_id, tenant, actor):
    with connection() as conn:
        row = conn.execute(
            """SELECT id,title,owner_sub,s3_key,status FROM documents
            WHERE id=%s AND tenant_id=%s FOR UPDATE""",
            (document_id, tenant),
        ).fetchone()
        if not row:
            raise RuntimeError("Document no longer exists")
        if row["status"] == "processing":
            raise RuntimeError("Document processing is still in progress")
        conn.execute(
            "UPDATE documents SET status='retired' WHERE id=%s AND tenant_id=%s",
            (document_id, tenant),
        )

    delete_vectors(tenant, str(document_id))
    client("s3").delete_object(Bucket=settings().s3_bucket, Key=row["s3_key"])

    with connection() as conn:
        conn.execute(
            "DELETE FROM documents WHERE id=%s AND tenant_id=%s", (document_id, tenant)
        )
        audit(
            conn, actor, tenant, "document_deleted", {"document_id": str(document_id)}
        )


@app.post("/api/documents/{document_id}/delete-request")
def request_document_deletion(
    document_id: uuid.UUID, p: Principal = Depends(admin_principal)
):
    with connection() as conn:
        doc = conn.execute(
            """SELECT id,title,status FROM documents
            WHERE id=%s AND tenant_id=%s FOR UPDATE""",
            (document_id, p.tenant),
        ).fetchone()
        if not doc:
            raise HTTPException(404, "Document not found")
        if doc["status"] == "processing":
            raise HTTPException(
                409, "Wait for document processing to finish before requesting deletion"
            )
        existing = conn.execute(
            """SELECT id FROM approvals WHERE tenant_id=%s AND action='delete_document'
            AND document_id=%s AND status='pending' ORDER BY created_at DESC LIMIT 1""",
            (p.tenant, document_id),
        ).fetchone()
        if existing:
            return {"approval_id": str(existing["id"]), "status": "pending"}
        approval = conn.execute(
            """INSERT INTO approvals
            (tenant_id,requester,question,action,document_id,status)
            VALUES (%s,%s,%s,'delete_document',%s,'pending') RETURNING id""",
            (
                p.tenant,
                p.subject,
                f'Delete "{doc["title"]}" from S3 and Pinecone',
                document_id,
            ),
        ).fetchone()
        audit(
            conn,
            p.subject,
            p.tenant,
            "document_deletion_requested",
            {"document_id": str(document_id), "approval_id": str(approval["id"])},
        )
    return {"approval_id": str(approval["id"]), "status": "pending"}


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

    if settings().hitl_enabled and re.match(
        r"^\s*(?:please\s+)?(?:delete|export|send\s+to|update\s+policy)\b",
        body.question,
        flags=re.IGNORECASE,
    ):
        with connection() as conn:
            row = conn.execute(
                """INSERT INTO approvals(tenant_id, requester, question, status)
                VALUES (%s, %s, %s, %s)
                RETURNING id""",
                (p.tenant, p.subject, body.question, "pending"),
            ).fetchone()

            audit(
                conn, p.subject, p.tenant, "approval_requested", {"id": str(row["id"])}
            )

        return {
            "answer": "Your request was sent for administrator review.",
            "sources": [],
            "retrieved_sources": [],
            "status": "pending_approval",
            "approval_id": str(row["id"]),
        }

    conversation_id = body.conversation_id or uuid.uuid4()

    try:
        prior = history(p.tenant, p.subject, conversation_id)
        result = chat(p, body.question, prior)
        save_turn(p.tenant, p.subject, conversation_id, body.question, result["answer"])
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
    except Exception as exc:
        log.exception("Chat request failed")
        raise HTTPException(
            502,
            "Chat backend failed. Check the application logs for the failing dependency.",
        ) from exc
    return {**result, "conversation_id": str(conversation_id)}


@app.get("/api/conversations")
def conversations(
    before: int | None = Query(default=None, ge=1, le=2**63 - 1),
    p: Principal = Depends(principal),
):
    return list_conversations(p.tenant, p.subject, before)


@app.get("/api/conversations/{conversation_id}/messages")
def conversation_messages(
    conversation_id: uuid.UUID,
    before: int | None = Query(default=None, ge=1, le=2**63 - 1),
    p: Principal = Depends(principal),
):
    return {
        "conversation_id": str(conversation_id),
        **list_messages(p.tenant, p.subject, conversation_id, before),
    }


@app.post("/api/feedback")
def feedback(body: Feedback, p: Principal = Depends(principal)):
    with connection() as conn:
        conn.execute(
            "INSERT INTO feedback(tenant_id,actor,rating,note) VALUES (%s,%s,%s,%s)",
            (p.tenant, p.subject, body.rating, body.note),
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
            "SELECT rating,count(*) AS total FROM feedback WHERE tenant_id=%s GROUP BY rating",
            (p.tenant,),
        ).fetchall()
    return {"documents": docs, "feedback": fb}


# HITL (Human-in-the-loop) approval endpoints for admin users to review and approve or reject requests that require elevated permissions or actions.
class ApprovalDecision(BaseModel):
    approve: bool


@app.get("/api/approvals")
def list_approvals(p: Principal = Depends(admin_principal)):
    with connection() as conn:
        rows = conn.execute(
            """SELECT a.id, COALESCE(requester.username, a.requester) AS requester, a.question,
                      a.action, a.document_id, a.status, COALESCE(reviewer.username, a.reviewer) AS reviewer,
                      a.created_at, a.reviewed_at
               FROM approvals a
               LEFT JOIN auth_users requester ON requester.id::text = a.requester
               LEFT JOIN auth_users reviewer ON reviewer.id::text = a.reviewer
               WHERE a.tenant_id=%s
               ORDER BY a.created_at DESC LIMIT 100""",
            (p.tenant,),
        ).fetchall()
    return {"approvals": rows}


@app.post("/api/approvals/{approval_id}/decision")
def decide(
    approval_id: uuid.UUID, body: ApprovalDecision, p: Principal = Depends(admin_principal)
):
    with connection() as conn:
        row = conn.execute(
            "SELECT id,action,document_id FROM approvals WHERE id=%s AND tenant_id=%s AND status='pending' FOR UPDATE",
            (approval_id, p.tenant),
        ).fetchone()
        if not row:
            raise HTTPException(404, "Pending approval not found")
        decision = "approved" if body.approve else "rejected"
        conn.execute(
            "UPDATE approvals SET status=%s,reviewer=%s,reviewed_at=now() WHERE id=%s",
            (decision, p.subject, approval_id),
        )
        audit(
            conn,
            p.subject,
            p.tenant,
            "approval_decided",
            {"id": str(approval_id), "approved": body.approve},
        )
    if not body.approve:
        return {"status": "rejected", "executed": False}
    if row["action"] != "delete_document" or not row["document_id"]:
        return {"status": "approved", "executed": False}
    try:
        _delete_document_data(row["document_id"], p.tenant, p.subject)
    except Exception as exc:
        log.exception("Approved document deletion failed for approval %s", approval_id)
        with connection() as conn:
            conn.execute(
                "UPDATE approvals SET status='execution_failed' WHERE id=%s AND tenant_id=%s",
                (approval_id, p.tenant),
            )
            audit(
                conn,
                p.subject,
                p.tenant,
                "document_deletion_failed",
                {
                    "document_id": str(row["document_id"]),
                    "approval_id": str(approval_id),
                },
            )
        return {
            "status": "execution_failed",
            "executed": False,
            "message": "Deletion failed. Check storage credentials and retry with a new approval.",
        }
    with connection() as conn:
        conn.execute(
            "UPDATE approvals SET status='executed' WHERE id=%s AND tenant_id=%s",
            (approval_id, p.tenant),
        )
        audit(
            conn,
            p.subject,
            p.tenant,
            "document_deletion_executed",
            {"document_id": str(row["document_id"]), "approval_id": str(approval_id)},
        )
    return {"status": "executed", "executed": True}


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
        "managed_bedrock_guardrails": False,
    }
