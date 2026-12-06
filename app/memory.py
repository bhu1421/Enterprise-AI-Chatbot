import uuid

from psycopg.types.json import Jsonb

from app.config import settings
from app.db import connection

def history(tenant: str, owner: str, conversation_id: uuid.UUID):
    with connection() as conn:
        return conn.execute("""
            SELECT role, content FROM (
                SELECT id, role, content
                FROM chat_messages
                WHERE tenant_id=%s AND owner_sub=%s AND conversation_id=%s
                ORDER BY id DESC
                LIMIT %s
            ) recent ORDER BY id
        """, (tenant, owner, conversation_id, settings().memory_turns * 2)).fetchall()


def list_conversations(tenant: str, owner: str):
    with connection() as conn:
        return conn.execute("""
            SELECT room.conversation_id, COALESCE(LEFT(question.content, 80), 'Conversation') AS title
            FROM (
                SELECT conversation_id, MIN(id) FILTER (WHERE role='user') AS first_question,
                       MAX(id) AS last_message
                FROM chat_messages
                WHERE tenant_id=%s AND owner_sub=%s
                GROUP BY conversation_id
            ) room
            LEFT JOIN chat_messages question ON question.id=room.first_question
            ORDER BY room.last_message DESC
        """, (tenant, owner)).fetchall()


def list_messages(tenant: str, owner: str, conversation_id: uuid.UUID):
    with connection() as conn:
        rows = conn.execute("""
            SELECT m.id, m.role, m.content, m.created_at, m.sources,
                   f.rating AS feedback_rating, f.note AS feedback_note
            FROM chat_messages m
            LEFT JOIN feedback f ON f.answer_id=m.id AND f.tenant_id=m.tenant_id
                AND f.actor=m.owner_sub AND NOT f.superseded AND f.rating IN (-1, 1)
            WHERE m.tenant_id=%s AND m.owner_sub=%s AND m.conversation_id=%s
            ORDER BY m.id
        """, (tenant, owner, conversation_id)).fetchall()
    return [
        {"role": row["role"], "content": row["content"], "created_at": row["created_at"],
         "sources": row["sources"],
         "feedback": {"rating": row["feedback_rating"], "note": row["feedback_note"]}
         if row["feedback_rating"] is not None else None,
         "answer_id": str(row["id"]) if row["role"] == "assistant" else None}
        for row in rows
    ]


def _lock_conversation(conn, conversation_id: uuid.UUID):
    conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (str(conversation_id),))


def save_turn(
    tenant: str,
    owner: str,
    conversation_id: uuid.UUID,
    question: str,
    response: str,
    sources: list[dict] | None = None,
    *,
    resume: bool = False,
) -> int | None:
    scope = (tenant, owner, conversation_id)
    references = [
        {key: source[key] for key in ("index", "document_id", "title", "page")}
        for source in (sources or [])
    ]
    with connection() as conn:
        _lock_conversation(conn, conversation_id)
        if resume and conn.execute("""
            SELECT 1 FROM chat_messages
            WHERE tenant_id=%s AND owner_sub=%s AND conversation_id=%s
            LIMIT 1
        """, scope).fetchone() is None:
            return None

        row = conn.execute("""
            WITH saved_question AS (
                INSERT INTO chat_messages (tenant_id, owner_sub, conversation_id, role, content, created_at)
                VALUES (%s, %s, %s, 'user', %s, statement_timestamp())
                RETURNING 1
            )
            INSERT INTO chat_messages
                (tenant_id, owner_sub, conversation_id, role, content, sources, created_at)
            SELECT %s, %s, %s, 'assistant', %s, %s, statement_timestamp() FROM saved_question
            RETURNING id
        """, (*scope, question, *scope, response, Jsonb(references))).fetchone()
    return row["id"]


def discard_conversation(tenant: str, owner: str, conversation_id: uuid.UUID):
    with connection() as conn:
        _lock_conversation(conn, conversation_id)
        conn.execute("""
            DELETE FROM chat_messages
            WHERE tenant_id=%s AND owner_sub=%s AND conversation_id=%s
        """, (tenant, owner, conversation_id))
