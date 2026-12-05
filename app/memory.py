import uuid
from app.db import connection
from app.config import settings

CONVERSATION_PAGE_SIZE = 25
MESSAGE_PAGE_SIZE = 100

def history(tenant: str, owner: str, conversation_id: uuid.UUID):
    with connection() as conn:
        rows = conn.execute("""
            SELECT role, content FROM (
                SELECT id, role, content, created_at
                FROM chat_messages
                WHERE tenant_id=%s AND owner_sub=%s AND conversation_id=%s
                ORDER BY id DESC
                LIMIT %s
            ) recent
            ORDER BY id ASC
        """, (
            tenant,
            owner,
            conversation_id,
            settings().memory_turns * 2
        )).fetchall()

    return rows

def save_turn(
    tenant: str,
    owner: str,
    conversation_id: uuid.UUID,
    question: str,
    response: str
):
    with connection() as conn:
        conn.execute("""
            INSERT INTO chat_messages
                (tenant_id, owner_sub, conversation_id, role, content)
            VALUES
                (%s, %s, %s, 'user', %s),
                (%s, %s, %s, 'assistant', %s)
        """, (
            tenant, owner, conversation_id, question,
            tenant, owner, conversation_id, response
        ))

def list_conversations(tenant: str, owner: str, before: int | None = None):
    with connection() as conn:
        rows = conn.execute("""
            SELECT msg.id, msg.conversation_id, substr(msg.content, 1, 120) AS title,
                   msg.created_at AS updated_at
            FROM chat_messages msg
            JOIN (
                SELECT MAX(id) AS id
                FROM chat_messages
                WHERE tenant_id=%s AND owner_sub=%s AND role='user'
                GROUP BY conversation_id
            ) recent ON recent.id=msg.id
            WHERE (%s::bigint IS NULL OR msg.id < %s)
            ORDER BY msg.id DESC
            LIMIT %s
        """, (tenant, owner, before, before, CONVERSATION_PAGE_SIZE + 1)).fetchall()
    page = rows[:CONVERSATION_PAGE_SIZE]
    return {
        "conversations": [{key: value for key, value in row.items() if key != "id"} for row in page],
        "next_before": str(page[-1]["id"]) if len(rows) > CONVERSATION_PAGE_SIZE else None,
    }


def list_messages(tenant: str, owner: str, conversation_id: uuid.UUID, before: int | None = None):
    with connection() as conn:
        rows = conn.execute("""
            SELECT id, role, content, created_at
            FROM chat_messages
            WHERE tenant_id=%s AND owner_sub=%s AND conversation_id=%s
              AND (%s::bigint IS NULL OR id < %s)
            ORDER BY id DESC
            LIMIT %s
        """, (tenant, owner, conversation_id, before, before, MESSAGE_PAGE_SIZE + 1)).fetchall()
    page = rows[:MESSAGE_PAGE_SIZE]
    return {
        "messages": [{key: value for key, value in row.items() if key != "id"} for row in reversed(page)],
        "next_before": str(page[-1]["id"]) if len(rows) > MESSAGE_PAGE_SIZE else None,
    }
