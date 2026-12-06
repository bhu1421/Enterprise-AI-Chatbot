
-- ============================================================
-- 1. DOCUMENTS TABLE
-- ============================================================
-- Stores document metadata, tenant ownership, access control,
-- S3 storage location, processing status, and version information.
-- ============================================================

CREATE TABLE IF NOT EXISTS documents (
    id              uuid PRIMARY KEY,
    tenant_id       text NOT NULL,
    title           text NOT NULL,
    owner_sub       text NOT NULL,
    allowed_groups  text[] NOT NULL,
    s3_key          text NOT NULL UNIQUE,
    status          text NOT NULL CHECK (
                        status IN (
                            'pending',
                            'processing',
                            'ready',
                            'failed',
                            'retired'
                        )
                    ),
    current_version integer NOT NULL DEFAULT 1,
    created_at      timestamptz NOT NULL DEFAULT now()
);

-- Index for tenant-based document filtering and status queries.
CREATE INDEX IF NOT EXISTS documents_acl_idx
    ON documents(tenant_id, status);


-- ============================================================
-- 2. FEEDBACK TABLE
-- ============================================================
-- Stores user feedback associated with a tenant.
-- Ratings are restricted to values between -1 and 1.
-- ============================================================

CREATE TABLE IF NOT EXISTS feedback (
    id          bigserial PRIMARY KEY,
    tenant_id   text NOT NULL,
    actor       text NOT NULL,
    rating      integer NOT NULL CHECK (
                    rating BETWEEN -1 AND 1
                ),
    note        text NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);


-- ============================================================
-- 3. AUDIT EVENTS TABLE
-- ============================================================
-- Records system and user actions for auditing and tracking.
-- Event details are stored in JSONB format.
-- ============================================================

CREATE TABLE IF NOT EXISTS audit_events (
    id          bigserial PRIMARY KEY,
    actor       text NOT NULL,
    tenant_id   text NOT NULL,
    action      text NOT NULL,
    detail      jsonb NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);

-- Index for retrieving tenant-specific audit events,
-- ordered by creation time (newest first).
CREATE INDEX IF NOT EXISTS audit_tenant_time
    ON audit_events(tenant_id, created_at DESC);


-- ============================================================
-- 4. CHAT MESSAGES TABLE
-- ============================================================
-- Saved conversations in PostgreSQL.
--
-- Stores tenant-specific conversation messages,
-- including conversation ID, message role, and content.
-- ============================================================

CREATE TABLE IF NOT EXISTS chat_messages (
    id              bigserial PRIMARY KEY,
    tenant_id       text NOT NULL,
    conversation_id uuid NOT NULL,
    role            text NOT NULL CHECK (
                        role IN ('user', 'assistant')
                    ),
    content         text NOT NULL,
    created_at      timestamptz NOT NULL DEFAULT now()
);

-- Existing anonymous messages have no owner and cannot be reopened by an account.
ALTER TABLE chat_messages ADD COLUMN IF NOT EXISTS owner_sub text;
CREATE INDEX IF NOT EXISTS chat_messages_owner_idx
    ON chat_messages(tenant_id, owner_sub, conversation_id, id DESC);

ALTER TABLE chat_messages ADD COLUMN IF NOT EXISTS sources jsonb NOT NULL DEFAULT '[]'::jsonb;
ALTER TABLE feedback ADD COLUMN IF NOT EXISTS answer_id bigint REFERENCES chat_messages(id) ON DELETE SET NULL;
ALTER TABLE feedback ADD COLUMN IF NOT EXISTS superseded boolean NOT NULL DEFAULT false;
-- Keep earlier votes for record retention while counting only the latest linked vote.
WITH ranked AS (
    SELECT id, row_number() OVER (PARTITION BY tenant_id, actor, answer_id ORDER BY id DESC) AS vote_order
    FROM feedback WHERE answer_id IS NOT NULL AND NOT superseded
)
UPDATE feedback SET superseded=true FROM ranked
WHERE feedback.id=ranked.id AND ranked.vote_order > 1;
CREATE UNIQUE INDEX IF NOT EXISTS feedback_current_vote_idx
    ON feedback(tenant_id, actor, answer_id) WHERE NOT superseded;
CREATE INDEX IF NOT EXISTS feedback_answer_idx ON feedback(answer_id) WHERE answer_id IS NOT NULL;

-- Keep legacy report rows when chat messages are deleted.
ALTER TABLE IF EXISTS answer_reports DROP CONSTRAINT IF EXISTS answer_reports_answer_id_fkey;

CREATE TABLE IF NOT EXISTS auth_users (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    username text NOT NULL UNIQUE,
    password_salt bytea NOT NULL,
    password_hash bytea NOT NULL,
    is_admin boolean NOT NULL DEFAULT false,
    enabled boolean NOT NULL DEFAULT true
);

CREATE TABLE IF NOT EXISTS auth_sessions (
    token_hash bytea PRIMARY KEY,
    user_id uuid NOT NULL REFERENCES auth_users(id) ON DELETE CASCADE,
    expires_at timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS auth_sessions_expiry_idx ON auth_sessions(expires_at);

CREATE TABLE IF NOT EXISTS auth_attempts (
    client_ip text PRIMARY KEY,
    window_start timestamptz NOT NULL,
    attempts integer NOT NULL
);
CREATE INDEX IF NOT EXISTS auth_attempts_window_idx ON auth_attempts(window_start);
