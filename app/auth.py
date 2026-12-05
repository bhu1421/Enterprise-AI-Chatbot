import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from psycopg.errors import UniqueViolation

from app.db import audit, connection

router = APIRouter(prefix="/api/auth", tags=["authentication"])
SESSION_SECONDS = 8 * 60 * 60
WORKSPACE = "demo-workspace"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
USERNAME_REQUIREMENTS = "Use 3 to 64 letters, digits, dots, hyphens or underscores, starting with a letter or digit."
PASSWORD_REQUIREMENTS = "Use a password with 8 to 256 printable characters."


@dataclass(frozen=True)
class Principal:
    subject: str
    username: str
    admin: bool
    tenant: str = WORKSPACE
    groups: tuple[str, ...] = ("workspace",)


def normalize_username(username: str) -> str:
    return username.strip().lower()


def valid_username(username: str) -> bool:
    return re.fullmatch(r"[a-z0-9][a-z0-9._-]{2,63}", username) is not None


def valid_password(password: str) -> bool:
    return 8 <= len(password) <= 256 and password.isprintable()


def password_digest(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=3, maxmem=64 * 1024**2)


def new_password_hash(password: str) -> tuple[bytes, bytes]:
    salt = secrets.token_bytes(16)
    return salt, password_digest(password, salt)


def create_account(conn, username: str, password: str, *, is_admin: bool = False):
    salt, digest = new_password_hash(password)
    return conn.execute(
        """INSERT INTO auth_users(username, password_salt, password_hash, is_admin)
           VALUES (%s, %s, %s, %s) RETURNING id""",
        (username, salt, digest, is_admin),
    ).fetchone()["id"]


def session_digest(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


def cookie_name(request: Request) -> str:
    return "__Host-atlas_session" if request.url.scheme == "https" else "atlas_local_session"


def require_same_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    if origin is not None and origin != str(request.base_url).rstrip("/"):
        raise HTTPException(403, "Request origin is not allowed")


def session_token(request: Request) -> str | None:
    if request.url.scheme != "https" and request.url.hostname not in LOCAL_HOSTS:
        return None
    token = request.cookies.get(cookie_name(request), "")
    return token if re.fullmatch(r"[A-Za-z0-9_-]{43}", token) else None


def optional_principal(request: Request) -> Principal | None:
    token = session_token(request)
    if not token:
        return None
    with connection() as conn:
        row = conn.execute(
            """SELECT u.id, u.username, u.is_admin FROM auth_sessions s
               JOIN auth_users u ON u.id = s.user_id
               WHERE s.token_hash = %s AND s.expires_at > now() AND u.enabled""",
            (session_digest(token),),
        ).fetchone()
    return Principal(str(row["id"]), row["username"], row["is_admin"]) if row else None


def principal(request: Request, user: Principal | None = Depends(optional_principal)) -> Principal:
    if not user:
        raise HTTPException(401, "Sign in to continue")
    if request.method not in {"GET", "HEAD", "OPTIONS"}:
        require_same_origin(request)
    return user


def admin_principal(user: Principal = Depends(principal)) -> Principal:
    if not user.admin:
        raise HTTPException(403, "Admin only")
    return user


@router.post("/members", status_code=201)
def create_member(body: dict, admin: Principal = Depends(admin_principal)):
    entered_username, password = body.get("username"), body.get("password")
    username = normalize_username(entered_username) if isinstance(entered_username, str) else ""
    if not valid_username(username):
        raise HTTPException(400, USERNAME_REQUIREMENTS)
    if not isinstance(password, str) or not valid_password(password):
        raise HTTPException(400, PASSWORD_REQUIREMENTS)

    try:
        with connection() as conn:
            user_id = create_account(conn, username, password)
            audit(conn, admin.subject, admin.tenant, "member_created", {"user_id": str(user_id)})
    except UniqueViolation:
        raise HTTPException(409, "That Atlas username already exists.") from None
    return {"username": username}


@router.post("/login")
def login(body: dict, request: Request, response: Response):
    require_same_origin(request)
    secure = request.url.scheme == "https"
    if not secure and request.url.hostname not in LOCAL_HOSTS:
        raise HTTPException(403, "Sign-in requires HTTPS")

    username, password = body.get("username"), body.get("password")
    if not isinstance(username, str) or not isinstance(password, str):
        raise HTTPException(400, "Enter a username and password")
    username = normalize_username(username)
    if not valid_username(username) or not 1 <= len(password) <= 256 or not password.isprintable():
        raise HTTPException(401, "Invalid username or password")

    ip = request.client.host if request.client else "unknown"
    with connection() as conn:
        attempts = conn.execute(
            """INSERT INTO auth_attempts(client_ip, window_start, attempts) VALUES (%s, now(), 1)
               ON CONFLICT (client_ip) DO UPDATE SET
                   attempts = CASE WHEN auth_attempts.window_start < now() - interval '1 minute'
                                   THEN 1 ELSE LEAST(auth_attempts.attempts + 1, 11) END,
                   window_start = CASE WHEN auth_attempts.window_start < now() - interval '1 minute'
                                       THEN now() ELSE auth_attempts.window_start END
               RETURNING attempts""",
            (ip,),
        ).fetchone()["attempts"]
        row = conn.execute(
            "SELECT id, password_salt, password_hash FROM auth_users WHERE username = %s AND enabled",
            (username,),
        ).fetchone() if attempts <= 10 else None
    if attempts > 10:
        raise HTTPException(429, "Too many sign-in attempts. Try again shortly.", headers={"Retry-After": "60"})

    digest = password_digest(password, row["password_salt"] if row else bytes(16))
    if not row or not hmac.compare_digest(digest, row["password_hash"]):
        raise HTTPException(401, "Invalid username or password")

    token = secrets.token_urlsafe(32)
    previous_token = session_token(request)
    with connection() as conn:
        # A concurrent password reset must revoke this session or prevent it from being created.
        account = conn.execute(
            "SELECT id FROM auth_users WHERE id=%s AND password_hash=%s AND enabled FOR SHARE",
            (row["id"], digest),
        ).fetchone()
        if account is None:
            raise HTTPException(401, "Invalid username or password")
        conn.execute("DELETE FROM auth_sessions WHERE expires_at <= now()")
        conn.execute("DELETE FROM auth_attempts WHERE window_start < now() - interval '1 day'")
        if previous_token:
            conn.execute("DELETE FROM auth_sessions WHERE token_hash = %s", (session_digest(previous_token),))
        conn.execute(
            "INSERT INTO auth_sessions(token_hash, user_id, expires_at) VALUES (%s, %s, now() + %s * interval '1 second')",
            (session_digest(token), row["id"], SESSION_SECONDS),
        )
    response.set_cookie(cookie_name(request), token, max_age=SESSION_SECONDS, httponly=True, secure=secure, samesite="strict")
    response.headers["Cache-Control"] = "no-store"
    return {"signed_in": True}


@router.post("/logout", status_code=204)
def logout(request: Request):
    require_same_origin(request)
    token = session_token(request)
    if token:
        with connection() as conn:
            conn.execute("DELETE FROM auth_sessions WHERE token_hash = %s", (session_digest(token),))
    response = Response(status_code=204, headers={"Cache-Control": "no-store"})
    response.delete_cookie(cookie_name(request), httponly=True, secure=request.url.scheme == "https", samesite="strict")
    return response
