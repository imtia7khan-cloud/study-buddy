import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

SESSION_COOKIE = "sb_session"
SESSION_MAX_AGE_SECONDS = 7 * 24 * 60 * 60
PASSWORD_ITERATIONS = 260_000
SECRET_KEY = os.getenv("SECRET_KEY") or os.getenv("ADMIN_API_KEY") or "study-buddy-dev-secret"


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PASSWORD_ITERATIONS,
    )
    return (
        f"pbkdf2_sha256${PASSWORD_ITERATIONS}$"
        f"{base64.urlsafe_b64encode(salt).decode()}$"
        f"{base64.urlsafe_b64encode(digest).decode()}"
    )


def verify_password(password: str, encoded: Optional[str]) -> bool:
    if not encoded:
        return False

    try:
        algorithm, iterations, salt, digest = encoded.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False

        new_digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            base64.urlsafe_b64decode(salt.encode()),
            int(iterations),
        )
        return hmac.compare_digest(
            base64.urlsafe_b64encode(new_digest).decode(),
            digest,
        )
    except Exception:
        return False


def create_session_token(user_id: int) -> str:
    payload = {
        "uid": user_id,
        "exp": int(time.time()) + SESSION_MAX_AGE_SECONDS,
    }
    body = base64.urlsafe_b64encode(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
    ).decode("utf-8").rstrip("=")
    signature = hmac.new(SECRET_KEY.encode("utf-8"), body.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{body}.{signature}"


def read_session_token(token: Optional[str]) -> Optional[int]:
    if not token or "." not in token:
        return None

    body, signature = token.rsplit(".", 1)
    expected = hmac.new(SECRET_KEY.encode("utf-8"), body.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, signature):
        return None

    try:
        padded = body + ("=" * (-len(body) % 4))
        payload = json.loads(base64.urlsafe_b64decode(padded.encode("utf-8")))
    except Exception:
        return None

    if int(payload.get("exp", 0)) < int(time.time()):
        return None

    return int(payload["uid"])
