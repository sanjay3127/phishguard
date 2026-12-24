"""Account validation and PBKDF2-based password authentication."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
from pathlib import Path

from src.database import create_user, get_user_by_username

_HASH_NAME = "sha256"
_ITERATIONS = 310_000
_USERNAME = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def hash_password(password: str) -> str:
    if not isinstance(password, str) or len(password) < 10:
        raise ValueError("Password must contain at least 10 characters.")
    if len(password) > 1024:
        raise ValueError("Password must not exceed 1024 characters.")
    salt = secrets.token_bytes(16)
    derived = hashlib.pbkdf2_hmac(_HASH_NAME, password.encode("utf-8"), salt, _ITERATIONS)
    return f"pbkdf2_{_HASH_NAME}${_ITERATIONS}${salt.hex()}${derived.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, iterations, salt_hex, digest_hex = stored_hash.split("$", 3)
        if scheme != f"pbkdf2_{_HASH_NAME}":
            return False
        iteration_count = int(iterations)
        if not 100_000 <= iteration_count <= 1_000_000:
            return False
        derived = hashlib.pbkdf2_hmac(
            _HASH_NAME, password.encode("utf-8"), bytes.fromhex(salt_hex), iteration_count
        )
        return hmac.compare_digest(derived.hex(), digest_hex)
    except (AttributeError, TypeError, ValueError):
        return False


def register_user(
    db_path: str | Path, username: str, email: str, password: str, confirm_password: str
) -> int:
    username = username.strip()
    email = email.strip()
    if not _USERNAME.fullmatch(username):
        raise ValueError("Username must be 3–32 characters using letters, numbers, ., _ or -.")
    if len(email) > 254 or not _EMAIL.fullmatch(email):
        raise ValueError("Enter a valid email address.")
    if password != confirm_password:
        raise ValueError("Passwords do not match.")

    password_hash = hash_password(password)
    try:
        return create_user(db_path, username, email, password_hash)
    except sqlite3.IntegrityError as exc:
        raise ValueError("That username or email is already registered.") from exc


def login_user(db_path: str | Path, username: str, password: str) -> dict | None:
    user = get_user_by_username(db_path, username)
    if not user or not verify_password(password, user["password_hash"]):
        return None
    return {"id": user["id"], "username": user["username"], "email": user["email"]}
