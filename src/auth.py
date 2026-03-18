"""
auth.py
-------
Enhanced authentication module for the DataNova dashboard.

Features
--------
- Email-based registration with validation
- Account type: Personal / Business
- OTP (one-time password) verification
- Google OAuth 2.0 sign-in
- SHA-256 password hashing
- All data stored in SQLite (data/datanova.db)
"""

from __future__ import annotations

import hashlib
import logging
import random
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlencode

import requests

logger = logging.getLogger(__name__)

_DEFAULT_DB = "data/datanova.db"

# ── Email regex (RFC-5322 simplified) ─────────────────────────────────────────
_EMAIL_RE = re.compile(
    r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$"
)

# ── Google OAuth endpoints ────────────────────────────────────────────────────
_GOOGLE_AUTH_URL  = "https://accounts.google.com/o/oauth2/v2/auth"
_GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
_GOOGLE_USERINFO  = "https://www.googleapis.com/oauth2/v3/userinfo"
_GOOGLE_SCOPES    = "openid email profile"


class AuthManager:
    """SQLite-backed authentication with email, OTP, and Google OAuth."""

    def __init__(self, db_path: str = _DEFAULT_DB) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._pending_otps: Dict[str, str] = {}  # email → OTP (in-memory)
        logger.info("AuthManager initialised (db=%s).", db_path)

    # ------------------------------------------------------------------
    # Database
    # ------------------------------------------------------------------
    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._conn() as c:
            c.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    username      TEXT    UNIQUE NOT NULL,
                    email         TEXT    UNIQUE,
                    password_hash TEXT,
                    account_type  TEXT    DEFAULT 'student',
                    auth_method   TEXT    DEFAULT 'local',
                    verified      INTEGER DEFAULT 0,
                    otp           TEXT,
                    display_name  TEXT,
                    avatar_url    TEXT,
                    created_at    TEXT    NOT NULL
                )
            """)
            c.commit()

    # ------------------------------------------------------------------
    # Email / password registration
    # ------------------------------------------------------------------
    def register(
        self,
        username: str,
        email: str,
        password: str,
        account_type: str = "student",
    ) -> Tuple[bool, str]:
        username = username.strip().lower()
        email = email.strip().lower()

        if not username:
            return False, "Username cannot be empty."
        if not _EMAIL_RE.match(email):
            return False, "Please enter a valid email address."
        if len(password) < 4:
            return False, "Password must be at least 4 characters."
        if account_type not in ("student", "business"):
            return False, "Account type must be 'student' or 'business'."

        try:
            with self._conn() as c:
                c.execute(
                    """INSERT INTO users
                       (username, email, password_hash, account_type,
                        auth_method, verified, display_name, created_at)
                       VALUES (?, ?, ?, ?, 'local', 0, ?, ?)""",
                    (
                        username,
                        email,
                        self._hash(password),
                        account_type,
                        username.title(),
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    ),
                )
                c.commit()
        except sqlite3.IntegrityError as e:
            if "username" in str(e).lower():
                return False, f"Username '{username}' is already taken."
            return False, f"Email '{email}' is already registered."

        logger.info("Registered user '%s' (%s, %s).", username, email, account_type)
        return True, f"Account created for '{username}'!"

    # ------------------------------------------------------------------
    # Email / password login
    # ------------------------------------------------------------------
    def login(self, username: str, password: str) -> Tuple[bool, str]:
        username = username.strip().lower()
        with self._conn() as c:
            row = c.execute(
                "SELECT password_hash, verified, display_name FROM users WHERE username = ?",
                (username,),
            ).fetchone()

        if row is None:
            return False, "Username not found. Please register first."
        if row["password_hash"] is None:
            return False, "This account uses Google Sign-In. Please use the Google button."
        if row["password_hash"] != self._hash(password):
            return False, "Incorrect password."

        logger.info("User '%s' logged in.", username)
        return True, f"Welcome back, {row['display_name'] or username}!"

    # ------------------------------------------------------------------
    # OTP verification
    # ------------------------------------------------------------------
    def generate_otp(self, email: str) -> str:
        """Generate a 6-digit OTP for the given email and store in DB."""
        otp = f"{random.randint(100000, 999999)}"
        email = email.strip().lower()
        with self._conn() as c:
            c.execute("UPDATE users SET otp = ? WHERE email = ?", (otp, email))
            c.commit()
        logger.info("OTP generated for '%s'.", email)
        return otp

    def verify_otp(self, email: str, otp: str) -> Tuple[bool, str]:
        """Verify the OTP from DB and mark the user as verified."""
        email = email.strip().lower()
        
        with self._conn() as c:
            row = c.execute("SELECT otp FROM users WHERE email = ?", (email,)).fetchone()
            
        if not row or not row["otp"]:
            return False, "No OTP was generated for this email. Please request a new one."
            
        if otp.strip() != row["otp"]:
            return False, "Incorrect OTP. Please try again."

        # Mark verified and clear OTP in DB
        with self._conn() as c:
            c.execute("UPDATE users SET verified = 1, otp = NULL WHERE email = ?", (email,))
            c.commit()
            
        logger.info("Email '%s' verified.", email)
        return True, "Email verified successfully!"

    def is_verified(self, username: str) -> bool:
        with self._conn() as c:
            row = c.execute(
                "SELECT verified FROM users WHERE username = ?",
                (username.strip().lower(),),
            ).fetchone()
        return bool(row and row["verified"])

    # ------------------------------------------------------------------
    # Google OAuth
    # ------------------------------------------------------------------
    @staticmethod
    def google_auth_url(
        client_id: str,
        redirect_uri: str,
        state: str = "datanova",
    ) -> str:
        """Build the Google OAuth consent URL."""
        params = {
            "client_id":     client_id,
            "redirect_uri":  redirect_uri,
            "response_type": "code",
            "scope":         _GOOGLE_SCOPES,
            "access_type":   "offline",
            "prompt":        "consent",
            "state":         state,
        }
        return f"{_GOOGLE_AUTH_URL}?{urlencode(params)}"

    @staticmethod
    def exchange_google_code(
        code: str,
        client_id: str,
        client_secret: str,
        redirect_uri: str,
    ) -> Optional[Dict[str, Any]]:
        """Exchange an authorization code for user info."""
        try:
            token_resp = requests.post(
                _GOOGLE_TOKEN_URL,
                data={
                    "code":          code,
                    "client_id":     client_id,
                    "client_secret": client_secret,
                    "redirect_uri":  redirect_uri,
                    "grant_type":    "authorization_code",
                },
                timeout=10,
            )
            tokens = token_resp.json()
            if "access_token" not in tokens:
                logger.error("Google token exchange failed: %s", tokens)
                return None

            info_resp = requests.get(
                _GOOGLE_USERINFO,
                headers={"Authorization": f"Bearer {tokens['access_token']}"},
                timeout=10,
            )
            return info_resp.json()
        except Exception as exc:
            logger.exception("Google OAuth error: %s", exc)
            return None

    def google_login_or_register(
        self,
        user_info: Dict[str, Any],
        account_type: str = "student",
    ) -> Tuple[bool, str, str]:
        """
        Login or auto-register a Google user.

        Returns (success, message, username).
        """
        email = user_info.get("email", "").strip().lower()
        name  = user_info.get("name", email.split("@")[0])
        pic   = user_info.get("picture", "")

        if not email:
            return False, "Could not retrieve email from Google.", ""

        # Check if already registered
        with self._conn() as c:
            row = c.execute("SELECT username FROM users WHERE email = ?", (email,)).fetchone()

        if row:
            username = row["username"]
            # Update avatar
            with self._conn() as c:
                c.execute(
                    "UPDATE users SET avatar_url = ?, display_name = ? WHERE email = ?",
                    (pic, name, email),
                )
                c.commit()
            logger.info("Google user '%s' logged in.", username)
            return True, f"Welcome back, {name}!", username

        # Auto-register
        username = email.split("@")[0].lower()
        # Handle duplicate usernames
        base = username
        counter = 1
        while True:
            with self._conn() as c:
                exists = c.execute(
                    "SELECT 1 FROM users WHERE username = ?", (username,)
                ).fetchone()
            if not exists:
                break
            username = f"{base}{counter}"
            counter += 1

        with self._conn() as c:
            c.execute(
                """INSERT INTO users
                   (username, email, password_hash, account_type,
                    auth_method, verified, display_name, avatar_url, created_at)
                   VALUES (?, ?, NULL, ?, 'google', 1, ?, ?, ?)""",
                (
                    username, email, account_type, name, pic,
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                ),
            )
            c.commit()

        logger.info("Google user '%s' auto-registered (%s).", username, email)
        return True, f"Welcome, {name}! Your account has been created.", username

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def get_user_info(self, username: str) -> Optional[Dict[str, Any]]:
        with self._conn() as c:
            row = c.execute(
                "SELECT username, email, account_type, auth_method, verified, "
                "display_name, avatar_url, created_at FROM users WHERE username = ?",
                (username.strip().lower(),),
            ).fetchone()
        return dict(row) if row else None

    def get_user_count(self) -> int:
        with self._conn() as c:
            row = c.execute("SELECT COUNT(*) FROM users").fetchone()
        return row[0] if row else 0

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _hash(password: str) -> str:
        salted = f"datanova:{password}:salt"
        return hashlib.sha256(salted.encode("utf-8")).hexdigest()
