# MyPocketAI - password protection for the web page
#
# How passwords are stored:
#   We never save the password itself. We save a HASH: a scrambled
#   fingerprint made with scrypt, an algorithm that is deliberately slow
#   and can't be reversed. To log in, the typed password is hashed the
#   same way and the two fingerprints are compared. If someone copied
#   data/auth.json, they still wouldn't know the password.
#
# Brute-force protection:
#   After MAX_FAILURES wrong passwords in a row, logins are refused for
#   LOCKOUT_SECONDS, even with the right password. This stops someone
#   trying thousands of guesses.
#
# The file lives in data/, which Git ignores.

import json
import secrets
import time

from werkzeug.security import check_password_hash, generate_password_hash

from mypocketai.photos import PROJECT_ROOT

AUTH_FILE = PROJECT_ROOT / "data" / "auth.json"
MIN_PASSWORD_LENGTH = 10
MAX_FAILURES = 5
LOCKOUT_SECONDS = 5 * 60

_failures = 0
_locked_until = 0.0


def _load():
    if AUTH_FILE.exists():
        return json.loads(AUTH_FILE.read_text(encoding="utf-8"))
    return {}


def is_configured():
    """True once a password has been set."""
    return "password_hash" in _load()


def set_password(password):
    """Save a new password (as a hash). Raises ValueError if it's too short."""
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Use at least {MIN_PASSWORD_LENGTH} characters.")
    data = _load()
    data["password_hash"] = generate_password_hash(password)
    # A new random secret signs login cookies. Changing it logs out every
    # device that was logged in with the old password.
    data["secret_key"] = secrets.token_hex(32)
    AUTH_FILE.parent.mkdir(parents=True, exist_ok=True)
    AUTH_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def secret_key():
    return _load()["secret_key"]


def seconds_locked():
    """How many seconds of lockout remain (0 if logins are allowed)."""
    return max(0, round(_locked_until - time.monotonic()))


def check_password(password):
    """True if the password is right. Counts failures and locks out guessers."""
    global _failures, _locked_until
    if seconds_locked():
        return False
    data = _load()
    if "password_hash" in data and check_password_hash(data["password_hash"], password):
        _failures = 0
        return True
    _failures += 1
    if _failures >= MAX_FAILURES:
        _failures = 0
        _locked_until = time.monotonic() + LOCKOUT_SECONDS
    return False


def reset_lockout():
    """Forget failed attempts (used by tests)."""
    global _failures, _locked_until
    _failures = 0
    _locked_until = 0.0
