"""Settings come from environment variables; a `.env` file in the working directory is read first (real env wins)."""
from __future__ import annotations

import os
import shlex
from pathlib import Path


def load_dotenv(path: str | os.PathLike | None = None) -> None:
    """Minimal KEY=VALUE parser. Does not override variables that are already set."""
    p = Path(path) if path else Path(".env")
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key.strip(), value)


def env_str(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "")
    try:
        return float(raw) if raw.strip() else default
    except ValueError:
        raise SystemExit(f"{name} must be a number, got {raw!r}")


def env_int(name: str, default: int) -> int:
    return int(env_float(name, default))


def data_dir() -> Path:
    return Path(env_str("DATA_DIR", "./data")).resolve()


def immich_url() -> str:
    return env_str("IMMICH_URL", "http://localhost:2283").rstrip("/")


def public_url() -> str:
    """Base URL used for links inside the report (what your browser uses)."""
    return env_str("IMMICH_PUBLIC_URL", immich_url()).rstrip("/")


def api_key() -> str:
    """API key from IMMICH_API_KEY or the file named by IMMICH_API_KEY_FILE. Never printed or logged."""
    key = env_str("IMMICH_API_KEY").strip()
    key_file = env_str("IMMICH_API_KEY_FILE")
    if not key and key_file:
        try:
            key = Path(key_file).read_text(encoding="utf-8").strip()
        except OSError as ex:
            raise SystemExit(f"cannot read IMMICH_API_KEY_FILE: {ex.strerror}")
    if not key:
        raise SystemExit("no API key: set IMMICH_API_KEY or IMMICH_API_KEY_FILE")
    return key


# Read-only is enforced at connection level for the default command; see README "Security".
DEFAULT_PSQL = ["docker", "exec", "-i", "-e", "PGOPTIONS=-c default_transaction_read_only=on",
                "immich_postgres", "psql", "-U", "postgres", "-d", "immich"]


def psql_command() -> list[str]:
    raw = env_str("PSQL_CMD")
    return shlex.split(raw) if raw.strip() else list(DEFAULT_PSQL)
