"""Read-only access to the Immich Postgres database through a `psql` command.

All queries in this project are fixed strings (no user input is ever interpolated). The default command opens the
session with default_transaction_read_only=on, so even a bad query could not write.
"""
from __future__ import annotations

import os
import subprocess

from .config import psql_command

READ_ONLY_ENV = {"PGOPTIONS": "-c default_transaction_read_only=on"}


def query(sql: str) -> list[list[str]]:
    """Run one SELECT/WITH query, return rows as lists of strings (tab separated psql output)."""
    head = sql.lstrip().lower()
    if not head.startswith(("select", "with")):
        raise ValueError("only SELECT queries are allowed")
    cmd = psql_command() + ["-X", "-At", "-F", "\t", "-c", sql]
    env = dict(os.environ, **READ_ONLY_ENV)
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
    except FileNotFoundError:
        raise SystemExit(f"cannot run {cmd[0]!r}; check PSQL_CMD")
    if res.returncode != 0:
        raise SystemExit("database query failed: " + res.stderr.strip()[:300])
    return [line.split("\t") for line in res.stdout.splitlines()]
