#!/usr/bin/env python3
"""Secret-in-source scanner (§13.3.2 / §13 Security CI gate).

Scans every git-tracked text file for high-signal secret patterns (OpenAI keys,
AWS keys, private-key blocks, and a *populated* JWT_SECRET / password assignment)
and exits non-zero with the offending ``file:line`` if any are found. Runs in CI
on every PR; run locally with ``python -m scripts.check_no_secrets`` (or
``uv run python -m scripts.check_no_secrets``).

Scope: secrets must come from ``.env`` (git-ignored) or Docker secrets — never from
committed files. ``.env.example`` is allowed precisely because its values are empty;
this scanner flags an ``.env.example`` only if someone fills a value in.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

# (label, compiled pattern). Each pattern targets a *value*, not a mere mention.
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("OpenAI API key", re.compile(r"sk-(?:proj-)?[A-Za-z0-9_-]{20,}")),
    ("AWS access key id", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("Private key block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    # A populated secret assignment: KEY = "something". Empty (``=`` / ``=""``) is fine,
    # so the value group requires at least one non-space, non-quote character.
    (
        "Populated secret assignment",
        re.compile(
            r"""(?ix)
            \b(JWT_SECRET|REDIS_PASSWORD|POSTGRES_PASSWORD|SECRET_KEY|NEXTAUTH_SECRET)
            \s*[:=]\s*
            ["']?(?P<value>[^"'\s#][^"'\s#]{6,})["']?
            """
        ),
    ),
]

# Files where a literal secret-shaped token is legitimate (this scanner itself, the
# example env with intentionally-empty values, lockfiles with hashes).
_ALLOWLIST_SUFFIXES = ("uv.lock", "pnpm-lock.yaml", "package-lock.json")
_ALLOWLIST_NAMES = {"check_no_secrets.py"}
# Placeholder / documented-local-demo values that are not real secrets. The
# soft "populated assignment" pattern only fires on a value that does NOT start
# with one of these — the high-signal patterns (sk-/AKIA/PRIVATE KEY) ignore it.
# ``pathword`` is the §13.3.3 local-only demo password (committed by design);
# ``change…`` covers the .env.example placeholders.
_PLACEHOLDER = re.compile(
    r"(?i)^(change|your|placeholder|example|sample|dummy|test|xxx+|pathword|"
    r"secret|password|none|null|set[-_]|<|\$\{|\.\.\."
    # Code references (a kwarg/assignment reading from a variable, not a literal):
    # settings.x, os.environ, getenv(...), getattr(...), self.x, config.x, env.x.
    r"|settings|os|self|config|getenv|getattr|env|process)"
)
# A value that is a dotted Python identifier (e.g. ``settings.jwt_secret``) is a
# variable reference, never a literal secret.
_CODE_REF = re.compile(r"^[A-Za-z_][\w]*(\.[\w]+)+$")


def _tracked_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files"], capture_output=True, text=True, check=True
    ).stdout
    return [line for line in out.splitlines() if line.strip()]


def _is_allowlisted(path: str) -> bool:
    name = Path(path).name
    return name in _ALLOWLIST_NAMES or path.endswith(_ALLOWLIST_SUFFIXES)


def _scan_file(path: str) -> list[tuple[int, str, str]]:
    findings: list[tuple[int, str, str]] = []
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return findings  # binary / unreadable — skip.
    is_example_env = path.endswith(".env.example")
    for lineno, line in enumerate(text.splitlines(), start=1):
        for label, pattern in _PATTERNS:
            match = pattern.search(line)
            if not match:
                continue
            value = match.groupdict().get("value")
            if value is not None:
                # An empty .env.example is the whole point; only flag if populated.
                # A placeholder or a code reference (settings.x) is never a real secret.
                if _PLACEHOLDER.match(value) or _CODE_REF.match(value):
                    continue
                if is_example_env:
                    findings.append((lineno, label, line.strip()))
                    continue
            findings.append((lineno, label, line.strip()))
    return findings


def main() -> int:
    failures: list[str] = []
    for path in _tracked_files():
        if _is_allowlisted(path):
            continue
        for lineno, label, snippet in _scan_file(path):
            failures.append(f"{path}:{lineno}: {label}: {snippet[:120]}")

    if failures:
        print("Potential secrets found in tracked files:\n", file=sys.stderr)
        for failure in failures:
            print(f"  {failure}", file=sys.stderr)
        print(
            "\nSecrets must live in .env (git-ignored) or Docker secrets, never in "
            "committed files. If this is a false positive, refine scripts/check_no_secrets.py.",
            file=sys.stderr,
        )
        return 1

    print(f"No secrets found in {len(_tracked_files())} tracked files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
