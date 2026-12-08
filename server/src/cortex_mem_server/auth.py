"""Who may call the HTTP server, and as whom.

A caller presents a static bearer token. The server keeps only its SHA-256
hash, with the user it belongs to, its kind and its scopes (`api_tokens`).
Which team a user is in, which repositories a team owns and their default
scopes come from a relations file (TOML), so moving someone between teams
takes effect without new tokens.

Kinds and the scopes each may hold:

    agent  memory:read, memory:write:personal, memory:write:team
    human  the above, memory:retract, memory:admin
    ci     memory:signal:approve

Tokens alone cannot tell a person from an agent running in that person's
shell: whoever holds a token acts as its user. So retracting and deleting
are given only to human tokens, and keeping those out of an agent's reach is
the operator's job.
"""

import hashlib
import logging
import os
import secrets
import threading
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Literal, Protocol, cast, get_args

from mcp.server.auth.provider import AccessToken

from cortex_mem.contract import Scope

log = logging.getLogger("cortex_mem_server.auth")

Kind = Literal["agent", "human", "ci"]

READ = "memory:read"
WRITE_PERSONAL = "memory:write:personal"
WRITE_TEAM = "memory:write:team"
RETRACT = "memory:retract"
ADMIN = "memory:admin"
APPROVE = "memory:signal:approve"

ALLOWED: Mapping[Kind, frozenset[str]] = {
    "agent": frozenset({READ, WRITE_PERSONAL, WRITE_TEAM}),
    "human": frozenset({READ, WRITE_PERSONAL, WRITE_TEAM, RETRACT, ADMIN}),
    "ci": frozenset({APPROVE}),
}
DEFAULT_SCOPES: Mapping[Kind, tuple[str, ...]] = {
    "agent": (READ, WRITE_PERSONAL, WRITE_TEAM),
    "human": (READ, WRITE_PERSONAL, WRITE_TEAM),
    "ci": (APPROVE,),
}
# A static token does not expire with an IdP session, so it expires on its own.
DEFAULT_EXPIRY_DAYS: Mapping[Kind, int] = {"agent": 30, "human": 90, "ci": 90}
_PREFIX: Mapping[Kind, str] = {"agent": "dure_agt_", "human": "dure_usr_", "ci": "dure_ci_"}


def kind_of(value: str) -> Kind:
    if value not in get_args(Kind):
        raise ValueError(f"kind must be one of {', '.join(get_args(Kind))}, got {value!r}")
    return cast(Kind, value)


def check_scopes(kind: Kind, scopes: Iterable[str]) -> tuple[str, ...]:
    """The scopes, sorted, if a token of this kind may hold them all."""
    scopes = tuple(sorted(set(scopes)))
    if not scopes:
        raise ValueError("a token needs at least one scope")
    refused = [s for s in scopes if s not in ALLOWED[kind]]
    if refused:
        raise ValueError(f"a {kind} token may not hold {', '.join(refused)}")
    return scopes


def write_limit(scopes: Iterable[str]) -> Scope | None:
    """The widest scope these scopes may write, or None when they may not write."""
    scopes = set(scopes)
    if WRITE_TEAM in scopes:
        return "team"
    if WRITE_PERSONAL in scopes:
        return "personal"
    return None


def hash_token(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


@dataclass(frozen=True)
class TokenRecord:
    id: str
    user: str
    kind: Kind
    scopes: tuple[str, ...]
    created_by: str
    created_at: datetime
    expires_at: datetime | None = None
    last_used_at: datetime | None = None
    revoked_at: datetime | None = None
    revoked_by: str | None = None
    note: str = ""

    def usable(self, now: datetime) -> bool:
        return self.revoked_at is None and (self.expires_at is None or now < self.expires_at)


class TokenStore(Protocol):
    def add(self, record: TokenRecord, token_hash: str) -> None: ...
    def find(self, token_hash: str) -> TokenRecord | None: ...
    def touch(self, id: str, at: datetime) -> None: ...
    def revoke(self, id: str, by: str, at: datetime) -> bool: ...
    def list(self, user: str | None = None) -> list[TokenRecord]: ...


class MemoryTokenStore:
    """For tests."""

    def __init__(self) -> None:
        self._rows: dict[str, tuple[str, TokenRecord]] = {}

    def add(self, record: TokenRecord, token_hash: str) -> None:
        if record.id in self._rows or any(h == token_hash for h, _ in self._rows.values()):
            raise ValueError("token already stored")
        self._rows[record.id] = (token_hash, record)

    def find(self, token_hash: str) -> TokenRecord | None:
        return next((r for h, r in self._rows.values() if secrets.compare_digest(h, token_hash)), None)

    def touch(self, id: str, at: datetime) -> None:
        h, r = self._rows[id]
        self._rows[id] = (h, replace(r, last_used_at=at))

    def revoke(self, id: str, by: str, at: datetime) -> bool:
        if id not in self._rows or self._rows[id][1].revoked_at is not None:
            return False
        h, r = self._rows[id]
        self._rows[id] = (h, replace(r, revoked_at=at, revoked_by=by))
        return True

    def list(self, user: str | None = None) -> list[TokenRecord]:
        rows = [r for _, r in self._rows.values() if user is None or r.user == user]
        return sorted(rows, key=lambda r: (r.created_at, r.id))


_COLUMNS = "id, user_id, kind, scopes, created_by, created_at, expires_at, last_used_at, revoked_at, revoked_by, note"


class PostgresTokenStore:
    """`api_tokens` in the server's PostgreSQL database. Times are stored as
    ISO text, like the rest of the store, so they come back exactly."""

    def __init__(self, url: str) -> None:
        import psycopg

        self._con = psycopg.connect(url, autocommit=True)
        self._lock = threading.Lock()  # one connection, used from the server's worker threads
        self._con.execute(
            "CREATE TABLE IF NOT EXISTS api_tokens ("
            " id text PRIMARY KEY, token_hash text NOT NULL UNIQUE, user_id text NOT NULL,"
            " kind text NOT NULL, scopes text NOT NULL, created_by text NOT NULL, created_at text NOT NULL,"
            " expires_at text, last_used_at text, revoked_at text, revoked_by text, note text NOT NULL DEFAULT '')"
        )

    def close(self) -> None:
        self._con.close()

    @staticmethod
    def _row(row: tuple[Any, ...]) -> TokenRecord:
        id, user, kind, scopes, created_by, created_at, expires_at, last_used_at, revoked_at, revoked_by, note = row

        def at(value: str | None) -> datetime | None:
            return None if value is None else datetime.fromisoformat(value)

        return TokenRecord(
            id=id, user=user, kind=kind_of(kind), scopes=tuple(scopes.split()), created_by=created_by,
            created_at=datetime.fromisoformat(created_at), expires_at=at(expires_at),
            last_used_at=at(last_used_at), revoked_at=at(revoked_at), revoked_by=revoked_by, note=note,
        )

    def add(self, record: TokenRecord, token_hash: str) -> None:
        def iso(value: datetime | None) -> str | None:
            return None if value is None else value.isoformat()

        with self._lock:
            self._con.execute(
                f"INSERT INTO api_tokens (token_hash, {_COLUMNS}) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (token_hash, record.id, record.user, record.kind, " ".join(record.scopes), record.created_by,
                 record.created_at.isoformat(), iso(record.expires_at), iso(record.last_used_at),
                 iso(record.revoked_at), record.revoked_by, record.note),
            )

    def find(self, token_hash: str) -> TokenRecord | None:
        with self._lock:
            row = self._con.execute(f"SELECT {_COLUMNS} FROM api_tokens WHERE token_hash = %s", (token_hash,)).fetchone()
        return None if row is None else self._row(row)

    def touch(self, id: str, at: datetime) -> None:
        with self._lock:
            self._con.execute("UPDATE api_tokens SET last_used_at = %s WHERE id = %s", (at.isoformat(), id))

    def revoke(self, id: str, by: str, at: datetime) -> bool:
        with self._lock:
            cur = self._con.execute(
                "UPDATE api_tokens SET revoked_at = %s, revoked_by = %s WHERE id = %s AND revoked_at IS NULL",
                (at.isoformat(), by, id),
            )
        return cur.rowcount == 1

    def list(self, user: str | None = None) -> list[TokenRecord]:
        with self._lock:
            if user is None:
                rows = self._con.execute(f"SELECT {_COLUMNS} FROM api_tokens ORDER BY created_at, id").fetchall()
            else:
                rows = self._con.execute(
                    f"SELECT {_COLUMNS} FROM api_tokens WHERE user_id = %s ORDER BY created_at, id", (user,)
                ).fetchall()
        return [self._row(r) for r in rows]


def issue(
    store: TokenStore,
    user: str,
    kind: Kind,
    created_by: str,
    now: datetime,
    scopes: Iterable[str] | None = None,
    expires_days: int | None = None,
    note: str = "",
) -> tuple[str, TokenRecord]:
    """A new token and its record. The raw token is returned once and never stored."""
    if not user.strip():
        raise ValueError("a token needs a user")
    scopes = check_scopes(kind, DEFAULT_SCOPES[kind] if scopes is None else scopes)
    days = DEFAULT_EXPIRY_DAYS[kind] if expires_days is None else expires_days
    if days < 1:
        raise ValueError("expires_days must be at least 1")
    raw = _PREFIX[kind] + secrets.token_urlsafe(32)
    record = TokenRecord(
        id=secrets.token_hex(8), user=user.strip(), kind=kind, scopes=scopes, created_by=created_by,
        created_at=now, expires_at=now + timedelta(days=days), note=note,
    )
    store.add(record, hash_token(raw))
    return raw, record


class StaticTokenVerifier:
    """The MCP SDK's TokenVerifier over a TokenStore."""

    def __init__(self, store: TokenStore, clock=lambda: datetime.now(UTC)) -> None:
        self.store = store
        self.clock = clock

    def lookup(self, raw: str) -> TokenRecord | None:
        """The token's record when it may be used now, else None."""
        if not raw:
            return None
        record = self.store.find(hash_token(raw))
        now = self.clock()
        if record is None or not record.usable(now):
            return None
        try:
            self.store.touch(record.id, now)
        except Exception:
            log.exception("could not record the use of token %s", record.id)
        return record

    async def verify_token(self, token: str) -> AccessToken | None:
        import anyio.to_thread

        record = await anyio.to_thread.run_sync(self.lookup, token)
        if record is None:
            return None
        return AccessToken(
            token=token, client_id=record.id, scopes=list(record.scopes), subject=record.user,
            expires_at=None if record.expires_at is None else int(record.expires_at.timestamp()),
            claims={"kind": record.kind},
        )


@dataclass(frozen=True)
class Relations:
    """Teams, the repositories they own and repository default scopes.

        [teams.payments]
        members = ["alice@acme.com", "bob@acme.com"]
        repos = ["acme/api", "acme/billing-*"]

        [repo_defaults]          # fnmatch pattern = scope, first match wins
        "acme/*" = "team"

    One person is in one team. Someone in no team may only keep personal
    records. A repository the caller's team does not own gets the personal
    default, whatever repo_defaults says: naming another team's repo must not
    widen what the caller writes.
    """

    teams: Mapping[str, frozenset[str]] = field(default_factory=dict)
    repos: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    repo_defaults: tuple[tuple[str, Scope], ...] = ()

    @classmethod
    def parse(cls, text: str) -> "Relations":
        data = tomllib.loads(text)
        unknown = set(data) - {"teams", "repo_defaults"}
        if unknown:
            raise ValueError(f"unknown sections in the relations file: {', '.join(sorted(unknown))}")
        teams: dict[str, frozenset[str]] = {}
        repos: dict[str, tuple[str, ...]] = {}
        seen: dict[str, str] = {}
        for name, team in data.get("teams", {}).items():
            members = frozenset(str(m).strip() for m in team.get("members", []))
            for member in members:
                if member in seen:
                    raise ValueError(f"{member} is in teams {seen[member]} and {name}; one person is in one team")
                seen[member] = name
            teams[name] = members
            repos[name] = tuple(str(r) for r in team.get("repos", []))
        defaults: tuple[tuple[str, Scope], ...] = tuple(
            (str(p), _scope(s)) for p, s in data.get("repo_defaults", {}).items()
        )
        return cls(teams, repos, defaults)

    def team_of(self, user: str) -> str | None:
        return next((name for name, members in self.teams.items() if user in members), None)

    def owns(self, team: str | None, repo: str | None) -> bool:
        return bool(team and repo) and any(fnmatchcase(cast(str, repo), p) for p in self.repos.get(cast(str, team), ()))


def _scope(value: object) -> Scope:
    if value not in get_args(Scope):
        raise ValueError(f"unknown scope: {value!r}")
    return cast(Scope, value)


class RelationsFile:
    """A relations file, read again when it changes. A change that does not
    parse is logged and the last good one is kept; a file that cannot be read
    at all refuses every request, since no one's team can be known."""

    def __init__(self, path: str | os.PathLike[str], check_every: float = 60.0, clock=None) -> None:
        import time

        self.path = Path(path)
        self.check_every = check_every
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._stamp = self.path.stat().st_mtime_ns
        self._relations = Relations.parse(self.path.read_text())  # a bad file stops the server at start
        self._checked = self._clock()

    def current(self) -> Relations:
        with self._lock:
            if self._clock() - self._checked < self.check_every:
                return self._relations
            self._checked = self._clock()
            stamp = self.path.stat().st_mtime_ns  # an unreadable file raises: the request is refused
            if stamp != self._stamp:
                try:
                    self._relations = Relations.parse(self.path.read_text())
                except (ValueError, tomllib.TOMLDecodeError):
                    log.exception("the relations file %s changed but does not parse; keeping the last good one", self.path)
                self._stamp = stamp
            return self._relations


def unteamed(user: str) -> str:
    """The team value of someone in no team: theirs alone, so team-scoped
    records of two such people never meet."""
    return f"~{user}"
