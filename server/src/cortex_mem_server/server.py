"""cortex-mem MCP server (stdio). Turns tool calls into runtime calls:
tool arguments -> Caller + scope policy -> Runtime. Storage, delivery and
checks live in the runtime and the stores; the engine is picked by config.

Environment variables (only CORTEX_TEAM is required):
    CORTEX_TEAM          the user's team; the server refuses to start without it, since
                         records filed under the wrong team cannot be moved later
    CORTEX_DB_URL        postgresql://... : use PostgreSQL; its password is never printed
                         (default: unset, SQLite)
    CORTEX_DB_PATH       SQLite file, only without CORTEX_DB_URL (default: ~/.cortex-mem/cortex.db)
    CORTEX_DB_LOCK_TIMEOUT  how long PostgreSQL waits for the write lock, e.g. 30s, 500ms (default: 30s)
    CORTEX_VECTOR_INDEX  none | hnsw: PostgreSQL vector search, exact or approximate (default: none)
    CORTEX_USER          who is recording               (default: OS user, with a notice)
    CORTEX_AGENT         client name, e.g. claude-code  (default: unset)
    CORTEX_REPO          repository this project works in, e.g. acme/api (default: unset);
                         register the server per project (`claude mcp add -s local -e
                         CORTEX_REPO=...`) so it picks the repo's scope policy and tells
                         engines where work happens; the agent cannot change the policy
    CORTEX_ENGINE        promote_all | no_memory | module:factory   (default: promote_all)
    CORTEX_RECORD_SCOPE  default scope of what is recorded          (default: personal)
    CORTEX_REPO_SCOPES   per-repo defaults, comma-separated fnmatch pattern=scope,
                         e.g. "acme/*=team,acme/handbook=org"
    CORTEX_MAX_FAILURES  failed deliveries of one event before it is skipped (default: 3)
    CORTEX_EMBEDDER      none | hash | upstage: embeddings for grouping and similar recall (default: none)
    CORTEX_EMBED_PASSAGE_MODEL, CORTEX_EMBED_QUERY_MODEL
                         Upstage model names; required when CORTEX_EMBEDDER=upstage
    UPSTAGE_API_KEY      Upstage key; required when CORTEX_EMBEDDER=upstage; never printed
    CORTEX_GROUP_THRESHOLD  similarity from 0 to 1 at which records are grouped (default: 0.9)

With --http (see README), one process serves many people over streamable HTTP:
    CORTEX_RELATIONS     teams file (TOML); required with --http
    CORTEX_HTTP_HOST     bind address (default: 127.0.0.1)
    CORTEX_HTTP_PORT     port (default: 8765)
    CORTEX_PUBLIC_URL    the URL clients use (default: http://host:port)
Every request then carries a bearer token kept in CORTEX_DB_URL (PostgreSQL,
required); CORTEX_TEAM and CORTEX_USER are not used.

One server process is one session: Claude Code starts a process per session.
Processes share the SQLite file or the PostgreSQL database; the runtime delivers each event once.

A store has one index configuration: CORTEX_EMBEDDER, the embedding model and
CORTEX_GROUP_THRESHOLD. A server whose settings differ from the store's index
does not start, and one that meets the difference while running (the index was
rebuilt under it) stores what is recorded without delivering it and refuses
recall, until its settings match. Only `cortex-mem-server --rebuild-index`
changes a store's index configuration: it rebuilds the index with the settings
of the environment it runs in (CORTEX_EMBEDDER=none drops it) and exits
without serving. It needs the store and embedding variables only.
"""

import argparse
import copy
import getpass
import importlib
import logging
import math
import os
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, cast, get_args
from urllib.parse import urlsplit
from uuid import uuid4

import anyio.to_thread
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import AnyHttpUrl
from starlette.requests import Request
from starlette.responses import JSONResponse

from cortex_mem.access import event_visible, knowledge_visible
from cortex_mem.contract import Caller, Engine, Event, Outcome, Scope, Signal
from cortex_mem.embed import (
    Embedder,
    EmbeddingError,
    HashEmbedder,
    OutageBreaker,
    UpstageEmbedder,
)
from cortex_mem.index import Index, IndexMismatch, describe_settings, drop_index
from cortex_mem.runtime import Runtime
from cortex_mem.store.base import Database
from cortex_mem.store.postgres import PostgresDatabase, check_lock_timeout
from cortex_mem.store.sqlite import SqliteDatabase

from .auth import (
    ADMIN,
    READ,
    RETRACT,
    PostgresTokenStore,
    RelationsFile,
    StaticTokenVerifier,
    TokenRecord,
    unteamed,
    write_limit,
)

ENGINE_ALIASES = {
    "promote_all": "cortex_mem.engines.baseline:PromoteAllEngine",
    "no_memory": "cortex_mem.engines.baseline:NoMemoryEngine",
}
_WIDTH = {"personal": 0, "team": 1, "org": 2}
TRAILER = "Cortex-Record"  # commit message trailer naming a record the commit bears out
RECALLED_TRAILER = "Cortex-Recalled"  # ... naming knowledge the committer was handed while making it
log = logging.getLogger("cortex_mem_server")
# Nothing is embedded while a write transaction is open: passages, promoted
# items and an engine's query text (ctx.similar.search or .knowledge during
# observe/tick) are all embedded with no write lock held, so a slow or failing
# Upstage call never blocks another session's write. This bound is how long a
# tool call waits on one stalled request (per socket operation, so a response
# that trickles in can take longer) before the delivery fails with an
# EmbeddingError and is retried on the next call.
UPSTAGE_TIMEOUT_S = 4.0
REBUILD_HINT = (
    "To keep the stored settings, start this server with them. To change them, run "
    "`cortex-mem-server --rebuild-index` once with the new settings in its environment, then restart every "
    "session with those settings"
)


def _narrow(requested: Scope | None, default: Scope) -> Scope:
    """The requested scope if it is no wider than the default, else the default."""
    if requested is None or _WIDTH[requested] > _WIDTH[default]:
        return default
    return requested


def _scope(value: str) -> Scope:
    if value not in get_args(Scope):
        raise ValueError(f"unknown scope: {value!r}")
    return cast(Scope, value)


@dataclass(frozen=True)
class ScopePolicy:
    """Who sees a record is decided by the deployment, not by the agent: the
    agent may narrow the default but never widen it."""

    default: Scope = "personal"
    repos: tuple[tuple[str, Scope], ...] = ()  # (fnmatch pattern, scope), first match wins

    @classmethod
    def parse(cls, default: str = "personal", repos: str = "") -> "ScopePolicy":
        pairs = []
        for entry in filter(None, (part.strip() for part in repos.split(","))):
            pattern, _, scope = entry.rpartition("=")
            if not pattern:
                raise ValueError(f"expected pattern=scope, got {entry!r}")
            pairs.append((pattern, _scope(scope)))
        return cls(_scope(default), tuple(pairs))

    def default_for(self, repo: str | None) -> Scope:
        if repo:
            for pattern, scope in self.repos:
                if fnmatchcase(repo, pattern):
                    return scope
        return self.default

    def resolve(self, requested: Scope | None, repo: str | None) -> Scope:
        return _narrow(requested, self.default_for(repo))


def load_engine(spec: str) -> tuple[str, Engine]:
    """Resolve an alias or module:factory and build the engine. Returns the
    resolved path too: it names the engine's state, whichever way it was given."""
    path = ENGINE_ALIASES.get(spec, spec)
    module, _, attr = path.partition(":")
    if not attr:
        raise ValueError(f"CORTEX_ENGINE must be an alias or module:factory, got {spec!r}")
    factory = getattr(importlib.import_module(module), attr)
    return path, factory({})


class Service:
    """The server's logic without the MCP transport."""

    def __init__(
        self,
        db: Database,
        engine: str,
        user: str,
        team: str,
        session: str,
        agent: str | None = None,
        repo: str | None = None,
        policy: ScopePolicy = ScopePolicy(),
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        max_failures: int | None = None,
        index: Index | None = None,
        limit: Scope | None = None,
    ) -> None:
        name, built = load_engine(engine)
        self.db = db  # exposed so callers and tests can close the store
        self.runtime = Runtime(
            built, db.events, db.knowledge, db.state(name), transaction=db.transaction, max_failures=max_failures,
            # With no embedder, the store's vector backend lets the runtime refuse a store that holds an index.
            index=index, vectors=db.vectors if index is None else None,
        )
        self.user, self.team, self.session, self.agent = user, team, session, agent
        self.repo = repo  # the configured repo: picks the scope policy; a tool argument only says where
        self.policy = policy
        self.limit: Scope | None = limit  # the widest scope the caller's token may write; None: no token (stdio)
        self.clock = clock
        self._skipped_logged = 0
        self._cited: set[str] = set()  # what this session's records cite as handed (one process, one session)
        self._outage = False  # an embedding outage has been logged and has not ended yet
        self._mismatch: str | None = None  # the index mismatch that has been logged and has not ended yet

    def acting_as(
        self, user: str, team: str, session: str, repo: str | None, policy: ScopePolicy, limit: Scope | None
    ) -> "Service":
        """This service for one HTTP request's caller. The runtime and the store
        are shared; who is calling, the repo whose policy applies and the token's
        write limit are the request's."""
        other = copy.copy(self)
        other.user, other.team, other.session, other.repo = user, team, session, repo
        other.policy, other.limit = policy, limit
        other._cited = set()
        return other

    def _capped(self, scope: Scope) -> Scope:
        return scope if self.limit is None else _narrow(scope, self.limit)

    def _caller(self, repo: str | None = None, context: Mapping[str, str] | None = None) -> Caller:
        return self._caught_up(repo, context)[0]

    def _caught_up(self, repo: str | None, context: Mapping[str, str] | None) -> tuple[Caller, bool]:
        """The caller, after delivering what other sessions appended and letting
        time pass; and whether that failed on an embedding outage, so the rest
        of the tool call does not wait on another failing request."""
        caller = Caller(
            user=self.user, team=self.team, session=self.session, at=self.clock(), agent=self.agent,
            repo=repo or self.repo, context=context or {},
        )
        down = False
        try:
            self.runtime.tick(caller.at)
        except EmbeddingError as exc:
            down = True
            self._embedding_failed(exc)
        except IndexMismatch as exc:
            self._index_mismatch(exc)  # a record is still stored; recall meets it again and refuses
        except Exception:
            # An engine failure must not stop the tool call; the runtime retries
            # the event next time and skips it after max_failures attempts.
            log.exception("engine failed while catching up; continuing")
        else:
            self._embedding_works()
            self._mismatch = None
        self._log_skipped()
        return caller, down

    def _index_mismatch(self, exc: IndexMismatch) -> None:
        """Log an index mismatch once, when it begins (or changes): every tool call meets it until
        this server's settings match the store's."""
        if self._mismatch != str(exc):
            log.error("%s. Nothing is delivered and recall is refused meanwhile. %s", exc, REBUILD_HINT)
            self._mismatch = str(exc)

    def _embedding_failed(self, exc: EmbeddingError) -> None:
        """Log an outage once, when it begins: every tool call meets it until it ends."""
        if not self._outage:
            log.warning("embedding failed; delivery waits and recall answers from what was delivered: %s", exc)
            self._outage = True

    def _embedding_works(self) -> None:
        if self._outage:
            log.warning("embedding works again; delivery resumes")
            self._outage = False

    def _append(self, caller: Caller, **fields) -> tuple[str, bool, int | None]:
        """Append an event; returns its id, whether the engine has taken this
        event in (false while it waits: behind an earlier event, an embedding
        outage, an index mismatch or a failing engine; and false when it was skipped after
        max_failures failed deliveries) and how many events still wait, this
        one or others (None when that could not be read).
        Once stored, the event is not lost if delivery fails: it is retried
        later, so the agent must not record it again."""
        event = Event(id=uuid4().hex, at=caller.at, user=caller.user, team=caller.team,
                      session=caller.session, agent=caller.agent, **fields)
        try:
            self.runtime.append(event)
        except Exception as exc:
            if not self.runtime.events.get([event.id]):
                raise  # refused before it was stored (e.g. missing refs)
            if isinstance(exc, EmbeddingError):
                self._embedding_failed(exc)
            elif isinstance(exc, IndexMismatch):
                self._index_mismatch(exc)
            else:
                log.exception("event %s stored, but the engine failed to take it in", event.id)
        finally:
            self._log_skipped()
        try:
            waiting = self.runtime.waiting()
        except Exception:
            # The event is stored: answer delivered false, never an error the
            # agent would answer by recording it again.
            log.exception("event %s stored, but its delivery could not be checked", event.id)
            return event.id, False, None
        skipped = any(s.event_id == event.id for s in self.runtime.skipped)
        return event.id, event.id not in waiting and not skipped, len(waiting)

    def pending(self) -> int | None:
        """How many events wait to be delivered, from any session; None when
        that could not be read."""
        try:
            return self.runtime.pending()
        except Exception:
            log.exception("could not count the waiting events")
            return None

    def _log_skipped(self) -> None:
        for skipped in self.runtime.skipped[self._skipped_logged:]:
            log.error(
                "skipped event %s after %d failed deliveries: %s",
                skipped.event_id, skipped.attempts, skipped.error,
            )
        self._skipped_logged = len(self.runtime.skipped)

    def record(
        self,
        text: str,
        scope: Scope | None = None,
        conditions: dict[str, str] | None = None,
        refs: Sequence[str] = (),
        repo: str | None = None,
        rev: str | None = None,
        signal: Signal = "self",
    ) -> dict[str, Any]:
        """Store a record. `signal` is "self" for everything an agent records
        (the MCP tool never passes another); the CLI passes "human" for a
        record a reviewer vouches for."""
        conditions = dict(conditions or {})
        if self.repo and conditions.get("repo", self.repo) != self.repo:
            # A wrong repo condition hides the record from everyone working here.
            raise ValueError(
                f"conditions['repo'] is {conditions['repo']!r}, but this project's repo is {self.repo!r}. "
                "Leave 'repo' out of conditions: the record is already tied to this project."
            )
        caller = self._caller(repo)
        self._cited.update(refs)
        effective = self._capped(self.policy.resolve(scope, self.repo))
        id, delivered, pending = self._append(
            caller, kind="record", scope=effective, text=text, signal=signal,
            conditions=conditions, refs=tuple(refs), repo=caller.repo, rev=rev,
        )
        result: dict[str, Any] = {
            "id": id, "scope": effective, "delivered": delivered, "pending": pending,
            "commit_trailer": f"{TRAILER}: {id}",
        }
        if delivered and (related := self._related(text, caller, id)):
            result["related"] = related
            result["next"] = (
                "Existing team knowledge on the same topic is listed in 'related'. If what you just "
                "recorded replaces one of them, call report_outcome(outcome='failure', refs=[its id], "
                f"replaced_by='{id}'). It keeps standing until your record passes a test or a review. "
                "If they are unrelated or still hold, do nothing."
            )
        return result

    def _here(self, caller: Caller) -> Caller:
        """The caller as asking from the configured repo. Where a session works
        is the server's knowledge, like the signal of an agent's report: a
        repo the agent passes (as the argument or inside context) would
        otherwise decide which repo-bound facts are held back from it, and
        agents make it up. Without a configured repo the caller's word stands."""
        if not self.repo:
            return caller
        context = {k: v for k, v in caller.context.items() if k != "repo"}
        return replace(caller, repo=self.repo, context=context)

    def _related(self, text: str, caller: Caller, record_id: str, k: int = 3) -> list[dict[str, Any]]:
        """Knowledge the engine hands over for the record's own text. What is
        handed back is logged as a recall, like any handoff, so the engine
        knows this session has seen it; nothing is logged when nothing is
        found. A failure here never fails the record."""
        here = self._here(caller)
        try:
            handoffs = [
                h for h in self.runtime.handoff(text, here, "org", k + 1)
                if h.status == "knowledge" and record_id not in h.sources
            ][:k]
            if handoffs:
                self._append(
                    here, kind="recall", scope="personal", text=text, refs=tuple(h.id for h in handoffs),
                    repo=here.repo, conditions=here.context,
                )
        except Exception:
            log.exception("looking up knowledge related to record %s failed", record_id)
            return []
        return [{"id": h.id, "content": h.content, "conditions": dict(h.conditions)} for h in handoffs]

    def recall(
        self,
        query: str,
        scope: Scope = "org",
        k: int = 6,
        repo: str | None = None,
        context: Mapping[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        caller, down = self._caught_up(repo, context)
        caller = self._here(caller)
        try:
            handoffs = self.runtime.recall(query, caller, scope, event_id=uuid4().hex, k=k, embedding_down=down)
        except IndexMismatch as exc:
            self._index_mismatch(exc)  # the index was rebuilt since this call caught up
            raise
        return [
            {"id": h.id, "content": h.content, "status": h.status, "conditions": dict(h.conditions)}
            for h in handoffs
        ]

    def report_outcome(
        self,
        outcome: Outcome,
        refs: Sequence[str],
        text: str = "",
        scope: Scope | None = None,
        repo: str | None = None,
        replaced_by: str | None = None,
        *,
        signal: Signal = "self",
        rev: str | None = None,
    ) -> dict[str, Any]:
        """Store an outcome report. `signal` is "self" for an agent's report:
        the MCP tool always leaves it so. Only the CLI, run by CI or a person,
        passes "test" or "human" (with the commit as `rev`)."""
        caller = self._caller(repo)
        effective = self._capped(_narrow(scope, self._outcome_default(caller, refs)))
        restated = self._restate(caller, replaced_by, outcome, refs) if replaced_by else None
        # The judgement must reach whoever sees the judged item, but the agent's
        # words follow the repo's policy: past it, only the judgement is shared.
        redacted = bool(text) and _WIDTH[effective] > _WIDTH[self.policy.default_for(self.repo)]
        id, delivered, pending = self._append(
            caller, kind="outcome", scope=effective, text="" if redacted else text, outcome=outcome,
            signal=signal, refs=tuple(refs), repo=caller.repo, rev=rev, text_redacted=redacted,
        )
        result: dict[str, Any] = {
            "id": id, "scope": effective, "signal": signal, "text_redacted": redacted, "delivered": delivered,
            "pending": pending,
        }
        if restated:
            result["restated"] = restated
            self._cited.update(refs)
        elif outcome == "failure" and not self._cited.intersection(refs):
            result["next"] = (
                "You reported these memories as not holding, but memory does not yet say what holds instead: "
                "the text of a report is not handed to anyone. If you know what is right, record it with "
                f"record_episode(text=..., refs={list(refs)!r}). Recorded that way it stands in for them once "
                "it passes an outside check. If you only know that they are wrong, do nothing."
            )
        return result

    def _restate(self, caller: Caller, record_id: str, outcome: Outcome, refs: Sequence[str]) -> str:
        """Say again, in this session, the caller's own record, this time citing
        what it replaces. Events are never edited, so the tie is a new record:
        same words, refs = the replaced items (docs/contract.md 3-2)."""
        if outcome != "failure":
            raise ValueError("replaced_by goes with outcome='failure': the refs are what your record replaces")
        if not refs:
            raise ValueError("refs must name what your record replaces")
        found = self.runtime.events.get([record_id])
        if not found or found[0].kind != "record" or found[0].user != caller.user:
            raise ValueError(f"replaced_by must be the id of a record you wrote, got {record_id!r}")
        mine = found[0]
        id, _, _ = self._append(
            caller, kind="record", scope=mine.scope, text=mine.text, signal="self",
            conditions=dict(mine.conditions), refs=tuple(refs), repo=mine.repo, rev=mine.rev,
        )
        return id

    def recalled(self, since: datetime | None = None) -> list[str]:
        """Ids of what this user was handed in this repo since then and that is
        team knowledge now, oldest first. Read off the recall events, so it
        does not depend on the agent reporting anything. A recall event's repo
        is the handing session's configured repo, whatever the agent passed."""
        caller = self._caller()
        handed: dict[str, None] = {}
        for _, event in self.runtime.events.since(0):
            if event.kind != "recall" or event.user != self.user or event.repo != self.repo:
                continue
            if since is not None and event.at <= since:
                continue
            handed.update(dict.fromkeys(event.refs))
        known = {k.id for k in self.runtime.knowledge.get(list(handed)) if knowledge_visible(k, caller, "org")}
        return [id for id in handed if id in known]

    def _outcome_default(self, caller: Caller, refs: Sequence[str]) -> Scope:
        """An outcome is evidence about what it judges, so by default it is
        seen by the widest audience of the judged knowledge the caller can see.
        A team item can only be demoted by evidence the team sees."""
        scopes: list[Scope] = [
            k.scope for k in self.runtime.knowledge.get(refs) if knowledge_visible(k, caller, "org")
        ]
        # A record that is not knowledge yet is judged before its audience too.
        scopes.extend(
            e.scope for e in self.runtime.events.get(refs) if e.kind == "record" and event_visible(e, caller, "org")
        )
        if not scopes:
            return self.policy.default_for(self.repo)
        return max(scopes, key=_WIDTH.__getitem__)


mcp = MCPServer("cortex-mem")
_service: Service | None = None


def _identity() -> tuple[str, str]:
    """(user, team) from the environment. A missing team stops the server."""
    team = os.environ.get("CORTEX_TEAM", "").strip()
    if not team:
        raise SystemExit(
            "cortex-mem: set CORTEX_TEAM to your team (e.g. -e CORTEX_TEAM=payments); "
            "team records are shared by this name and cannot be moved later"
        )
    user = os.environ.get("CORTEX_USER", "").strip()
    if not user:
        user = getpass.getuser()
        log.warning("CORTEX_USER is not set; recording as the OS user %r", user)
    return user, team


def _max_failures() -> int:
    raw = os.environ.get("CORTEX_MAX_FAILURES", "3")
    if not raw.strip().isdigit() or int(raw) < 1:
        raise SystemExit(f"cortex-mem: CORTEX_MAX_FAILURES must be a whole number of at least 1, got {raw!r}")
    return int(raw)


def _embedder() -> Embedder | None:
    """The embedder CORTEX_EMBEDDER names: none (the default: no embeddings),
    hash, or upstage, which also needs CORTEX_EMBED_PASSAGE_MODEL,
    CORTEX_EMBED_QUERY_MODEL and UPSTAGE_API_KEY. Exits with a message that
    never holds the key when a setting is missing or invalid."""
    name = os.environ.get("CORTEX_EMBEDDER", "none").strip().lower()
    if name == "none":
        return None
    if name == "hash":
        return HashEmbedder()
    if name == "upstage":
        passage = os.environ.get("CORTEX_EMBED_PASSAGE_MODEL", "").strip()
        query = os.environ.get("CORTEX_EMBED_QUERY_MODEL", "").strip()
        key = os.environ.get("UPSTAGE_API_KEY", "").strip()
        missing = [
            var
            for var, value in (
                ("CORTEX_EMBED_PASSAGE_MODEL", passage), ("CORTEX_EMBED_QUERY_MODEL", query), ("UPSTAGE_API_KEY", key)
            )
            if not value
        ]
        if missing:
            raise SystemExit(f"cortex-mem: CORTEX_EMBEDDER=upstage also needs {', '.join(missing)}")
        try:
            # During an outage, fail at once for a while instead of waiting for a timeout on every call.
            return OutageBreaker(UpstageEmbedder(key, passage, query, timeout=UPSTAGE_TIMEOUT_S))
        except ValueError:
            pass  # exit after the handler, so nothing is chained; the message names no value

        raise SystemExit("cortex-mem: UPSTAGE_API_KEY must be printable ASCII without control characters")
    raise SystemExit(f"cortex-mem: CORTEX_EMBEDDER must be none, hash or upstage, got {name!r}")


def _group_threshold() -> float:
    """CORTEX_GROUP_THRESHOLD, a number from 0 to 1 (default 0.9); exits
    otherwise."""
    raw = os.environ.get("CORTEX_GROUP_THRESHOLD", "0.9")
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not 0.0 <= value <= 1.0:  # false for nan too
        raise SystemExit(f"cortex-mem: CORTEX_GROUP_THRESHOLD must be a number from 0 to 1, got {raw!r}")
    return value


def _db_url() -> str | None:
    """CORTEX_DB_URL, or None when it is unset or blank (then SQLite is used)."""
    return os.environ.get("CORTEX_DB_URL", "").strip() or None


def _lock_timeout() -> str:
    """CORTEX_DB_LOCK_TIMEOUT as a PostgreSQL duration (default 30s); exits
    otherwise."""
    raw = os.environ.get("CORTEX_DB_LOCK_TIMEOUT", "30s").strip()
    try:
        return check_lock_timeout(raw)
    except ValueError as exc:
        raise SystemExit(f"cortex-mem: {exc}") from None


def _vector_index() -> str:
    """CORTEX_VECTOR_INDEX: none (the default, exact search) or hnsw; exits
    otherwise."""
    name = os.environ.get("CORTEX_VECTOR_INDEX", "none").strip().lower()
    if name not in ("none", "hnsw"):
        raise SystemExit(f"cortex-mem: CORTEX_VECTOR_INDEX must be none or hnsw, got {name!r}")
    return name


def _open_database() -> SqliteDatabase | PostgresDatabase:
    """PostgreSQL when CORTEX_DB_URL is set, else SQLite at CORTEX_DB_PATH
    (default ~/.cortex-mem/cortex.db; its directory is created). Exits with
    a message that holds neither the URL nor the password when PostgreSQL
    cannot be reached."""
    url = _db_url()
    if url is None:
        path = Path(os.environ.get("CORTEX_DB_PATH", "~/.cortex-mem/cortex.db")).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        return SqliteDatabase(path)
    if os.environ.get("CORTEX_DB_PATH"):
        log.warning("CORTEX_DB_URL and CORTEX_DB_PATH are both set; using PostgreSQL and ignoring the SQLite path")
    try:
        return PostgresDatabase(url, _lock_timeout(), _vector_index())
    except ConnectionError as exc:
        # The error carries host, port and database, and the password is redacted already;
        # do it again here in case the driver quoted the URL.
        password = urlsplit(url).password
        reason = str(exc).replace(url, "<url>")
        if password:
            reason = reason.replace(password, "***")
        raise SystemExit(f"cortex-mem: could not open the PostgreSQL store: {reason} ({type(exc).__name__})") from None


def service_from_env(identity: tuple[str, str] | None = None) -> Service:
    """A service for this process, configured by the environment variables
    above: the store, embedder and index the MCP server uses. The cortex-mem
    CLI builds its service here too, so both see the same store the same way.
    `identity` replaces CORTEX_USER and CORTEX_TEAM (the HTTP server takes
    the caller from each request instead)."""
    user, team = identity or _identity()
    db = _open_database()
    embedder, threshold = _embedder(), _group_threshold()
    return Service(
        db,
        engine=os.environ.get("CORTEX_ENGINE", "promote_all"),
        user=user,
        team=team,
        session=uuid4().hex,
        agent=os.environ.get("CORTEX_AGENT"),
        repo=os.environ.get("CORTEX_REPO") or None,
        policy=ScopePolicy.parse(
            os.environ.get("CORTEX_RECORD_SCOPE", "personal"), os.environ.get("CORTEX_REPO_SCOPES", "")
        ),
        max_failures=_max_failures(),
        index=None if embedder is None else Index(db.vectors, embedder, threshold, transaction=db.transaction),
    )


def get_service() -> Service:
    global _service
    if _service is None:
        _service = service_from_env()
    return _service


@dataclass
class _Http:
    """What the HTTP server needs to turn a request's token into a caller."""

    base: Service
    verifier: StaticTokenVerifier
    relations: RelationsFile
    # The runtime and Service keep per-process state that was written for one
    # session per process; tool calls run in worker threads, so they take turns.
    lock: threading.Lock

    def acting(self, user: str, scopes: Sequence[str], repo: str | None, limit: Scope | None) -> Service:
        relations = self.relations.current()
        team = relations.team_of(user)
        if team is None:
            team = unteamed(user)
            limit = None if limit is None else _narrow(limit, "personal")
        owned = repo if relations.owns(team, repo) else None
        return self.base.acting_as(
            user=user, team=team, session=uuid4().hex, repo=owned,
            policy=ScopePolicy("personal", tuple(relations.repo_defaults)), limit=limit,
        )


_http: _Http | None = None


@contextmanager
def _using(need: str, repo: str | None = None) -> Iterator[Service]:
    """The service for this tool call: the process's own over stdio; over
    HTTP, one acting as the token's user, after checking the token may do
    `need` (a scope, or "write" for either write scope)."""
    if _http is None:
        yield get_service()
        return
    token = get_access_token()
    if token is None or not token.subject:  # the bearer middleware lets none through; never act as no one
        raise ToolError("authentication required")
    limit = write_limit(token.scopes)
    if (need == "write" and limit is None) or (need != "write" and need not in token.scopes):
        raise ToolError(f"insufficient_scope: this token may not {'write' if need == 'write' else need}")
    with _http.lock:
        yield _http.acting(token.subject, token.scopes, repo, limit)


@mcp.tool()
def record_episode(
    text: str,
    scope: Scope | None = None,
    conditions: dict[str, str] | None = None,
    refs: list[str] | None = None,
    repo: str | None = None,
    rev: str | None = None,
) -> dict[str, Any]:
    """Record something learned while working (a fix, a cause, a convention) so
    future sessions can recall it. Who may see it is set by the server for the
    repo; scope can only narrow that (e.g. "personal" for a private note).
    conditions: when it holds, e.g. {"service": "api"}; not the repo, the
    record is tied to the project's repo already. refs: ids of recalled
    memories this builds on. repo/rev: where the evidence is (repo, commit);
    repo defaults to the project's configured repo and does not change who may
    see the record. Returns the id, the scope actually used, delivered and
    pending: delivered false means it is stored and will reach memory later
    (it is among the pending events that wait), so do not record it again;
    rarely, it was skipped after repeated engine failures, which the server
    logs.
    pending counts every event that waits, from any session, as an integer,
    or null when it could not be read (delivered is then false; the record is
    still stored).
    commit_trailer: if a commit carries out what you recorded, put that line
    at the end of its message; the team's CI then reports the test result for
    your record, which is what turns it into team knowledge.
    When team knowledge on the same topic exists it comes back in related,
    with next saying what to do if your record replaces one of them."""
    with _using("write", repo) as service:
        try:
            return service.record(text, scope, conditions, refs or (), repo, rev)
        except ValueError as exc:  # tell the agent why, not just that it failed
            raise ToolError(str(exc)) from exc


@mcp.tool()
def recall(
    query: str,
    scope: Scope = "org",
    k: int = 6,
    repo: str | None = None,
    context: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Recall memories relevant to the current task. Call before starting work
    that past sessions may have covered. By default searches everything you may
    see (your own, your team's, the org's); scope narrows it. context says
    where you are working (e.g. context={"service": "api"}), so facts that hold
    only elsewhere can be left out. repo is used only when the server has no
    configured repo; otherwise the configured one counts. Returns up to k
    memories, best first, and pending: how many recorded events have not
    reached memory yet (an integer, or null when it could not be read). While
    pending is above 0, the answer may miss them, for example during an
    embedding outage; they arrive on later calls. Fails when this server's
    index settings are not the store's: a person has to fix the configuration,
    so tell them instead of retrying."""
    with _using(READ, repo) as service:
        try:
            memories = service.recall(query, scope, k, repo, context)
        except IndexMismatch as exc:
            raise ToolError(f"{exc}. {REBUILD_HINT}.") from exc
        return {"memories": memories, "pending": service.pending()}


@mcp.tool()
def report_outcome(
    outcome: Outcome,
    refs: list[str],
    text: str = "",
    signal: Signal = "self",
    scope: Scope | None = None,
    repo: str | None = None,
    replaced_by: str | None = None,
) -> dict[str, Any]:
    """Report whether what recalled memories say holds (refs = their ids, at
    least one). This judges the content, not how useful the recall was:
    "success": you did what the memory says and it worked as it says.
    "failure": what it says is wrong, or should no longer be done (e.g. it is a
    workaround and you fixed the cause).
    "unknown": you did not act on it. A memory that only pointed you to the
    right place is not a success; leave it unreported or use "unknown".
    What you found out belongs in record_episode, not in text here: text only
    explains the judgement and is not handed to anyone as a memory.
    The report is stored as your own judgement (signal "self") whatever signal
    you pass, also when you ran the tests yourself. Checks that count as
    outside evidence (CI, a review, a person) reach memory through the team's
    own pipeline, not through this tool.
    By default the judgement (outcome, signal, refs) is visible to whoever can
    see the judged memories, e.g. the whole org for an org memory; scope can
    only narrow that. If that is wider than this repo's policy, text is not
    stored (text_redacted: true). Returns the id, the scope and signal actually
    used, text_redacted, delivered and pending (delivered false: stored,
    reaches memory later, pending events wait; do not report it again; rarely,
    skipped after repeated engine failures, which the server logs). pending is
    an integer, or null when it could not be read (delivered is then false).
    replaced_by: with outcome "failure", the id of a record you wrote that
    replaces the memories in refs. They keep standing until your record passes
    an outside check."""
    del signal  # kept so clients that send it still work; the server sets the signal
    with _using("write", repo) as service:
        try:
            # The signal is fixed here: an agent cannot vouch for itself as a test or a reviewer.
            return service.report_outcome(outcome, refs, text, scope, repo, replaced_by)
        except ValueError as exc:  # e.g. empty refs: tell the agent why, not just that it failed
            raise ToolError(str(exc)) from exc


def _error(status: int, error: str, description: str) -> JSONResponse:
    headers = {"WWW-Authenticate": f'Bearer error="{error}"'} if status in (401, 403) else None
    return JSONResponse({"error": error, "error_description": description}, status_code=status, headers=headers)


async def _authorize(request: Request, scope: str) -> TokenRecord | JSONResponse:
    """The token of a request to an admin route if it is a person's and holds
    `scope`. These routes sit outside the MCP endpoint and its middleware, so
    they check the bearer token themselves."""
    assert _http is not None
    header = request.headers.get("authorization", "")
    raw = header[7:] if header.lower().startswith("bearer ") else ""
    record = await anyio.to_thread.run_sync(_http.verifier.lookup, raw)
    if record is None:
        return _error(401, "invalid_token", "a valid bearer token is required")
    if record.kind != "human" or scope not in record.scopes:
        return _error(403, "insufficient_scope", f"requires a person's token with {scope}")
    return record


async def _retract_route(request: Request) -> JSONResponse:
    """POST {"id": <knowledge id>, "reason": "..."}: a person retracts their
    team's (or their own) knowledge. It is recorded as that person's failure
    judgement (signal "human"); the engine decides what to demote."""
    record = await _authorize(request, RETRACT)
    if isinstance(record, JSONResponse):
        return record
    try:
        body = await request.json()
    except ValueError:
        body = None
    id = body.get("id") if isinstance(body, dict) else None
    reason = body.get("reason", "") if isinstance(body, dict) else ""
    if not isinstance(id, str) or not id or not isinstance(reason, str):
        return _error(400, "invalid_request", 'expected {"id": "<knowledge id>", "reason": "..."}')

    def retract() -> JSONResponse:
        assert _http is not None
        with _http.lock:
            # A retraction is authorized by RETRACT itself, so it is not capped by the token's write scopes:
            # the judgement has to reach everyone who sees the item.
            service = _http.acting(record.user, record.scopes, None, None)
            found = service.runtime.knowledge.get([id])
            if not found:
                return _error(404, "not_found", f"no knowledge item {id!r}")
            item = found[0]
            if not ((item.scope == "team" and item.owner == service.team)
                    or (item.scope == "personal" and item.owner == service.user)):
                return _error(403, "insufficient_scope", "you may retract only your team's or your own knowledge")
            out = service.report_outcome("failure", [id], reason, signal="human")
            return JSONResponse({"retracted": id, "outcome": out["id"], "delivered": out["delivered"]})

    return await anyio.to_thread.run_sync(retract)


async def _delete_route(request: Request) -> JSONResponse:
    record = await _authorize(request, ADMIN)
    if isinstance(record, JSONResponse):
        return record
    return _error(501, "not_implemented", "deletion waits for its design (dure-ai/core#23)")


def build_http(base: Service, verifier: StaticTokenVerifier, relations: RelationsFile, public_url: str) -> MCPServer:
    """The MCP server over HTTP: every request carries a bearer token, and the
    tools act as the token's user. One per process."""
    global _http
    _http = _Http(base, verifier, relations, threading.Lock())
    server = MCPServer(
        "cortex-mem",
        token_verifier=verifier,
        auth=AuthSettings(issuer_url=AnyHttpUrl(public_url), resource_server_url=None, required_scopes=[READ]),
    )
    for tool in (record_episode, recall, report_outcome):
        server.add_tool(tool)
    server.custom_route("/v1/retract", methods=["POST"])(_retract_route)
    server.custom_route("/v1/delete", methods=["POST"])(_delete_route)
    return server


def rebuild_index(db: Database, embedder: Embedder | None, threshold: float) -> str:
    """Make the store's index the one `embedder` and `threshold` configure,
    whatever it holds now, and say what happened. With no embedder the index
    is dropped: embedding is off for the store. This is the only way a
    store's index configuration changes; a serving process never does it.

    Vectors and groups are dropped and the knowledge vectors stored again;
    the next server that syncs with these settings indexes the events again
    (from the embedding cache when the model is the same) and replays its
    engine once. Servers with other settings report the mismatch until they
    are restarted with these."""
    stored = db.vectors.meta()
    if embedder is None:
        changed, current = drop_index(db.vectors, db.transaction), None
    else:
        index = Index(db.vectors, embedder, threshold, transaction=db.transaction)
        changed, current = index.rebuild(db.knowledge), index.want()
    if not changed:
        return f"The store's index settings are already {describe_settings(current)}; nothing was rebuilt."
    return (
        f"The store's index settings were {describe_settings(stored)} and are now {describe_settings(current)}. "
        "Servers with these settings replay their engine once on their next call; restart every session "
        "that runs with other settings, which now reports a mismatch."
    )


def _rebuild_and_exit() -> None:
    embedder, threshold = _embedder(), _group_threshold()
    _lock_timeout()
    _vector_index()
    db = _open_database()
    try:
        print(rebuild_index(db, embedder, threshold))
    except EmbeddingError as exc:
        raise SystemExit(f"cortex-mem: embedding failed, and the index is as it was: {exc}") from None
    finally:
        db.close()


def _serve_http() -> None:
    url = _db_url()
    if url is None:
        raise SystemExit("cortex-mem: --http keeps its tokens in PostgreSQL; set CORTEX_DB_URL")
    relations_path = os.environ.get("CORTEX_RELATIONS", "").strip()
    if not relations_path:
        raise SystemExit("cortex-mem: --http needs CORTEX_RELATIONS, the path of the teams file")
    try:
        relations = RelationsFile(relations_path)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"cortex-mem: could not read the relations file {relations_path}: {exc}") from None
    host = os.environ.get("CORTEX_HTTP_HOST", "127.0.0.1").strip()
    port_raw = os.environ.get("CORTEX_HTTP_PORT", "8765").strip()
    if not port_raw.isdigit() or not 0 < int(port_raw) < 65536:
        raise SystemExit(f"cortex-mem: CORTEX_HTTP_PORT must be a port number, got {port_raw!r}")
    port = int(port_raw)
    public_url = os.environ.get("CORTEX_PUBLIC_URL", "").strip() or f"http://{host}:{port}"
    _max_failures()
    _embedder()
    _group_threshold()
    _lock_timeout()
    _vector_index()
    # The base service's own identity is never used: every call acts as its token's user.
    base = service_from_env(identity=("", ""))
    try:
        base.runtime.check_index()
    except IndexMismatch as exc:
        raise SystemExit(f"cortex-mem: {exc}. {REBUILD_HINT}.") from None
    verifier = StaticTokenVerifier(PostgresTokenStore(url))
    server = build_http(base, verifier, relations, public_url)
    server.run("streamable-http", host=host, port=port, stateless_http=True, json_response=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="cortex-mem-server", description="The cortex-mem MCP server (stdio).")
    parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help=(
            "rebuild the store's index with the embedder, model and grouping threshold of this environment "
            "(CORTEX_EMBEDDER=none drops it), then exit without serving; every engine on the store replays "
            "the event log once afterwards"
        ),
    )
    parser.add_argument(
        "--http",
        action="store_true",
        help=(
            "serve several people over streamable HTTP instead of one session over stdio; every request "
            "needs a bearer token (cortex-mem token issue), and CORTEX_RELATIONS names the teams file"
        ),
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")  # stderr
    if args.rebuild_index:
        # One run by a person, never a setting: a value that stays in a session's configuration
        # would let two sessions with different settings rebuild over each other again.
        _rebuild_and_exit()
        return
    if args.http:
        _serve_http()
        return
    _identity()  # fail at start, not at the first tool call
    _max_failures()
    _embedder()
    _group_threshold()
    _lock_timeout()
    _vector_index()
    try:
        get_service().runtime.check_index()
    except IndexMismatch as exc:
        raise SystemExit(f"cortex-mem: {exc}. {REBUILD_HINT}.") from None
    mcp.run()


if __name__ == "__main__":
    main()
