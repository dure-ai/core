"""The fixed runtime between callers (MCP server, harness) and an engine.

It is the only writer: it appends events, delivers each to the engine exactly
once, checks every decision before it reaches the knowledge base, and filters
what the engine hands off. The server and the harness run this same code, so
a harness score describes what the server does.
"""

import json
import logging
import sys
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, cast

from .access import audience_sees, event_visible, knowledge_visible
from .contract import (
    Caller,
    Decision,
    Demote,
    Engine,
    EngineContext,
    Event,
    Handoff,
    Knowledge,
    Promote,
    Scope,
)
from .embed import EmbeddingError
from .index import Index, IndexConfigChanged, check_unindexed
from .store.base import (
    CursorConflict,
    EngineStateBackend,
    EventStore,
    KnowledgeStore,
    VectorBackend,
)

log = logging.getLogger(__name__)

_ABSENT = object()
# Per event: restarts after the index was rebuilt or another version reset the engine,
# and restarts of a failing observe because the engine's epoch moved meanwhile.
MAX_CONFIG_RETRIES = 3
MAX_STATE_VALUE_BYTES = 64 * 1024  # per key, JSON-encoded


class StateVersionChanged(Exception):
    """Another process kept resetting this engine's state to another version
    while this one delivered (two versions of one engine on one store, which
    is not supported): raised after MAX_CONFIG_RETRIES restarts of one event."""


class _VersionMoved(Exception):
    """A commit found the engine's state under another version than the one
    this Runtime builds: check the versions again and start the event over."""


@dataclass(frozen=True)
class Verdict:
    """What the runtime did with one decision: the decision log. The harness
    reports it as an observed metric; it does not count toward the verdict."""

    decision: object
    accepted: bool
    reason: str | None  # why it was refused; None when accepted
    at: datetime


@dataclass(frozen=True)
class Skipped:
    """An event the runtime stopped trying to deliver after `max_failures`
    failed attempts. The engine never saw it; the event stays in the log."""

    seq: int
    event_id: str
    attempts: int
    error: str  # the last exception, as "Type: message"


class _StagedState:
    """StateStore handed to the engine: writes stay here until the runtime commits.

    Pending values are kept as JSON text, so a value is copied on the way in
    and on the way out, as it is once committed."""

    def __init__(self, backend: EngineStateBackend, read_only: bool = False) -> None:
        self._backend = backend
        self._read_only = read_only
        self._writes: dict[str, str] = {}
        self.deletes: set[str] = set()

    @property
    def writes(self) -> dict[str, Any]:
        """Pending writes as fresh values, for the backend commit."""
        return {key: json.loads(raw) for key, raw in self._writes.items()}

    def get(self, key: str) -> Any | None:
        if key in self.deletes:
            return None
        if key in self._writes:
            return json.loads(self._writes[key])
        return self._backend.get(key)

    def put(self, key: str, value: Any) -> None:
        self._check_writable()
        raw = json.dumps(value)
        size = len(raw.encode())
        if size > MAX_STATE_VALUE_BYTES:
            raise ValueError(f"state value for {key!r} is {size} bytes; split it across keys")
        self.deletes.discard(key)
        self._writes[key] = raw

    def delete(self, key: str) -> None:
        self._check_writable()
        self._writes.pop(key, None)
        self.deletes.add(key)

    def scan(self, prefix: str = "") -> Iterator[tuple[str, Any]]:
        merged = dict(self._backend.scan(prefix))
        merged.update((k, json.loads(v)) for k, v in self._writes.items() if k.startswith(prefix))
        for key in sorted(merged):
            if key not in self.deletes:
                yield key, merged[key]

    def _check_writable(self) -> None:
        if self._read_only:
            raise PermissionError("state is read-only during handoff")


class Runtime:
    """`transaction` opens one write transaction across the stores. A durable
    backend passes it so that committing one event's result (cursor, engine
    state and knowledge writes) is all or nothing and serialized across
    processes. The engine itself runs outside it (see below).

    `max_failures` is how many times `observe` may fail on one event before the
    runtime skips it and moves on. None (the default) never skips: the error is
    raised every time, and delivery stays stuck on that event. A long-running
    server sets it so one bad event cannot block every caller; the harness
    leaves it None so an engine failure is never hidden. Failures are counted
    per Runtime (per process), and skipped events are listed in `skipped`.

    `index` turns on embeddings. Engines read the index through
    `ctx.similar`; None (the default) leaves `ctx.similar` None. Indexing is a
    step of its own that runs before each event is observed, never inside a
    write transaction: the index embeds with no write transaction open and writes in short
    transactions of its own, so a slow embedding API never holds a durable
    store's write lock. An event is delivered only once the index has reached
    it. An embedding failure is raised and the event is not delivered; it is
    retried next time and never counted toward `max_failures`.

    Knowledge vectors follow the knowledge base after a decision commits: the
    ids that accepted Promotes and Demotes touched are synced once the
    commit transaction has ended. If that embedding fails the decision
    stands, the error is raised, and the ids are tried again first on this
    Runtime's next sync; the first sync of each Runtime (and the one after
    the index is rebuilt) compares every knowledge item, which catches up on
    a process that died in between.

    `observe` and `tick` run with no write transaction open (contract 0.4.0):
    the engine reads the event log, its state and the index while nothing is
    locked, and its result is committed in one short transaction that first
    checks that nothing it read has moved: the engine's epoch and cursor
    (a commit, a skip or a reset by any process moves the epoch), and with an
    index, the index generation read before observe and an index position at
    or past the event, and that the engine's state is still under the version
    this Runtime expects (the engine's state_version, with the index
    fingerprint when there is an index). When any of them moved, the result
    is dropped and the event is read and observed again; nothing is written
    and no failure is counted. So an engine may observe one event, or tick at
    one cursor, more than once, even in two processes at once, and only one
    result lands. A slow engine or embedder never holds a durable store's
    write lock.

    A store has one index configuration. The Runtime builds the index only
    on a store that never had one. When the store's index was built with
    other settings than this Runtime's (another model, threshold or store,
    or dropped on purpose), sync raises IndexMismatch with both settings and
    changes nothing: no rebuild, no reset, no replay. The index is replaced
    only by an explicit rebuild (Index.rebuild, drop_index), after which the
    processes with the new settings replay once and the others get
    IndexMismatch. `vectors` gives a Runtime with no index the same check:
    it is the store's vector backend, and sync raises IndexMismatch while
    the store holds an index (without `vectors`, a Runtime with no index
    cannot see one and resets the engine, as for a state_version change).

    The restart for a rebuilt index or a moved engine version is bounded:
    after MAX_CONFIG_RETRIES (3) restarts of one event, sync raises
    IndexConfigChanged or StateVersionChanged. Processes with another engine
    state_version on one store are not supported; they fail loudly instead
    of mixing. A failing observe whose epoch moved is likewise restarted
    uncounted only MAX_CONFIG_RETRIES times per event (counted by this
    Runtime until the event is passed, not per sync call); after that its
    failures count toward max_failures. A failure while another process
    passed the event is never counted.

    `sync()` returns how many events it delivered; `pending()` returns how
    many still wait after the engine's cursor.
    """

    def __init__(
        self,
        engine: Engine,
        events: EventStore,
        knowledge: KnowledgeStore,
        state: EngineStateBackend,
        transaction: Callable[[], AbstractContextManager[object]] = nullcontext,
        max_failures: int | None = None,
        index: Index | None = None,
        vectors: VectorBackend | None = None,
    ) -> None:
        if max_failures is not None and max_failures < 1:
            raise ValueError("max_failures must be at least 1, or None to never skip")
        if index is not None and vectors is not None:
            raise ValueError("vectors is for a Runtime with no index; the index has its own backend")
        self.engine = engine
        self.events = events
        self.knowledge = knowledge
        self.state = state
        self.transaction = transaction
        self.max_failures = max_failures
        self.index = index
        self.vectors = vectors
        self.verdicts: list[Verdict] = []
        self.skipped: list[Skipped] = []
        self._failures: dict[int, int] = {}  # seq -> failed observe attempts in this process
        # seq -> failed observes not counted because the epoch moved meanwhile, in this process
        self._restarts: dict[int, int] = {}
        self._pending_knowledge: set[str] = set()  # ids whose vectors failed to follow the knowledge base
        self._knowledge_reconciled = False  # every knowledge item compared once by this Runtime
        # The owner this Runtime found recorded on the knowledge base. Engines are switched by
        # restarting the server, so a Runtime reads the owner once per version, not on every sync.
        self._owner_seen: str | None = None

    @property
    def rejections(self) -> list[Verdict]:
        return [v for v in self.verdicts if not v.accepted]

    def _staged(self, read_only: bool = False) -> _StagedState:
        """A fresh staged view of the engine's state for one call; read_only
        raises PermissionError on a write (handoff)."""
        return _StagedState(self.state, read_only=read_only)

    def _ctx(self, state: _StagedState, upto: int) -> EngineContext:
        """upto: the last event the engine has been given (the one it observes,
        else its cursor); ctx.similar reads no event after it."""
        similar = None if self.index is None else self.index.reader(self.events, self.knowledge, upto)
        return EngineContext(events=self.events, knowledge=self.knowledge, state=state, similar=similar)

    def append(self, event: Event) -> str:
        """Append an event and deliver everything not yet delivered. An outcome
        or human_confirm must say what it judges (non-empty refs)."""
        if event.kind in ("outcome", "human_confirm") and not event.refs:
            raise ValueError(f"{event.kind} event {event.id!r} needs refs: the ids it judges")
        self.events.append(event)
        self.sync()
        return event.id

    def sync(self) -> int:
        """Deliver events appended since the cursor, in order. Returns how many
        this call delivered (see pending() for how many still wait). Each event
        is read with no transaction open, observed with none open, and
        committed in a short checked transaction (_deliver_next). If the
        engine raises, that event stays undelivered and is retried next time,
        until `max_failures` attempts have failed; then it is skipped (see
        `skipped`). A failure is not counted when the engine's epoch moved
        while it observed (the event starts over), until that has happened
        MAX_CONFIG_RETRIES times for the event. With an index, each event is indexed before
        it is observed, and an EmbeddingError while indexing it (or while
        embedding knowledge, or raised inside observe) is raised as is: the
        event stays undelivered and is never skipped for it.

        If another process rebuilds the index, or resets this engine under
        another state version, the versions are checked again (dropping the
        engine's state when it was built on another index generation) and
        the event starts over. An IndexConfigChanged raised inside observe
        takes the same path. After MAX_CONFIG_RETRIES such restarts of one
        event, IndexConfigChanged (index) or StateVersionChanged (engine
        version) is raised; neither is counted toward max_failures.

        Raises IndexMismatch, before anything is delivered or changed, when
        the store's index settings are not this Runtime's (see the class)."""
        self._check_versions()
        self._follow_knowledge()
        done = self.state.cursor()  # delivered or skipped, here or by another process
        self._failures = {seq: n for seq, n in self._failures.items() if seq > done}
        self._restarts = {seq: n for seq, n in self._restarts.items() if seq > done}
        delivered = 0
        ahead = self.index is not None
        outage: tuple[int, EmbeddingError] | None = None  # (indexed position, error) of the batched pass
        retries: dict[int, int] = {}  # seq -> restarts after the index or the engine's version moved
        while True:
            # No transaction: the commit checks the epoch and cursor read here,
            # both in one read, before the state the engine reads.
            epoch, cursor, _ = self.state.position()
            pending = next(iter(self.events.since(cursor)), None)
            if pending is None:
                return delivered
            seq, event = pending
            generation = None
            try:
                if self.index is not None:
                    if ahead:
                        # Index everything appended so far in a few batched embed calls.
                        # A failure is kept for the event whose text failed: the events
                        # before it are still delivered, and it is not embedded again.
                        ahead = False
                        try:
                            self.index.advance(self.events, sys.maxsize)
                        except EmbeddingError as exc:
                            outage = self.index.indexed(), exc
                    if outage is not None and seq > outage[0] and self.index.indexed() < seq:
                        raise outage[1]
                    # Not the engine's failure: raised before observe runs.
                    self.index.advance(self.events, seq)
                    generation = self.index.generation()
                outcome, touched = self._deliver_next(epoch, cursor, seq, event, generation)
            except (IndexConfigChanged, _VersionMoved) as exc:
                # Another process rebuilt the index or reset this engine under
                # another version. Check the index (IndexMismatch if it now holds
                # other settings) and the engine's version again (a reset replays
                # it) and start the event over, a few times: two engine versions
                # on one store are not supported.
                retries[seq] = retries.get(seq, 0) + 1
                if retries[seq] > MAX_CONFIG_RETRIES:
                    if isinstance(exc, _VersionMoved):
                        raise StateVersionChanged(
                            f"the state of this engine keeps moving to another version: {self.state.version()!r}"
                        ) from None
                    raise
                self._check_versions()
                self._follow_knowledge()
                ahead, outage = self.index is not None, None
                continue
            delivered += outcome
            self._sync_knowledge(touched)

    def check_index(self) -> None:
        """Raise IndexMismatch when sync would, for the store's index settings
        (see the class). Reads only: nothing is built, reset or delivered."""
        if self.index is not None:
            self.index.check()
        elif self.vectors is not None:
            check_unindexed(self.vectors)

    def pending(self) -> int:
        """How many events wait after the engine's cursor (read now, no lock),
        counted by the store without reading them."""
        return self.events.count_since(self.state.cursor())

    def waiting(self) -> list[str]:
        """Ids of the events that wait after the engine's cursor, in order
        (read now, no lock): an event is delivered (or skipped) once it is
        not among them."""
        return [event.id for _, event in self.events.since(self.state.cursor())]

    def _deliver_next(
        self, epoch: int, cursor: int, seq: int, event: Event, generation: int | None
    ) -> tuple[int, list[str]]:
        """Observe the event at `seq` with no write transaction open, then
        commit the result in one short transaction: (1, ids its accepted
        decisions touched) when it landed, (0, []) when it did not (skipped,
        or something it read moved: the caller reads again and starts over).

        `epoch` and `cursor` were read before the event, and `generation` (with
        an index) after indexing it. The commit first checks that the epoch,
        the cursor and the index generation are still those, that the index
        has reached `seq`, and that the engine's state is still under the
        version this Runtime builds on that generation (else _VersionMoved is
        raised: the caller checks the versions again), and only then checks
        the decisions, commits the
        engine's state and cursor (state.commit checks the epoch and cursor
        once more, atomically, and is the one place that raises
        CursorConflict) and applies the accepted decisions. A failure of the
        engine is counted toward max_failures, except when another process
        passed the event during observe, or while the epoch moved during
        observe (at most MAX_CONFIG_RETRIES times per event); nothing else is: a store error while committing, an EmbeddingError or
        IndexConfigChanged is raised."""
        staged = self._staged()
        try:
            # Materialized here: a generator would run engine code inside the commit.
            decisions = list(self.engine.observe(event, self._ctx(staged, seq)))
        except (EmbeddingError, IndexConfigChanged):
            raise  # not the engine's failure: retried, never counted
        except Exception as exc:
            now, now_cursor, _ = self.state.position()
            if now_cursor >= seq:
                return 0, []  # another process delivered or skipped it meanwhile: nothing to count
            if now != epoch:
                # Reset or moved on meanwhile: not a failure on this state, so read again. A
                # process that keeps moving the epoch without delivering this event (ticking,
                # say) would make that a loop, so after MAX_CONFIG_RETRIES restarts it counts.
                self._restarts[seq] = self._restarts.get(seq, 0) + 1
                if self._restarts[seq] <= MAX_CONFIG_RETRIES:
                    return 0, []
                epoch = now  # a skip commits against the state as it is now
            attempts = self._give_up(seq)
            if attempts is None:
                raise
            self._skip(cursor, seq, epoch, event.id, attempts, exc)
            return 0, []
        try:
            with self.transaction():
                moved = self._moved(epoch, cursor, generation, seq)
                committed = None if moved is not None else self._commit(
                    decisions, staged, cursor, epoch, seq, event.at
                )
        except CursorConflict:
            return 0, []  # another process delivered, skipped or reset first; read again
        if moved == "version":
            raise _VersionMoved(seq)
        if committed is None:  # moved: nothing was committed
            return 0, []
        touched, verdicts = committed
        self.verdicts.extend(verdicts)
        self._forget_attempts(seq)
        return 1, touched

    def _moved(self, epoch: int, cursor: int, generation: int | None, seq: int) -> str | None:
        """Inside the commit transaction, before anything is checked or written:
        None when what the engine read is still current; "read" when the
        epoch, the cursor, the index generation or the index position moved
        (read again and start over); "version" when the engine's state is not
        under the version this Runtime builds on `generation`, such as after a
        reset by another version of the engine, or a rebuild of the index
        since the version was checked (check the versions again first). The
        epoch and cursor are checked again by state.commit; this read spares
        the decision checks of a result that is going to be dropped.

        A Runtime with no index raises IndexMismatch here when the store has
        got one meanwhile: nothing of the result is written."""
        if self.index is None:
            # No generation to compare: an index built since the check must not get this result.
            self.check_index()
        now_epoch, now_cursor, version = self.state.position()
        if now_epoch != epoch or now_cursor != cursor:
            return "read"
        if self.index is not None:
            now_generation, indexed = self.index.position()
            if now_generation != generation or indexed < seq:
                return "read"
        want = self._want(generation)
        if want is not None and version != want:
            return "version"
        return None

    def _skip(self, cursor: int, seq: int, epoch: int, event_id: str, attempts: int, error: Exception) -> None:
        """Move the cursor past a given-up event in one short transaction, with
        none of its writes (the engine's were staged and are dropped). The
        event is reported in `skipped` only once this has committed; if it
        fails, the error is raised and the event is given up again on the next
        attempt. The index is not touched: it reached this event before
        observe ran. Raises IndexMismatch, skipping nothing, when the store's
        index settings are no longer this Runtime's."""
        try:
            with self.transaction():
                self.check_index()  # not on a store whose index settings are no longer ours
                self.state.commit(cursor, seq, {}, set(), epoch=epoch)
        except CursorConflict:
            # Another process delivered or skipped it, or the engine was reset.
            # An epoch-only conflict (a tick or a reset, the event still pending)
            # also starts the count again: correct, only slower to skip. The
            # restarts stay: clearing them would let a moving epoch loop again.
            _ = self._failures.pop(seq, None)
            return
        self._forget_attempts(seq)
        self.skipped.append(Skipped(seq, event_id, attempts, f"{type(error).__name__}: {error}"))

    def _sync_knowledge(self, touched: Collection[str]) -> None:
        """After a commit, outside its transaction: let the knowledge vectors
        follow the ids the decisions touched. On an EmbeddingError, or when
        the index went stale or was rebuilt meanwhile so nothing was written,
        the decisions stand and the ids wait for this Runtime's next sync."""
        if self.index is None or not touched:
            return
        try:
            if not self.index.sync_knowledge(self.knowledge, touched):
                self._pending_knowledge.update(touched)
        except EmbeddingError:
            self._pending_knowledge.update(touched)
            raise

    def _follow_knowledge(self) -> None:
        """At the start of a sync: compare every knowledge item on this
        Runtime's first sync (and after a rebuild), else retry the ids whose
        embedding failed. An EmbeddingError is raised."""
        if self.index is None:
            return
        if not self._knowledge_reconciled:
            if self.index.sync_knowledge(self.knowledge, None):  # else: compare again next time
                self._knowledge_reconciled = True
                self._pending_knowledge.clear()
        elif self._pending_knowledge:
            ids = set(self._pending_knowledge)
            if self.index.sync_knowledge(self.knowledge, ids):  # else: the ids keep waiting
                self._pending_knowledge -= ids

    def _forget_attempts(self, seq: int) -> None:
        """Drop what this process counted for the event at `seq`, its failures
        and its uncounted restarts, once it is delivered or skipped."""
        _ = self._failures.pop(seq, None)
        _ = self._restarts.pop(seq, None)

    def _give_up(self, seq: int) -> int | None:
        """Count a failed attempt; the attempt count when the event is to be
        skipped now, else None. The count is kept until the skip commits."""
        attempts = self._failures.get(seq, 0) + 1
        self._failures[seq] = attempts
        if self.max_failures is None or attempts < self.max_failures:
            return None
        return attempts

    def _want_version(self) -> str | None:
        """The version this engine's state must have been written with. With
        an index it is the JSON of [state_version or None, index fingerprint]:
        the state records which index generation it was built on. Without
        one it is the engine's state_version (None for an engine without one,
        whose knowledge base owner is checked all the same)."""
        return self._want(None)

    def _want(self, generation: int | None) -> str | None:
        """_want_version() for an index generation the caller has read (None:
        read it now)."""
        state_version = getattr(self.engine, "state_version", None)
        if self.index is None:
            return state_version
        fingerprint = self.index.fingerprint(generation)
        return json.dumps([state_version, fingerprint], sort_keys=True, separators=(",", ":"))

    def _check_versions(self) -> None:
        """Runs on every sync, and again when a commit finds the index rebuilt
        or the engine's state under another version. First the index: build it
        on a store that never had one (Index.ensure_current, which embeds with
        no transaction open), and raise IndexMismatch, changing nothing, when
        the store's index settings are not this Runtime's. Then, when the
        stored version differs from _want_version(), drop the engine's state
        and start delivery over, in one short transaction that checks the
        index settings and computes the version again (the index may have
        been rebuilt meanwhile; with other settings, that is IndexMismatch
        and nothing is dropped). A rebuild by any process adds 1 to the index
        generation, so it changes the version of every engine on the store.
        The same transaction empties the knowledge base: the replay promotes
        again what the engine still holds true, and an item it no longer
        promotes would otherwise stay with no engine state left to demote
        it. Knowledge vectors follow on this sync.

        The knowledge base is shared by the store, so it records its owner
        (_owner: the engine's class and version). When another engine, or
        this one under another version, emptied it for itself, this engine
        starts over too, even if its own state still has the right version."""
        if self.index is not None:
            if self.index.ensure_current(self.knowledge):
                self._knowledge_reconciled = False  # compare every item again on this sync
        elif self.vectors is not None:
            check_unindexed(self.vectors)
        want = self._want_version()
        owner = self._owner(want)
        if self.state.version() == want and (self._owner_seen == owner or self.knowledge.owner() == owner):
            self._owner_seen = owner
            return  # the common case takes no lock
        reason = None
        with self.transaction():
            # Again, now that no rebuild can come in between: a version that differs because the
            # index was rebuilt with other settings is a mismatch to report, not a reason to
            # empty what the processes with those settings built.
            self.check_index()
            want = self._want_version()
            owner = self._owner(want)
            recorded = self.knowledge.owner()
            epoch, cursor, stored = self.state.position()
            has_state = cursor > 0 or epoch > 0 or next(self.state.scan(), None) is not None
            # A recorded owner of None is a new store or one written before owners were recorded.
            # It is marked as this engine's, unless it holds items while this engine has no state:
            # an engine with no state did not fill it, so another engine did.
            if recorded is None:
                foreign = not has_state and bool(self.knowledge.all())
            else:
                foreign = recorded != owner
            if stored != want or foreign:
                if foreign or recorded is not None or has_state:  # a first start discards nothing
                    reason = _reset_reason(stored, want, recorded, owner, foreign)
                self.state.reset(want)
                self.knowledge.clear()
                self._knowledge_reconciled = False  # drop the vectors of what was removed
            self.knowledge.set_owner(owner)
        if reason is not None:  # logged once the reset has committed
            log.warning(
                "%s starts over from the first event and empties the knowledge base: %s",
                type(self.engine).__qualname__,
                reason,
            )
        self._owner_seen = None  # read it again once the transaction has committed

    def _owner(self, want: str | None) -> str:
        """The knowledge base's owner for this engine with its state under
        `want`: the engine's class and that version (None for an engine with
        no state_version and no index, which is checked all the same). Another engine, or this
        one under another version, emptied the knowledge base for itself, so
        this engine's state no longer matches it."""
        cls = type(self.engine)
        return json.dumps([f"{cls.__module__}:{cls.__qualname__}", want], separators=(",", ":"))

    def tick(self, now: datetime) -> None:
        """Deliver what is pending, then let time pass: engine.tick runs with
        no write transaction open, on the state at the cursor, and its result
        is committed in one short transaction with the checks of a delivery
        (the cursor stays). If the epoch, the cursor, the index generation or
        the engine's version moved meanwhile (another process delivered,
        ticked or reset, or the index was rebuilt), the result is dropped; the
        next tick runs again. When the index was rebuilt with other settings
        than this Runtime's, IndexMismatch is raised as well. A tick that decides nothing and writes no state
        commits nothing: it takes no write lock and leaves the epoch alone,
        so it never refuses another process's observe."""
        self.sync()
        epoch, cursor, _ = self.state.position()  # one read, before the state the engine reads
        generation = None if self.index is None else self.index.generation()
        staged = self._staged()
        decisions = list(self.engine.tick(now, self._ctx(staged, cursor)))
        if not decisions and not staged.writes and not staged.deletes:
            return
        try:
            with self.transaction():
                if self._moved(epoch, cursor, generation, cursor) is not None:
                    # Dropped either way; a rebuild with other settings is reported, as sync does.
                    self.check_index()
                    return
                touched, verdicts = self._commit(decisions, staged, cursor, epoch, cursor, now)
        except CursorConflict:
            return  # another process delivered, ticked or reset first
        self.verdicts.extend(verdicts)
        self._sync_knowledge(touched)

    def handoff(
        self, query: str, caller: Caller, scope: Scope, k: int = 6, *, embedding_down: bool = False
    ) -> list[Handoff]:
        """Deliver what waits, then ask the engine. During an embedding outage
        reads still answer, from what was delivered (see _handoff)."""
        return self._handoff(query, caller, scope, k, embedding_down)[0]

    def _handoff(
        self, query: str, caller: Caller, scope: Scope, k: int, embedding_down: bool = False
    ) -> tuple[list[Handoff], bool]:
        """handoff, and whether embedding was down. Events that cannot be indexed
        stay waiting for a later sync. When embedding is down, or the engine's
        similarity search cannot embed the query, the engine answers with
        `ctx.similar` None, as when no index is configured (text search only).
        `embedding_down`: the caller has just seen an EmbeddingError (a tick in
        the same tool call), so nothing is tried again before answering."""
        down = embedding_down
        try:
            if not down:
                self.sync()
        except EmbeddingError:
            down = True
        staged = self._staged(read_only=True)
        ctx = self._ctx(staged, self.state.cursor())
        if down:
            ctx = replace(ctx, similar=None)  # do not wait on another failing request
        try:
            handoffs = self.engine.handoff(query, caller, scope, ctx, k)
        except EmbeddingError:
            if ctx.similar is None:
                raise
            down = True
            handoffs = self.engine.handoff(query, caller, scope, replace(ctx, similar=None), k)
        return [h for h in handoffs if self._may_see(h, caller, scope)][:k], down

    def recall(
        self, query: str, caller: Caller, scope: Scope, event_id: str, k: int = 6, *, embedding_down: bool = False
    ) -> list[Handoff]:
        """handoff, then record what was handed off as a recall event (refs = ids,
        repo and conditions = the caller's repo and context). The recall event
        is personal whatever scope was searched: a query says what someone is
        working on, and is not shared by searching widely. An embedding outage
        does not fail it: the answer comes from what was delivered, and the
        recall event is stored and waits like any other."""
        handoffs, down = self._handoff(query, caller, scope, k, embedding_down)
        event = Event(
            id=event_id, kind="recall", at=caller.at, user=caller.user, team=caller.team,
            session=caller.session, scope="personal", text=query, agent=caller.agent,
            refs=tuple(h.id for h in handoffs), repo=caller.repo, conditions=caller.context,
        )
        if down:
            self.events.append(event)  # delivering now would wait on the outage again
            return handoffs
        try:
            self.append(event)
        except EmbeddingError:
            pass  # stored; it waits for a later sync
        return handoffs

    def _commit(
        self,
        decisions: Sequence[Decision],
        staged: _StagedState,
        expected: int,
        epoch: int,
        cursor: int,
        at: datetime,
    ) -> tuple[list[str], list[Verdict]]:
        """Inside the short commit transaction, after _moved: check the
        decisions, commit the engine's state and cursor (state.commit raises
        CursorConflict if the epoch or cursor moved), apply the accepted
        decisions. Returns the knowledge ids they touched, for the index to
        follow afterwards, and the verdicts, which the caller logs once the
        transaction has committed."""
        pending: dict[str, Knowledge | None] = {}  # id -> item, or None when demoted
        accepted: list[Decision] = []
        verdicts: list[Verdict] = []
        for decision in decisions:
            reason = self._check(decision, pending)
            verdicts.append(Verdict(decision, reason is None, reason, at))
            if reason is not None:
                continue
            accepted.append(decision)
            if isinstance(decision, Promote):
                pending[decision.item.id] = decision.item
            else:
                pending[decision.id] = None
        self.state.commit(expected, cursor, staged.writes, staged.deletes, epoch=epoch)
        for decision in accepted:
            if isinstance(decision, Promote):
                self.knowledge.put(decision.item)
            else:
                self.knowledge.remove(decision.id)
        return list(pending), verdicts

    def _current(self, id: str, pending: dict[str, Knowledge | None]) -> Knowledge | None:
        found = pending.get(id, _ABSENT)
        if found is not _ABSENT:
            return cast("Knowledge | None", found)
        items = self.knowledge.get([id])
        return items[0] if items else None

    def _check(self, decision: object, pending: dict[str, Knowledge | None]) -> str | None:
        if isinstance(decision, Promote):
            item = decision.item
            if not item.id:
                return "empty id"
            return self._check_sources(item.sources, item.scope, item.owner)
        if isinstance(decision, Demote):
            current = self._current(decision.id, pending)
            if current is None:
                return f"no knowledge item {decision.id!r}"
            return self._check_sources(decision.sources, current.scope, current.owner)
        return f"not a decision: {type(decision).__name__}"

    def _check_sources(self, sources: tuple[str, ...], scope: Scope, owner: str) -> str | None:
        if not sources:
            return "no sources"
        found = {e.id: e for e in self.events.get(sources)}
        missing = [s for s in sources if s not in found]
        if missing:
            return f"unknown sources: {missing}"
        hidden = [e.id for e in found.values() if not audience_sees(e, scope, owner)]
        if hidden:
            return f"sources not visible to the {scope} audience {owner!r}: {hidden}"
        return None

    def _may_see(self, handoff: Handoff, caller: Caller, scope: Scope) -> bool:
        if not handoff.sources:
            return False
        found = self.events.get(handoff.sources)
        if {e.id for e in found} != set(handoff.sources):
            return False
        if not all(event_visible(e, caller, scope) for e in found):
            return False
        items = self.knowledge.get([handoff.id])
        return not items or knowledge_visible(items[0], caller, scope)


def _reset_reason(stored: str | None, want: str | None, recorded: str | None, owner: str, foreign: bool) -> str:
    """What differed when an engine starts over, for the log: its state's version, or the owner of
    the shared knowledge base. A version with an index holds its fingerprint (model, threshold,
    store, generation), so two processes with different index settings show here."""
    if recorded is None and foreign:
        return "the knowledge base has no recorded owner but holds items, and this engine has no state"
    if stored != want:
        return f"its state was written under version {stored!r}, and it now runs under {want!r}"
    return f"the knowledge base belongs to {recorded!r}, not {owner!r}"
