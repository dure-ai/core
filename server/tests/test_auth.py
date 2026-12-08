import argparse
import json
from contextlib import closing
from datetime import UTC, datetime, timedelta

import pytest
from cortex_mem_server import server as srv
from cortex_mem_server.auth import (
    ADMIN,
    APPROVE,
    READ,
    RETRACT,
    WRITE_PERSONAL,
    WRITE_TEAM,
    MemoryTokenStore,
    PostgresTokenStore,
    Relations,
    RelationsFile,
    StaticTokenVerifier,
    TokenRecord,
    check_scopes,
    hash_token,
    issue,
    write_limit,
)
from cortex_mem_server.cli import token_command
from starlette.testclient import TestClient

from cortex_mem.store.sqlite import SqliteDatabase

T0 = datetime(2026, 12, 8, tzinfo=UTC)

RELATIONS = """
[teams.payments]
members = ["alice", "bob"]
repos = ["acme/api", "acme/billing-*"]

[teams.platform]
members = ["carol"]
repos = ["acme/infra"]

[repo_defaults]
"acme/*" = "team"
"""


# ── tokens ──────────────────────────────────────────────────────────────────


def test_issue_stores_only_the_hash_with_the_kind_s_defaults():
    store = MemoryTokenStore()
    raw, record = issue(store, "alice", "agent", "op", T0)

    assert raw.startswith("dure_agt_")
    assert store.find(hash_token(raw)) == record
    assert raw not in repr(store.list())
    assert record.scopes == tuple(sorted((READ, WRITE_PERSONAL, WRITE_TEAM)))
    assert record.expires_at == T0 + timedelta(days=30)
    assert issue(store, "alice", "human", "op", T0)[1].expires_at == T0 + timedelta(days=90)


@pytest.mark.parametrize(
    "kind, scopes",
    [("agent", [RETRACT]), ("agent", [ADMIN]), ("agent", [APPROVE]), ("human", [APPROVE]), ("ci", [READ]), ("ci", [])],
)
def test_a_kind_may_hold_only_its_own_scopes(kind, scopes):
    with pytest.raises(ValueError):
        check_scopes(kind, scopes)


def test_write_limit_is_the_widest_write_scope():
    assert write_limit([READ, WRITE_PERSONAL, WRITE_TEAM]) == "team"
    assert write_limit([READ, WRITE_PERSONAL]) == "personal"
    assert write_limit([READ]) is None


def test_revoked_and_expired_tokens_are_refused_and_use_is_recorded():
    store = MemoryTokenStore()
    now = [T0]
    verifier = StaticTokenVerifier(store, clock=lambda: now[0])
    raw, _ = issue(store, "alice", "agent", "op", T0, expires_days=1)

    assert verifier.lookup(raw) is not None
    assert store.list()[0].last_used_at == T0
    assert verifier.lookup("dure_agt_not-a-token") is None
    assert verifier.lookup("") is None
    now[0] = T0 + timedelta(days=1)
    assert verifier.lookup(raw) is None  # expired
    raw2, record2 = issue(store, "alice", "agent", "op", T0)
    assert store.revoke(record2.id, "op", T0)
    assert not store.revoke(record2.id, "op", T0)  # already revoked
    assert verifier.lookup(raw2) is None


def test_postgres_token_store_round_trips(pg_schema):
    with closing(PostgresTokenStore(pg_schema)) as store:
        raw, record = issue(store, "alice", "human", "op", T0, scopes=[READ, RETRACT], note="laptop")
        assert store.find(hash_token(raw)) == record
        store.touch(record.id, T0 + timedelta(hours=1))
        assert store.list("alice")[0].last_used_at == T0 + timedelta(hours=1)
        assert store.list("bob") == []
        assert store.revoke(record.id, "op", T0)
        assert store.find(hash_token(raw)).revoked_at == T0
    with closing(PostgresTokenStore(pg_schema)) as again:  # a second start keeps the table
        assert [r.id for r in again.list()] == [record.id]


def test_token_cli_issues_lists_and_revokes(monkeypatch):
    monkeypatch.setenv("CORTEX_USER", "op")
    store = MemoryTokenStore()
    ns = argparse.Namespace
    issued = token_command(
        store, ns(token_command="issue", user="alice", kind="agent", scope=None, expires_days=None, note=""), T0
    )
    listed = token_command(store, ns(token_command="list", user=None), T0)
    revoked = token_command(store, ns(token_command="revoke", id=issued["id"]), T0)

    assert issued["token"].startswith("dure_agt_") and issued["created_by"] == "op"
    assert "token" not in listed["tokens"][0] and listed["tokens"][0]["id"] == issued["id"]
    assert revoked == {"revoked": issued["id"]}
    with pytest.raises(SystemExit):
        token_command(
            store, ns(token_command="issue", user="alice", kind="agent", scope=[RETRACT], expires_days=None, note=""),
            T0,
        )


# ── relations ───────────────────────────────────────────────────────────────


def test_relations_name_one_team_per_person_and_owned_repos():
    relations = Relations.parse(RELATIONS)

    assert relations.team_of("bob") == "payments"
    assert relations.team_of("dave") is None
    assert relations.owns("payments", "acme/billing-eu")
    assert not relations.owns("platform", "acme/api")
    assert not relations.owns(None, "acme/api")


@pytest.mark.parametrize(
    "text",
    [
        '[teams.a]\nmembers = ["x"]\n[teams.b]\nmembers = ["x"]\n',  # one person in two teams
        '[repo_defaults]\n"acme/*" = "public"\n',
        "[groups]\n",
    ],
)
def test_bad_relations_are_refused(text):
    with pytest.raises(ValueError):
        Relations.parse(text)


def test_relations_file_reloads_keeps_the_last_good_one_and_refuses_when_gone(tmp_path):
    path = tmp_path / "relations.toml"
    path.write_text(RELATIONS)
    now = [0.0]
    file = RelationsFile(path, check_every=60, clock=lambda: now[0])

    path.write_text(RELATIONS.replace('members = ["carol"]', 'members = ["carol", "dave"]'))
    assert file.current().team_of("dave") is None  # not checked again yet
    now[0] = 61
    assert file.current().team_of("dave") == "platform"
    path.write_text("[teams.a\n")
    now[0] = 200
    assert file.current().team_of("dave") == "platform"  # the change does not parse
    path.unlink()
    now[0] = 300
    with pytest.raises(OSError):
        file.current()


# ── over HTTP ───────────────────────────────────────────────────────────────


class Http:
    def __init__(self, tmp_path):
        self.store = MemoryTokenStore()
        path = tmp_path / "relations.toml"
        path.write_text(RELATIONS)
        base = srv.Service(SqliteDatabase(), "promote_all", user="", team="", session="")
        self.db = base.runtime.events
        self.server = srv.build_http(base, StaticTokenVerifier(self.store), RelationsFile(path), "http://127.0.0.1")
        app = self.server.streamable_http_app(stateless_http=True, json_response=True)
        self.client = TestClient(app, base_url="http://127.0.0.1:8765")
        self._ids = 0

    def token(self, user, kind="agent", scopes=None):
        return issue(self.store, user, kind, "op", datetime.now(UTC), scopes=scopes)[0]

    def call(self, token, tool, **arguments):
        self._ids += 1
        headers = {"Accept": "application/json, text/event-stream", "MCP-Protocol-Version": "2025-06-18"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        body = {"jsonrpc": "2.0", "id": self._ids, "method": "tools/call",
                "params": {"name": tool, "arguments": arguments}}
        response = self.client.post("/mcp", json=body, headers=headers)
        if response.status_code != 200:
            return response.status_code
        result = response.json()["result"]
        if result["isError"]:
            return result["content"][0]["text"]
        return result["structuredContent"]

    def recall(self, token, query, **arguments):
        return [m["content"] for m in self.call(token, "recall", query=query, **arguments)["memories"]]

    def post(self, path, token, body):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        return self.client.post(path, json=body, headers=headers)


@pytest.fixture
def http(tmp_path):
    h = Http(tmp_path)
    with h.client:
        yield h
    srv._http = None  # the stdio tools must not see this test's server


def test_requests_without_a_usable_token_are_refused(http):
    raw = http.token("alice")
    http.store.revoke(http.store.list()[0].id, "op", T0)

    assert http.call(None, "recall", query="x") == 401
    assert http.call("dure_agt_made-up", "recall", query="x") == 401
    assert http.call(raw, "recall", query="x") == 401  # revoked
    assert http.call(http.token("ci-bot", "ci"), "recall", query="x") == 403  # no memory:read


def test_a_read_only_token_cannot_write(http):
    reader = http.token("alice", scopes=[READ])

    assert "insufficient_scope" in http.call(reader, "record_episode", text="deploy uses tags")
    assert "insufficient_scope" in http.call(reader, "report_outcome", outcome="failure", refs=["x"])


def test_personal_records_reach_only_their_writer(http):
    alice, bob = http.token("alice"), http.token("bob")
    http.call(alice, "record_episode", text="my deploy alias is dpl", scope="personal")

    assert http.recall(alice, "deploy alias") == ["my deploy alias is dpl"]
    assert http.recall(bob, "deploy alias") == []


def test_team_records_reach_the_team_and_no_one_else(http):
    alice, bob, carol = http.token("alice"), http.token("bob"), http.token("carol")
    recorded = http.call(alice, "record_episode", text="api deploys use release tags", repo="acme/api")

    assert recorded["scope"] == "team"
    assert http.recall(bob, "deploy release tags") == ["api deploys use release tags"]
    assert http.recall(carol, "deploy release tags") == []


def test_naming_another_team_s_repo_does_not_widen_what_is_written(http):
    carol = http.token("carol")

    assert http.call(carol, "record_episode", text="api runs on port 8080", repo="acme/api")["scope"] == "personal"
    assert http.recall(http.token("bob"), "api port") == []


def test_the_token_s_write_scope_caps_the_repo_default(http):
    personal_only = http.token("alice", scopes=[READ, WRITE_PERSONAL])

    recorded = http.call(personal_only, "record_episode", text="billing retries twice", repo="acme/billing-eu")
    assert recorded["scope"] == "personal"
    assert http.recall(http.token("bob"), "billing retries") == []


def test_someone_in_no_team_keeps_personal_records_only(http):
    dave = http.token("dave")

    assert http.call(dave, "record_episode", text="cache ttl is 60s", scope="team")["scope"] == "personal"
    assert http.recall(http.token("alice"), "cache ttl") == []
    assert http.recall(dave, "cache ttl") == ["cache ttl is 60s"]


def _team_item(http, token, text="api deploys use release tags"):
    http.call(token, "record_episode", text=text, repo="acme/api")
    found = http.call(token, "recall", query=text)["memories"]
    assert found[0]["status"] == "knowledge"
    return found[0]["id"]


def test_a_person_retracts_their_team_s_knowledge_as_a_human_judgement(http):
    item = _team_item(http, http.token("alice"))
    response = http.post("/v1/retract", http.token("bob", "human", [READ, RETRACT]), {"id": item, "reason": "replaced"})

    assert response.status_code == 200, response.text
    outcome = http.db.get([response.json()["outcome"]])[0]
    assert (outcome.kind, outcome.outcome, outcome.signal, outcome.refs, outcome.user) == (
        "outcome", "failure", "human", (item,), "bob"
    )
    assert outcome.scope == "team"  # the team that sees the item sees the judgement


def test_retraction_is_refused_to_agents_other_teams_and_bad_requests(http):
    item = _team_item(http, http.token("alice"))
    carol = http.token("carol", "human", [READ, RETRACT])
    bob = http.token("bob", "human", [READ, RETRACT])

    assert http.post("/v1/retract", None, {"id": item}).status_code == 401
    assert http.post("/v1/retract", http.token("alice"), {"id": item}).status_code == 403  # agent token
    assert http.post("/v1/retract", http.token("bob", "human"), {"id": item}).status_code == 403  # no retract scope
    assert http.post("/v1/retract", carol, {"id": item}).status_code == 403  # another team's item
    assert http.post("/v1/retract", bob, {"id": "no-such-item"}).status_code == 404
    assert http.post("/v1/retract", bob, {"reason": "x"}).status_code == 400
    assert not [e for _, e in http.db.since(0) if e.kind == "outcome"]


def test_only_a_person_s_token_may_retract_even_if_the_store_says_otherwise(http):
    """issue never gives an agent RETRACT; a row written into the store some
    other way must not either."""
    item = _team_item(http, http.token("alice"))
    raw = "dure_agt_written-by-hand"
    http.store.add(
        TokenRecord(id="hand", user="bob", kind="agent", scopes=(READ, RETRACT), created_by="db", created_at=T0),
        hash_token(raw),
    )

    assert http.post("/v1/retract", raw, {"id": item}).status_code == 403


def test_deletion_needs_an_admin_and_is_not_built_yet(http):
    assert http.post("/v1/delete", http.token("bob", "human"), {"id": "x"}).status_code == 403
    response = http.post("/v1/delete", http.token("bob", "human", [READ, ADMIN]), {"id": "x"})
    assert response.status_code == 501
    assert json.loads(response.text)["error"] == "not_implemented"
