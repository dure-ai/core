import contextlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from cortex_mem.embed import EmbeddingError, EmbeddingRejected, UpstageEmbedder

KEY = "sk-test-secret"


class Fake:
    def __init__(self):
        self.requests = []
        self.status = 200  # or callable(request_json) -> int
        self.body = None  # callable(request_json) -> bytes/obj, or None for default
        self.delay = 0.0
        self.base_url = ""
        self.headers = {}  # extra response headers, such as Location


def _default(req):
    return {
        "data": [{"index": i, "embedding": [float(len(t)), 1.0, 0.0]} for i, t in enumerate(req["input"])]
    }


@pytest.fixture
def fake():
    state = Fake()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            req = json.loads(raw)
            state.requests.append({"path": self.path, "headers": dict(self.headers), "json": req})
            if state.delay:
                time.sleep(state.delay)
            body = state.body(req) if state.body else _default(req)
            payload = body if isinstance(body, bytes) else json.dumps(body).encode()
            try:
                self.send_response(state.status(req) if callable(state.status) else state.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                for name, value in state.headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(payload)
            except OSError:
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    state.base_url = f"http://127.0.0.1:{server.server_address[1]}"
    yield state
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def make(fake, **kw):
    return UpstageEmbedder(KEY, "p-model", "q-model", base_url=fake.base_url, **kw)


def test_posts_the_texts_to_the_embeddings_endpoint(fake):
    make(fake).embed(["a", "b"], "passage")
    (r,) = fake.requests
    assert r["path"] == "/embeddings"
    headers = {k.lower(): v for k, v in r["headers"].items()}
    assert headers["authorization"] == f"Bearer {KEY}"
    assert headers["content-type"] == "application/json"
    assert r["json"] == {"model": "p-model", "input": ["a", "b"]}


def test_query_kind_uses_the_query_model(fake):
    make(fake).embed(["a"], "query")
    assert fake.requests[0]["json"]["model"] == "q-model"


def test_results_follow_the_index_field(fake):
    fake.body = lambda req: {"data": [{"index": 1, "embedding": [2.0]}, {"index": 0, "embedding": [1.0]}]}
    assert make(fake).embed(["a", "b"], "passage") == [[1.0], [2.0]]


def test_batches_large_inputs(fake):
    out = make(fake, batch=2).embed(["a", "bb", "ccc", "dddd", "eeeee"], "passage")
    assert len(fake.requests) == 3
    assert [v[0] for v in out] == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_dim_is_known_after_the_first_call(fake):
    emb = make(fake)
    with pytest.raises(ValueError):
        _ = emb.dim
    emb.embed(["a"], "passage")
    assert emb.dim == 3


def test_http_error_raises_embedding_error_without_the_key(fake):
    fake.status = 500
    fake.body = lambda req: {"error": "boom"}
    emb = make(fake)
    with pytest.raises(EmbeddingError) as info:
        emb.embed(["a"], "passage")
    assert "500" in str(info.value)
    assert KEY not in str(info.value)
    assert KEY not in repr(emb)
    assert repr(emb) == "UpstageEmbedder(passage_model='p-model', query_model='q-model')"


def test_count_mismatch_raises(fake):
    fake.body = lambda req: {"data": [{"index": 0, "embedding": [1.0]}]}
    with pytest.raises(EmbeddingError):
        make(fake).embed(["a", "b"], "passage")


def test_timeout_raises_embedding_error(fake):
    fake.delay = 1.0
    with pytest.raises(EmbeddingError):
        make(fake, timeout=0.2).embed(["a"], "passage")


def test_empty_input_makes_no_request(fake):
    assert make(fake).embed([], "passage") == []
    assert fake.requests == []


def test_truncated_body_raises_embedding_error(fake):
    import socket

    # Raw server that promises more bytes than it sends, then closes.
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)

    def serve():
        conn, _ = srv.accept()
        conn.recv(65536)
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 500\r\n\r\n{\"data\"")
        conn.close()

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    emb = UpstageEmbedder(KEY, "p", "q", base_url=f"http://127.0.0.1:{srv.getsockname()[1]}")
    try:
        with pytest.raises(EmbeddingError) as info:
            emb.embed(["a"], "passage")
    finally:
        srv.close()
        t.join(timeout=5)
    assert KEY not in str(info.value)


def test_duplicate_index_raises(fake):
    fake.body = lambda req: {"data": [{"index": 0, "embedding": [1.0]}, {"index": 0, "embedding": [2.0]}]}
    with pytest.raises(EmbeddingError):
        make(fake).embed(["a", "b"], "passage")


def test_out_of_range_index_raises(fake):
    fake.body = lambda req: {"data": [{"index": 0, "embedding": [1.0]}, {"index": 5, "embedding": [2.0]}]}
    with pytest.raises(EmbeddingError):
        make(fake).embed(["a", "b"], "passage")


def test_empty_embedding_raises_and_dim_stays_unknown(fake):
    fake.body = lambda req: {"data": [{"index": 0, "embedding": []}]}
    emb = make(fake)
    with pytest.raises(EmbeddingError):
        emb.embed(["a"], "passage")
    with pytest.raises(ValueError):
        _ = emb.dim


def test_inconsistent_lengths_within_a_response_raise(fake):
    fake.body = lambda req: {"data": [{"index": 0, "embedding": [1.0]}, {"index": 1, "embedding": [1.0, 2.0]}]}
    emb = make(fake)
    with pytest.raises(EmbeddingError):
        emb.embed(["a", "b"], "passage")
    with pytest.raises(ValueError):
        _ = emb.dim


def test_length_change_on_a_later_call_raises(fake):
    emb = make(fake)
    emb.embed(["a"], "passage")
    fake.body = lambda req: {"data": [{"index": 0, "embedding": [1.0, 2.0]}]}
    with pytest.raises(EmbeddingError):
        emb.embed(["a"], "passage")
    assert emb.dim == 3


# ── keys that cannot go into a header ───────────────────────────────────────


@pytest.fixture
def offline(monkeypatch):
    """Fail the test if anything opens a connection."""
    import http.client

    def connect(self):
        raise AssertionError("a test tried to open a network connection")

    monkeypatch.setattr(http.client.HTTPConnection, "connect", connect)


def _everything(exc):
    import traceback

    return "".join(traceback.format_exception(exc)) + repr(exc) + repr(exc.__context__) + repr(exc.__cause__)


BAD_KEYS = ["sk-line\r\nX-Injected: 1", "sk-bare\n", "sk-tab\tkey", "sk-한글-key", "sk-nul\x00key", "sk-del\x7fkey"]


@pytest.mark.parametrize("key", BAD_KEYS + [""])
def test_constructor_rejects_a_key_that_cannot_go_into_a_header(key, offline):
    with pytest.raises(ValueError) as info:
        UpstageEmbedder(key, "p", "q")
    if key:
        assert key not in _everything(info.value)
        assert key.strip() not in str(info.value)


@pytest.mark.parametrize("key", ["sk-line\r\nX-Injected: 1", "sk-한글-key"])
def test_a_bad_key_that_reaches_the_request_becomes_an_embedding_error(key, offline):
    emb = UpstageEmbedder(KEY, "p", "q", base_url="http://127.0.0.1:9")
    emb._api_key = key  # past the constructor check, as a subclass or a later change could do
    with pytest.raises(EmbeddingError) as info:
        emb.embed(["a"], "passage")
    assert key not in _everything(info.value)
    assert info.value.__context__ is None and info.value.__cause__ is None


# A 4xx for one text is that text's fault only when the model works (contract §5).


def test_a_400_for_one_text_after_a_success_is_still_checked_with_a_probe(fake):
    emb = make(fake)
    emb.embed(["ok"], "passage")
    fake.status = lambda req: 400 if req["input"] == ["far too long"] else 200
    with pytest.raises(EmbeddingRejected) as info:
        emb.embed(["far too long"], "passage")
    assert KEY not in str(info.value)
    assert [r["json"]["input"] for r in fake.requests] == [["ok"], ["far too long"], [UpstageEmbedder.PROBE]]


def test_every_text_refused_after_a_success_is_an_outage(fake):
    """A model that answered once can be retired, or the request format change: then every text gets
    a 400, and each must stay waiting rather than be indexed for good without a vector."""
    emb = make(fake)
    emb.embed(["ok"], "passage")
    fake.status = 400
    for text in ("a", "b"):
        with pytest.raises(EmbeddingError) as info:
            emb.embed([text], "passage")
        assert not isinstance(info.value, EmbeddingRejected)


def test_a_400_for_one_text_is_checked_with_a_probe_first(fake):
    fake.status = lambda req: 400 if req["input"] == ["far too long"] else 200
    emb = make(fake)
    with pytest.raises(EmbeddingRejected):
        emb.embed(["far too long"], "query")
    assert [(r["json"]["model"], r["json"]["input"]) for r in fake.requests] == [
        ("q-model", ["far too long"]), ("q-model", [UpstageEmbedder.PROBE])]


def test_a_400_the_probe_gets_too_is_an_outage(fake):
    fake.status = 400  # e.g. a model name the API does not know
    with pytest.raises(EmbeddingError) as info:
        make(fake).embed(["x"], "passage")
    assert not isinstance(info.value, EmbeddingRejected)


@pytest.mark.parametrize("status", [401, 403, 404, 429, 500, 503])
def test_other_statuses_are_outages(fake, status):
    emb = make(fake)
    emb.embed(["ok"], "passage")
    fake.status = status
    with pytest.raises(EmbeddingError) as info:
        emb.embed(["x"], "passage")
    assert not isinstance(info.value, EmbeddingRejected)


def test_a_400_for_several_texts_is_not_a_rejection(fake):
    emb = make(fake)
    emb.embed(["ok"], "passage")
    fake.status = 400
    with pytest.raises(EmbeddingError) as info:
        emb.embed(["a", "b"], "passage")  # the index then tries them one at a time
    assert not isinstance(info.value, EmbeddingRejected)


# ── redirects ───────────────────────────────────────────────────────────────


@contextlib.contextmanager
def _elsewhere():
    """Another host (localhost, not 127.0.0.1) that records every request it gets."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def _record(self):
            seen.append((self.command, self.headers.get("Authorization")))
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = do_POST = _record

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield f"http://localhost:{server.server_address[1]}", seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_a_redirect_is_refused_and_the_key_never_leaves_base_url(fake, code):
    with _elsewhere() as (url, seen):
        fake.status = code
        fake.headers["Location"] = url + "/embeddings"

        with pytest.raises(EmbeddingError, match=f"HTTP {code}") as info:
            make(fake).embed(["a", "b"], "passage")

    assert seen == []
    assert len(fake.requests) == 1
    assert KEY not in str(info.value)


def test_a_redirect_for_one_text_is_an_outage_not_a_refused_text(fake):
    with _elsewhere() as (url, seen):
        fake.status = 302
        fake.headers["Location"] = url + "/embeddings"

        with pytest.raises(EmbeddingError) as info:
            make(fake).embed(["a"], "passage")

    assert not isinstance(info.value, EmbeddingRejected)
    assert seen == []


def test_no_key_sends_no_authorization_header(fake):
    UpstageEmbedder(None, "p-model", "q-model", base_url=fake.base_url).embed(["a"], "passage")
    (r,) = fake.requests
    headers = {k.lower() for k in r["headers"]}
    assert "authorization" not in headers
    assert r["json"] == {"model": "p-model", "input": ["a"]}


def test_an_empty_key_is_still_rejected_rather_than_read_as_no_key():
    with pytest.raises(ValueError):
        UpstageEmbedder("", "p-model", "q-model")
