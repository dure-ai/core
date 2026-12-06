import importlib.util
import json
import os
import random
import subprocess
import sys
import threading
from dataclasses import FrozenInstanceError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from cortex_mem.embed import HashEmbedder, cosine, float32

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "grouping_report.py"


def _load():
    spec = importlib.util.spec_from_file_location("grouping_report", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


grouping_report = _load()

PAIRS = [
    {"a": "deploy uses vendor v2", "b": "deploy uses vendor v2", "same": True},
    {"a": "payments run on stripe", "b": "payments run on stripe", "same": True},
    {"a": "deploy uses vendor v2", "b": "deploy uses vendor v3", "same": False},
    {"a": "payments run on stripe", "b": "payments run on paypal", "same": False},
]


def _env_without_key():
    env = {k: v for k, v in os.environ.items() if k not in ("UPSTAGE_API_KEY", "EMBEDDING_API_KEY")}
    return env


def _run(args, env=None):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        env=env if env is not None else _env_without_key(),
        cwd=ROOT,
        check=False,
    )


def _write_pairs(tmp_path, pairs=PAIRS):
    path = tmp_path / "pairs.jsonl"
    path.write_text("\n".join(json.dumps(p) for p in pairs) + "\n", encoding="utf-8")
    return path


def test_identical_text_pairs_are_grouped_even_at_threshold_one():
    rows = grouping_report.report(
        [p for p in PAIRS if p["same"]], HashEmbedder(), [1.0]
    )
    assert rows[0].same_rate == 1.0
    assert rows[0].n_same == 2


def test_report_returns_one_row_per_threshold_with_pair_counts():
    thresholds = [0.5, 0.9]
    rows = grouping_report.report(PAIRS, HashEmbedder(), thresholds)
    assert [r.threshold for r in rows] == thresholds
    assert all(r.n_same == 2 and r.n_rival == 2 for r in rows)


def test_rates_are_zero_when_no_pairs_of_that_kind():
    rows = grouping_report.report(
        [p for p in PAIRS if p["same"]], HashEmbedder(), [0.5]
    )
    assert rows[0].n_rival == 0
    assert rows[0].rival_rate == 0.0


def test_row_is_frozen():
    row = grouping_report.Row(
        threshold=0.5,
        same_rate=1.0,
        grouped_same_rate=1.0,
        rival_rate=0.0,
        grouped_rival_rate=0.0,
        n_same=1,
        n_rival=0,
    )
    with pytest.raises(FrozenInstanceError):
        row.threshold = 0.9


def test_cli_prints_header_one_line_per_threshold_and_summary(tmp_path):
    path = _write_pairs(tmp_path)
    result = _run([str(path), "--embedder", "hash", "--thresholds", "0.5,0.9,1.0"])
    assert result.returncode == 0, result.stderr
    lines = result.stdout.strip().splitlines()
    assert lines[0].split("\t") == [
        "threshold", "same_rate", "grouped_same_rate", "rival_rate", "grouped_rival_rate", "n_same", "n_rival"
    ]
    rows = [line.split("\t") for line in lines[1:4]]
    assert [r[0] for r in rows] == ["0.5", "0.9", "1.0"]
    assert all(len(r) == 7 for r in rows)
    assert rows[-1][1] == "1.000"
    assert len(lines) == 6
    assert "rival_rate and grouped_rival_rate <= 0.01" in lines[-2]
    assert "over 10 sampled orders " in lines[-1]  # the file order and 9 seeded shuffles by default


def test_cli_default_thresholds_are_seven(tmp_path):
    path = _write_pairs(tmp_path)
    result = _run([str(path), "--embedder", "hash"])
    assert result.returncode == 0, result.stderr
    lines = result.stdout.strip().splitlines()
    assert len(lines) == 1 + 7 + 2


def test_cli_upstage_without_key_exits_2_with_message(tmp_path):
    path = _write_pairs(tmp_path)
    result = _run(
        [str(path), "--embedder", "upstage", "--passage-model", "p", "--query-model", "q"]
    )
    assert result.returncode == 2
    assert "UPSTAGE_API_KEY" in result.stderr


def test_cli_upstage_without_models_exits_2(tmp_path):
    path = _write_pairs(tmp_path)
    env = _env_without_key()
    env["UPSTAGE_API_KEY"] = "test-key"
    result = _run([str(path), "--embedder", "upstage"], env=env)
    assert result.returncode == 2
    assert "--passage-model" in result.stderr or "--query-model" in result.stderr
    assert "test-key" not in result.stdout + result.stderr


def test_embedding_error_exits_1_without_leaking_the_key(tmp_path, monkeypatch, capsys):
    from cortex_mem.embed import EmbeddingError

    class FailingEmbedder:
        def __init__(self, api_key, passage_model, query_model):
            self._key = api_key

        def embed(self, texts, kind):
            raise EmbeddingError("embedding request failed with HTTP 401")

    monkeypatch.setattr(grouping_report, "UpstageEmbedder", FailingEmbedder)
    monkeypatch.setenv("UPSTAGE_API_KEY", "sk-secret-test")
    path = _write_pairs(tmp_path)
    rc = grouping_report.main(
        [str(path), "--embedder", "upstage", "--passage-model", "p", "--query-model", "q"]
    )
    captured = capsys.readouterr()
    assert rc == 1
    assert "error: embedding request failed with HTTP 401" in captured.err
    assert "sk-secret-test" not in captured.out + captured.err


def test_malformed_json_line_is_reported_with_its_line_number(tmp_path):
    path = tmp_path / "pairs.jsonl"
    path.write_text(json.dumps(PAIRS[0]) + "\n{not json\n", encoding="utf-8")
    result = _run([str(path), "--embedder", "hash"])
    assert result.returncode == 2
    assert f"{path}:2:" in result.stderr


def test_non_bool_same_is_rejected_and_not_coerced(tmp_path):
    path = tmp_path / "pairs.jsonl"
    bad = {"a": "x", "b": "y", "same": "false"}
    path.write_text(json.dumps(PAIRS[0]) + "\n" + json.dumps(bad) + "\n", encoding="utf-8")
    result = _run([str(path), "--embedder", "hash"])
    assert result.returncode == 2
    assert f"{path}:2:" in result.stderr
    assert "same" in result.stderr


@pytest.mark.parametrize("value", ["0.5,1.5", "abc", "-0.1", ""])
def test_bad_threshold_exits_2(tmp_path, value):
    path = _write_pairs(tmp_path)
    result = _run([str(path), "--embedder", "hash", "--thresholds", value])
    assert result.returncode == 2
    assert "threshold" in result.stderr


def test_empty_file_exits_2_and_asks_for_both_kinds(tmp_path):
    path = tmp_path / "pairs.jsonl"
    path.write_text("", encoding="utf-8")
    result = _run([str(path), "--embedder", "hash"])
    assert result.returncode == 2
    assert "both" in result.stderr


def test_file_without_rival_pairs_exits_2(tmp_path):
    path = _write_pairs(tmp_path, [PAIRS[0], PAIRS[1]])
    result = _run([str(path), "--embedder", "hash"])
    assert result.returncode == 2
    assert "both" in result.stderr


def _offline_upstage(monkeypatch):
    """Record the Authorization header the embedder would send, then fail
    like an unreachable server; nothing touches the network."""
    import urllib.error

    from cortex_mem import embed

    sent = []

    def open_(opener, request, data=None, timeout=None):
        sent.append(request.get_header("Authorization"))
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(embed.urllib.request.OpenerDirector, "open", open_)
    return sent


def test_a_key_ending_in_a_carriage_return_is_stripped(tmp_path, monkeypatch, capsys):
    sent = _offline_upstage(monkeypatch)
    monkeypatch.setenv("UPSTAGE_API_KEY", "sk-secret-cr\r")
    rc = grouping_report.main(
        [str(_write_pairs(tmp_path)), "--embedder", "upstage", "--passage-model", "p", "--query-model", "q"]
    )
    out = capsys.readouterr()
    assert rc == 1  # the offline request failed, as an EmbeddingError
    assert sent == ["Bearer sk-secret-cr"]
    assert "sk-secret-cr" not in out.out + out.err


@pytest.mark.parametrize("key", ["sk-secret\r\nX: 1", "sk-비밀"])
def test_a_key_that_cannot_be_sent_exits_2_without_printing_it(tmp_path, monkeypatch, capsys, key):
    sent = _offline_upstage(monkeypatch)
    monkeypatch.setenv("UPSTAGE_API_KEY", key)
    rc = grouping_report.main(
        [str(_write_pairs(tmp_path)), "--embedder", "upstage", "--passage-model", "p", "--query-model", "q"]
    )
    out = capsys.readouterr()
    assert rc == 2
    assert "UPSTAGE_API_KEY" in out.err
    assert sent == []
    for part in ("sk-secret", "sk-비밀"):
        assert part not in out.out + out.err


# The chain from #38: A-B 0.867, B-C 0.830, A-C 0.570 with the hash embedder.
CHAIN_A = "the staging api listens on port 8080"
CHAIN_B = "the staging api listens on port 8080 behind the proxy on port 9090"
CHAIN_C = "behind the proxy the api is on port 9090"


def test_a_rival_pair_grouped_through_a_chain_counts_in_the_grouped_rate():
    # Arrange: texts first appear in the order A, B, C, which chains A and C through B
    pairs = [{"a": CHAIN_A, "b": CHAIN_B, "same": True}, {"a": CHAIN_A, "b": CHAIN_C, "same": False}]

    # Act
    [row] = grouping_report.report(pairs, HashEmbedder(), [0.7], shuffles=0)

    # Assert
    assert row.rival_rate == 0.0
    assert row.grouped_rival_rate == 1.0


def test_an_order_without_the_chain_groups_no_rival_pair():
    # Arrange: A, C, B: C finds no earlier member at 0.7, and B joins A's group alone
    pairs = [{"a": CHAIN_A, "b": CHAIN_C, "same": False}, {"a": CHAIN_A, "b": CHAIN_B, "same": True}]

    # Act
    [row] = grouping_report.report(pairs, HashEmbedder(), [0.7], shuffles=0)

    # Assert
    assert row.grouped_rival_rate == 0.0


def test_the_grouped_rate_is_the_worst_over_the_seeded_shuffles():
    # Arrange: the file order does not chain, some shuffle of three texts does
    pairs = [{"a": CHAIN_A, "b": CHAIN_C, "same": False}, {"a": CHAIN_A, "b": CHAIN_B, "same": True}]

    # Act
    [row] = grouping_report.report(pairs, HashEmbedder(), [0.7], shuffles=20, seed=0)

    # Assert
    assert row.grouped_rival_rate == 1.0


def test_each_text_is_embedded_once_whatever_the_thresholds_and_orders():
    # Arrange
    class CountingEmbedder(HashEmbedder):
        def __init__(self):
            super().__init__()
            self.texts = []

        def embed(self, texts, kind):
            self.texts.extend(texts)
            return super().embed(texts, kind)

    embedder = CountingEmbedder()

    # Act
    _ = grouping_report.report(PAIRS, embedder, [0.5, 0.7, 0.9], shuffles=3)

    # Assert
    assert sorted(embedder.texts) == sorted({t for p in PAIRS for t in (p["a"], p["b"])})


def test_cli_rejects_a_negative_shuffle_count(tmp_path):
    path = _write_pairs(tmp_path)
    result = _run([str(path), "--embedder", "hash", "--shuffles", "-1"])
    assert result.returncode == 2
    assert "--shuffles: -1 is below 0" in result.stderr


def _row(threshold, grouped, direct=0.0):
    return grouping_report.Row(
        threshold=threshold,
        same_rate=1.0,
        grouped_same_rate=1.0,
        rival_rate=direct,
        grouped_rival_rate=grouped,
        n_same=1,
        n_rival=1,
    )


def test_the_recommendation_skips_a_threshold_that_a_higher_one_undoes():
    # Arrange: chains depend on order, so the grouped rate need not fall as the threshold rises
    rows = [_row(0.5, 0.0), _row(0.7, 0.5), _row(0.9, 0.0)]

    # Act
    text = grouping_report._format(rows, 10)

    # Assert
    assert "lowest threshold with rival_rate and grouped_rival_rate <= 0.01 here and above: 0.9" in text


def test_a_text_the_index_does_not_group_is_an_error_not_a_lower_rate():
    # Arrange: the index skips an empty text, so its group is None; counting that as "not
    # grouped" would make the rate look safer than it is
    pairs = [{"a": "", "b": "", "same": False}, {"a": "deploy uses tags", "b": "deploy uses tags", "same": True}]

    # Act / Assert
    with pytest.raises(ValueError, match="did not group"):
        _ = grouping_report.report(pairs, HashEmbedder(), [0.0], shuffles=0)


@pytest.mark.parametrize("text", ["", "   "])
def test_a_blank_text_in_the_pairs_file_exits_2_naming_its_line(tmp_path, text):
    path = _write_pairs(tmp_path, [*PAIRS, {"a": text, "b": "deploy uses tags", "same": False}])
    result = _run([str(path), "--embedder", "hash"])
    assert result.returncode == 2
    assert "pairs.jsonl:5" in result.stderr
    assert "blank" in result.stderr


def test_the_orders_are_the_file_order_then_seeded_shuffles():
    # Act
    first = grouping_report._orders(["a", "b", "c", "d"], 3, seed=5)
    again = grouping_report._orders(["a", "b", "c", "d"], 3, seed=5)

    # Assert
    assert len(first) == 4
    assert first[0] == ["a", "b", "c", "d"]
    assert first == again


def test_another_seed_gives_other_shuffles():
    texts = [f"t{n}" for n in range(10)]
    assert grouping_report._orders(texts, 3, seed=1) != grouping_report._orders(texts, 3, seed=2)


# File order A, C, B: the rival pair comes first, so the file order does not chain.
UNCHAINED_FIRST = [{"a": CHAIN_A, "b": CHAIN_C, "same": False}, {"a": CHAIN_A, "b": CHAIN_B, "same": True}]
# File order A, B, C: chains A and C through B.
CHAINED_FIRST = [{"a": CHAIN_A, "b": CHAIN_B, "same": True}, {"a": CHAIN_A, "b": CHAIN_C, "same": False}]


def _one_shuffle_rates(pairs, seeds):
    return {seed: grouping_report.report(pairs, HashEmbedder(), [0.7], shuffles=1, seed=seed)[0].grouped_rival_rate
            for seed in seeds}


def test_report_shuffles_with_the_seed_it_is_given():
    # Act: one shuffle on top of a file order that does not chain, so the seed alone decides
    rates = _one_shuffle_rates(UNCHAINED_FIRST, range(10))

    # Assert: some seeds give a chaining shuffle and some do not
    assert set(rates.values()) == {0.0, 1.0}


def test_the_worst_order_counts_even_when_a_later_order_is_better():
    # Arrange: a seed whose one shuffle does not chain, while the file order does
    texts = [CHAIN_A, CHAIN_B, CHAIN_C]
    vectors = dict(zip(texts, HashEmbedder().embed(texts, "passage"), strict=True))
    seed = next(
        s for s in range(50)
        if (g := grouping_report._groups(grouping_report._orders(texts, 1, s)[1], vectors, 0.7))[CHAIN_A] != g[CHAIN_C]
    )

    # Act
    [row] = grouping_report.report(CHAINED_FIRST, HashEmbedder(), [0.7], shuffles=1, seed=seed)

    # Assert
    assert row.grouped_rival_rate == 1.0


def test_the_grouped_rate_is_a_share_of_the_rival_pairs():
    # Arrange: one rival pair chained through B, one far apart
    pairs = [*CHAINED_FIRST, {"a": "payments run on stripe", "b": "the weather is sunny", "same": False}]

    # Act
    [row] = grouping_report.report(pairs, HashEmbedder(), [0.7], shuffles=0)

    # Assert
    assert row.grouped_rival_rate == 0.5


def test_cli_passes_shuffles_and_seed_to_the_report(tmp_path):
    # Arrange: seeds whose one shuffle of the unchained file order does and does not chain
    rates = _one_shuffle_rates(UNCHAINED_FIRST, range(10))
    chain = next(s for s, r in rates.items() if r == 1.0)
    none = next(s for s, r in rates.items() if r == 0.0)
    path = _write_pairs(tmp_path, UNCHAINED_FIRST)

    def grouped(*args):
        result = _run([str(path), "--embedder", "hash", "--thresholds", "0.7", *args])
        assert result.returncode == 0, result.stderr
        lines = result.stdout.strip().splitlines()
        return lines[1].split("\t")[4], lines[-1]

    # Act / Assert
    assert grouped("--shuffles", "0") == ("0.000", grouped("--shuffles", "0")[1])
    assert "over 1 sampled order " in grouped("--shuffles", "0")[1]
    assert grouped("--shuffles", "1", "--seed", str(chain))[0] == "1.000"
    assert grouped("--shuffles", "1", "--seed", str(none))[0] == "0.000"


@pytest.mark.parametrize(
    ("rates", "expected"),
    [
        ([(0.5, 0.5), (0.7, 0.0), (0.9, 0.0)], "here and above: 0.7"),  # the lowest of the passing top, not the highest
        ([(0.5, 0.0), (0.7, 0.0), (0.9, 0.0)], "here and above: 0.5"),
        ([(0.5, 0.0), (0.7, 0.0), (0.9, 0.5)], "no threshold qualifies"),
        ([(0.5, 0.5), (0.9, 0.0), (0.7, 0.0)], "here and above: 0.7"),  # thresholds out of order
        ([(0.8, 0.01)], "here and above: 0.8"),  # at the limit still qualifies
        # A rival pair whose own cosine reaches the threshold groups whenever its texts come first
        ([(0.7, 0.0, 1.0), (0.9, 0.0, 0.0)], "here and above: 0.9"),
        ([(0.9, 0.0, 0.5)], "no threshold qualifies"),
        ([(0.8, 0.0, 0.01)], "here and above: 0.8"),
    ],
)
def test_the_recommendation_rule(rates, expected):
    text = grouping_report._format([_row(*rate) for rate in rates], 10)
    assert expected in text


def test_cli_does_not_recommend_a_threshold_a_rival_pair_reaches_directly(tmp_path):
    # Arrange: the review's case, file order C, A, B. B-C is the only rival pair and reaches 0.7
    # directly, but B joins A's group, so the file order keeps B and C apart.
    pairs = [{"a": CHAIN_C, "b": CHAIN_A, "same": True}, {"a": CHAIN_B, "b": CHAIN_C, "same": False}]
    path = _write_pairs(tmp_path, pairs)

    # Act
    result = _run([str(path), "--embedder", "hash", "--thresholds", "0.7,0.9", "--shuffles", "0"])

    # Assert
    assert result.returncode == 0, result.stderr
    assert "here and above: 0.9" in result.stdout


# File order C, A, B: B joins A's group, so the same pair B-C is split.
SPLIT_SAME_FIRST = [{"a": CHAIN_C, "b": CHAIN_A, "same": False}, {"a": CHAIN_B, "b": CHAIN_C, "same": True}]


def test_a_same_pair_the_index_splits_lowers_the_grouped_same_rate():
    # Act
    [row] = grouping_report.report(SPLIT_SAME_FIRST, HashEmbedder(), [0.7], shuffles=0)

    # Assert: directly the pair matches, through the index it does not
    assert row.same_rate == 1.0
    assert row.grouped_same_rate == 0.0


def test_the_grouped_same_rate_is_the_lowest_over_the_orders():
    # Arrange: file order B, C, A keeps B and C together; some shuffle puts A between them
    pairs = [{"a": CHAIN_B, "b": CHAIN_C, "same": True}, {"a": CHAIN_C, "b": CHAIN_A, "same": False}]

    # Act
    [file_order] = grouping_report.report(pairs, HashEmbedder(), [0.7], shuffles=0)
    [shuffled] = grouping_report.report(pairs, HashEmbedder(), [0.7], shuffles=20, seed=0)

    # Assert
    assert file_order.grouped_same_rate == 1.0
    assert shuffled.grouped_same_rate == 0.0


def test_the_grouped_same_rate_is_a_share_of_the_same_pairs():
    # Arrange: B-C split as above, plus a same pair of one text, which is always together
    pairs = [*SPLIT_SAME_FIRST, {"a": "deploy uses tags", "b": "deploy uses tags", "same": True}]

    # Act
    [row] = grouping_report.report(pairs, HashEmbedder(), [0.7], shuffles=0)

    # Assert
    assert row.grouped_same_rate == 0.5


class _FixedEmbedder:
    """Answers with the vectors it was given, in full float64."""

    model = "fixed"

    def __init__(self, vectors):
        self._vectors = vectors
        self.dim = len(next(iter(vectors.values())))

    def embed(self, texts, kind):
        return [self._vectors[text] for text in texts]


def test_the_direct_rate_scores_the_float32_vectors_the_index_keeps():
    # Arrange: a pair whose float64 cosine is exactly the threshold but whose float32 cosine,
    # which the index compares, falls just below it
    rng = random.Random(0)
    while True:
        a, b = ([rng.uniform(-1, 1) for _ in range(4)] for _ in range(2))
        t = cosine(a, b)
        if 0 < t < 1 and cosine(float32(a), float32(b)) < t:
            break
    embedder = _FixedEmbedder({"x": a, "y": b})

    # Act: with two texts every order puts the pair first
    [row] = grouping_report.report([{"a": "x", "b": "y", "same": False}], embedder, [t], shuffles=0)

    # Assert: the direct rate agrees with what the index does
    assert row.grouped_rival_rate == 0.0
    assert row.rival_rate == 0.0


@pytest.fixture
def embeddings_server():
    """A local OpenAI-compatible /v1/embeddings server that records each request.
    Set `status` to answer with an error instead of vectors."""

    class State:
        def __init__(self):
            self.requests = []
            self.status = 200
            self.base_url = ""

    state = State()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            req = json.loads(raw)
            state.requests.append({"path": self.path, "headers": dict(self.headers), "json": req})
            vectors = HashEmbedder().embed(req["input"], "passage")
            body = {"data": [{"index": i, "embedding": v} for i, v in enumerate(vectors)]}
            payload = json.dumps(body).encode() if state.status == 200 else b"{}"
            self.send_response(state.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    state.base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    yield state
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _openai_args(tmp_path, server, *extra):
    return [
        str(_write_pairs(tmp_path)),
        "--embedder", "openai",
        "--base-url", server.base_url,
        "--model", "Qwen/Qwen3-Embedding-0.6B",
        "--shuffles", "0",
        *extra,
    ]


def test_openai_sends_the_stored_texts_unprefixed_to_the_embeddings_endpoint(
    tmp_path, embeddings_server, monkeypatch, capsys
):
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)

    rc = grouping_report.main(_openai_args(tmp_path, embeddings_server))

    out = capsys.readouterr()
    assert rc == 0, out.err
    texts = list(dict.fromkeys(t for p in PAIRS for t in (p["a"], p["b"])))
    [request] = embeddings_server.requests
    assert request["path"] == "/v1/embeddings"
    assert request["json"] == {"model": "Qwen/Qwen3-Embedding-0.6B", "input": texts}
    assert "threshold" in out.out


def test_openai_rates_match_the_vectors_the_server_returns(tmp_path, embeddings_server, monkeypatch, capsys):
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    thresholds = "0.5,0.9"

    rc = grouping_report.main(_openai_args(tmp_path, embeddings_server, "--thresholds", thresholds))

    # The fake server answers with hash vectors, so the table is the hash embedder's
    remote = capsys.readouterr().out
    assert rc == 0
    grouping_report.main(
        [str(_write_pairs(tmp_path)), "--embedder", "hash", "--shuffles", "0", "--thresholds", thresholds]
    )
    assert remote == capsys.readouterr().out


@pytest.mark.parametrize("value", ["sk-local", "sk-local\r"])
def test_openai_sends_the_key_when_one_is_set_and_never_prints_it(
    tmp_path, embeddings_server, monkeypatch, capsys, value
):
    # A trailing carriage return is trimmed, as for UPSTAGE_API_KEY
    monkeypatch.setenv("EMBEDDING_API_KEY", value)
    embeddings_server.status = 500

    rc = grouping_report.main(_openai_args(tmp_path, embeddings_server))

    out = capsys.readouterr()
    assert rc == 1
    headers = {k.lower(): v for k, v in embeddings_server.requests[0]["headers"].items()}
    assert headers["authorization"] == "Bearer sk-local"
    assert "HTTP 500" in out.err
    # The trimmed key, so a printed key fails the test in both cases
    assert "sk-local" not in out.out + out.err


@pytest.mark.parametrize("value", [None, "", "  "])
def test_openai_without_a_key_sends_no_authorization_header(tmp_path, embeddings_server, monkeypatch, value):
    # A key set for another embedder is not borrowed either
    monkeypatch.setenv("UPSTAGE_API_KEY", "sk-upstage-secret")
    if value is None:
        monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    else:
        monkeypatch.setenv("EMBEDDING_API_KEY", value)

    assert grouping_report.main(_openai_args(tmp_path, embeddings_server)) == 0

    headers = {k.lower() for k in embeddings_server.requests[0]["headers"]}
    assert "authorization" not in headers


def test_openai_server_failure_exits_1(tmp_path, embeddings_server, monkeypatch, capsys):
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    embeddings_server.status = 503

    rc = grouping_report.main(_openai_args(tmp_path, embeddings_server))

    assert rc == 1
    assert "error:" in capsys.readouterr().err


def test_openai_unreachable_server_exits_1(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    with ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler) as closed:
        port = closed.server_address[1]
    args = [str(_write_pairs(tmp_path)), "--embedder", "openai", "--base-url", f"http://127.0.0.1:{port}/v1"]

    rc = grouping_report.main([*args, "--model", "m", "--shuffles", "0"])

    assert rc == 1
    assert "error:" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("args", "missing"),
    [
        (["--model", "m"], "--base-url"),
        (["--base-url", "http://127.0.0.1:1/v1"], "--model"),
        ([], "--base-url"),
        (["--base-url", " ", "--model", "m"], "--base-url"),
        (["--base-url", "http://127.0.0.1:1/v1", "--model", ""], "--model"),
        (["--base-url", "127.0.0.1:8080/v1", "--model", "m"], "--base-url"),
    ],
)
def test_openai_without_a_usable_url_or_model_exits_2_naming_it(tmp_path, args, missing):
    env = _env_without_key()
    env["EMBEDDING_API_KEY"] = "sk-local-secret"

    result = _run([str(_write_pairs(tmp_path)), "--embedder", "openai", *args], env=env)

    assert result.returncode == 2
    assert missing in result.stderr
    assert "sk-local-secret" not in result.stdout + result.stderr


@pytest.mark.parametrize("key", ["sk-secret\r\nX: 1", "sk-비밀"])
def test_openai_key_that_cannot_be_sent_exits_2_without_printing_it(
    tmp_path, embeddings_server, monkeypatch, capsys, key
):
    monkeypatch.setenv("EMBEDDING_API_KEY", key)

    rc = grouping_report.main(_openai_args(tmp_path, embeddings_server))

    out = capsys.readouterr()
    assert rc == 2
    assert "EMBEDDING_API_KEY" in out.err
    assert embeddings_server.requests == []
    for part in ("sk-secret", "sk-비밀"):
        assert part not in out.out + out.err


def test_the_usage_shows_a_qwen_example():
    result = _run(["--help"])

    assert result.returncode == 0
    assert "--embedder openai" in result.stdout
    assert "Qwen3-Embedding-0.6B" in result.stdout
