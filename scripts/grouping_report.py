r"""Report how labelled text pairs would group at each cosine threshold.

Input is JSON Lines, one object per line: {"a": str, "b": str, "same": bool}.
For each threshold t the report prints four rates:

- same_rate and rival_rate: the share of "same" and "rival" pairs whose own
  cosine is at least t.
- grouped_same_rate and grouped_rival_rate: the share of those pairs that
  share a group once every text is put through an in-memory index at t. The
  index groups by single link (a record joins the group of its closest earlier
  member), so two records can share a group through a third one even when
  their own cosine is below t, or be split when a third one is closer, and
  which happens depends on arrival order. The texts go in, all in one cell
  (one scope and owner), in the order they first appear in the file and in
  --shuffles seeded shuffles of it; each rate is the worst of those orders,
  the lowest for same pairs and the highest for rival pairs. They are a sample
  of the possible orders, not a bound, and they need not move steadily with
  the threshold.

The recommended threshold is the lowest one at which rival_rate and
grouped_rival_rate are both at most RIVAL_LIMIT there and at every higher
threshold measured. rival_rate counts too because a rival pair whose own
cosine reaches t shares a group in any order where its two texts come first,
whether or not that order was sampled.

Usage:
    python scripts/grouping_report.py PAIRS.jsonl --embedder hash
    UPSTAGE_API_KEY=... python scripts/grouping_report.py PAIRS.jsonl \
        --embedder upstage --passage-model M --query-model M
    python scripts/grouping_report.py PAIRS.jsonl --embedder openai \
        --base-url http://127.0.0.1:8080/v1 --model Qwen/Qwen3-Embedding-0.6B

--embedder openai posts to BASE_URL/embeddings on any OpenAI-compatible
server. The texts go as they are, with no instruction prefix, as stored
records are embedded. Set EMBEDDING_API_KEY only if the server wants a key.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cortex_mem.contract import Event
from cortex_mem.embed import (
    Embedder,
    EmbeddingError,
    EmbedKind,
    HashEmbedder,
    UpstageEmbedder,
    cosine,
    float32,
)
from cortex_mem.index import Index
from cortex_mem.store.memory import InMemoryDatabase

DEFAULT_THRESHOLDS = "0.5,0.6,0.7,0.8,0.85,0.9,0.95"
RIVAL_LIMIT = 0.01
KEY_ENV = "UPSTAGE_API_KEY"
OPENAI_KEY_ENV = "EMBEDDING_API_KEY"
DEFAULT_SHUFFLES = 9  # with the file order, ten arrival orders
DEFAULT_SEED = 0
_AT = datetime(2026, 1, 1, tzinfo=UTC)  # the index orders by arrival, not by time


@dataclass(frozen=True)
class Row:
    """Grouping rates for one threshold."""

    threshold: float
    same_rate: float
    grouped_same_rate: float
    rival_rate: float
    grouped_rival_rate: float
    n_same: int
    n_rival: int


class _Precomputed:
    """An Embedder that answers from vectors the report already has, so the
    indexes it builds per threshold and order never call the real embedder."""

    model = "precomputed"

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self._vectors = vectors

    @property
    def dim(self) -> int:
        return len(next(iter(self._vectors.values()), []))

    def embed(self, texts: Sequence[str], kind: EmbedKind) -> list[list[float]]:
        return [list(self._vectors[text]) for text in texts]


def _orders(texts: Sequence[str], shuffles: int, seed: int) -> list[list[str]]:
    """The file order, then `shuffles` shuffles of it from one seeded generator."""
    rng = random.Random(seed)
    orders = [list(texts)]
    for _ in range(shuffles):
        order = list(texts)
        rng.shuffle(order)
        orders.append(order)
    return orders


def _groups(order: Sequence[str], vectors: dict[str, list[float]], threshold: float) -> dict[str, str | None]:
    """Each text's group after indexing the texts in `order`, all in one cell."""
    db = InMemoryDatabase()
    ids: dict[str, str] = {}
    for n, text in enumerate(order):
        ids[text] = f"t{n}"
        _ = db.events.append(
            Event(id=ids[text], kind="record", at=_AT, user="u", team="t", session="s", scope="personal", text=text)
        )
    index = Index(db.vectors, _Precomputed(vectors), threshold, transaction=db.transaction)
    _ = index.rebuild(db.knowledge)
    index.advance(db.events, len(order))
    return {text: db.vectors.group_of(ids[text]) for text in order}


def _grouped_rates(
    sames: Sequence[tuple[str, str]],
    rivals: Sequence[tuple[str, str]],
    orders: Sequence[Sequence[str]],
    vectors: dict[str, list[float]],
    threshold: float,
) -> tuple[float, float]:
    """Over the orders, the smallest share of same pairs and the largest share
    of rival pairs that end up in one group; 0.0 for a kind with no pairs.

    Raises ValueError when the index leaves a text without a group (it skips an
    empty text): counting that text as "not grouped" would lower the rival rate."""
    fewest_same, most_rival = len(sames), 0
    for order in orders:
        group = _groups(order, vectors, threshold)
        ungrouped = [text for text, g in group.items() if g is None]
        if ungrouped:
            raise ValueError(f"the index did not group {ungrouped[0]!r}")
        fewest_same = min(fewest_same, sum(1 for a, b in sames if group[a] == group[b]))
        most_rival = max(most_rival, sum(1 for a, b in rivals if group[a] == group[b]))
    return (fewest_same / len(sames) if sames else 0.0, most_rival / len(rivals) if rivals else 0.0)


def report(
    pairs: Sequence[dict[str, Any]],
    embedder: Embedder,
    thresholds: Sequence[float],
    shuffles: int = DEFAULT_SHUFFLES,
    seed: int = DEFAULT_SEED,
) -> list[Row]:
    """Embed every distinct text once, then compute the grouping rates per
    threshold: direct, and through an index in the file order and `shuffles`
    seeded shuffles (see the module docstring)."""
    texts = list(dict.fromkeys(text for p in pairs for text in (p["a"], p["b"])))
    # The index keeps and scores float32 vectors, so the direct rates use them too: at a
    # cosine right at the threshold, float64 and float32 can fall on different sides.
    vectors = {text: float32(v) for text, v in zip(texts, embedder.embed(texts, "passage"), strict=True)}
    sims = [(cosine(vectors[p["a"]], vectors[p["b"]]), bool(p["same"])) for p in pairs]
    sames = [(p["a"], p["b"]) for p in pairs if p["same"]]
    rivals = [(p["a"], p["b"]) for p in pairs if not p["same"]]
    orders = _orders(texts, shuffles, seed)
    n_same = sum(1 for _, same in sims if same)
    n_rival = len(sims) - n_same
    rows = []
    for t in thresholds:
        same_hit = sum(1 for sim, same in sims if same and sim >= t)
        rival_hit = sum(1 for sim, same in sims if not same and sim >= t)
        grouped_same, grouped_rival = _grouped_rates(sames, rivals, orders, vectors, t)
        rows.append(
            Row(
                threshold=t,
                same_rate=same_hit / n_same if n_same else 0.0,
                grouped_same_rate=grouped_same,
                rival_rate=rival_hit / n_rival if n_rival else 0.0,
                grouped_rival_rate=grouped_rival,
                n_same=n_same,
                n_rival=n_rival,
            )
        )
    return rows


def _parse_thresholds(text: str) -> list[float]:
    """Comma-separated thresholds, each from 0 to 1; blank parts are skipped.
    ValueError for a part that is not a number in range, or for none at all."""
    thresholds = []
    for part in text.split(","):
        if not part.strip():
            continue
        try:
            value = float(part)
        except ValueError:
            raise ValueError(f"threshold {part!r} is not a number") from None
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"threshold {value} is outside 0 to 1")
        thresholds.append(value)
    if not thresholds:
        raise ValueError("--thresholds needs at least one value")
    return thresholds


def _read_pairs(path: Path) -> list[dict[str, Any]]:
    """The pairs file: one JSON object per non-blank line, with non-blank
    strings `a` and `b` and a boolean `same`. ValueError naming file:line otherwise."""
    pairs = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            where = f"{path}:{lineno}"
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                raise ValueError(f"{where}: not valid JSON") from None
            if not isinstance(obj, dict):
                raise ValueError(f"{where}: expected a JSON object")  # noqa: TRY004
            if not isinstance(obj.get("a"), str) or not isinstance(obj.get("b"), str):
                raise ValueError(f"{where}: 'a' and 'b' must be strings")  # noqa: TRY004
            if not obj["a"].strip() or not obj["b"].strip():
                # A blank text has nothing to measure, and the index does not embed an empty one.
                raise ValueError(f"{where}: 'a' and 'b' must not be blank")
            if not isinstance(obj.get("same"), bool):
                raise ValueError(f"{where}: 'same' must be true or false")  # noqa: TRY004
            pairs.append(obj)
    return pairs


def _format(rows: list[Row], orders: int) -> str:
    """The rows as a tab-separated table, then the recommended threshold (see
    the module docstring) or a line saying none qualifies, then a note on how
    the grouped rates were measured."""
    lines = ["threshold\tsame_rate\tgrouped_same_rate\trival_rate\tgrouped_rival_rate\tn_same\tn_rival"]
    for r in rows:
        rates = (r.same_rate, r.grouped_same_rate, r.rival_rate, r.grouped_rival_rate)
        lines.append("\t".join([str(r.threshold), *(f"{rate:.3f}" for rate in rates), str(r.n_same), str(r.n_rival)]))
    # Chains depend on order, so a threshold can pass while a higher one fails; take
    # only thresholds that every higher one confirms.
    recommended = None
    for r in sorted(rows, key=lambda r: r.threshold, reverse=True):
        if max(r.rival_rate, r.grouped_rival_rate) > RIVAL_LIMIT:
            break
        recommended = r.threshold
    rule = f"rival_rate and grouped_rival_rate <= {RIVAL_LIMIT}"
    if recommended is not None:
        lines.append(f"lowest threshold with {rule} here and above: {recommended}")
    else:
        lines.append(f"no threshold qualifies with {rule}")
    lines.append(
        f"note: the grouped rates are the worst over {orders} sampled order{'' if orders == 1 else 's'} through an"
        " index with every text in one cell; same_rate and rival_rate compare each pair directly"
    )
    return "\n".join(lines)


def _non_negative_int(text: str) -> int:
    """argparse type for --shuffles: an integer of 0 or more."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"{value} is below 0")
    return value


def _openai_embedder(base_url: str | None, model: str | None) -> Embedder | str:
    """An embedder for an OpenAI-compatible server, or the reason it cannot be
    made. The reason never quotes the key."""
    base_url = (base_url or "").strip()
    model = (model or "").strip()
    if not base_url:
        return "--base-url is required for openai"
    if not base_url.startswith(("http://", "https://")):
        return "--base-url must start with http:// or https://"
    if not model:
        return "--model is required for openai"
    # Unset or blank sends no Authorization header at all.
    api_key = os.environ.get(OPENAI_KEY_ENV, "").strip() or None
    try:
        # Stored texts and queries share one model; the report embeds stored texts only.
        return UpstageEmbedder(api_key, model, model, base_url=base_url)
    except ValueError:
        return f"{OPENAI_KEY_ENV} is not a valid key (printable ASCII only)"


def main(argv: Sequence[str] | None = None) -> int:
    """Measure and print the table. Returns 2 for bad input or settings
    (including a pairs file without both same and rival pairs), 1 when
    embedding fails, else 0."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pairs", type=Path, help="JSON Lines file of {a, b, same} objects")
    parser.add_argument("--embedder", choices=["hash", "upstage", "openai"], required=True)
    parser.add_argument("--passage-model", help="upstage: model for stored texts")
    parser.add_argument("--query-model", help="upstage: model for search queries")
    parser.add_argument("--base-url", help="openai: server URL up to /embeddings, such as http://127.0.0.1:8080/v1")
    parser.add_argument("--model", help="openai: model name the server embeds with")
    parser.add_argument("--thresholds", default=DEFAULT_THRESHOLDS)
    parser.add_argument(
        "--shuffles",
        type=_non_negative_int,
        default=DEFAULT_SHUFFLES,
        help="seeded shuffles of the file order to index; each adds one index build per threshold",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="seed of the shuffles")
    args = parser.parse_args(argv)

    try:
        thresholds = _parse_thresholds(args.thresholds)
        pairs = _read_pairs(args.pairs)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    n_same = sum(1 for p in pairs if p["same"])
    n_rival = len(pairs) - n_same
    if n_same == 0 or n_rival == 0:
        print(
            f"error: the measurement needs both same and rival pairs "
            f"(found {n_same} same, {n_rival} rival)",
            file=sys.stderr,
        )
        return 2

    if args.embedder == "hash":
        embedder: Embedder = HashEmbedder()
    elif args.embedder == "openai":
        made = _openai_embedder(args.base_url, args.model)
        if isinstance(made, str):
            print(f"error: {made}", file=sys.stderr)
            return 2
        embedder = made
    else:
        api_key = os.environ.get(KEY_ENV, "").strip()
        if not api_key:
            print(f"error: set {KEY_ENV} to use the upstage embedder", file=sys.stderr)
            return 2
        if not args.passage_model or not args.query_model:
            print("error: --passage-model and --query-model are required for upstage", file=sys.stderr)
            return 2
        try:
            embedder = UpstageEmbedder(api_key, args.passage_model, args.query_model)
        except ValueError:
            # The constructor's message never quotes the key; this one does not either.
            print(f"error: {KEY_ENV} is not a valid key (printable ASCII only)", file=sys.stderr)
            return 2

    try:
        rows = report(pairs, embedder, thresholds, args.shuffles, args.seed)
    except EmbeddingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(_format(rows, 1 + args.shuffles))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
