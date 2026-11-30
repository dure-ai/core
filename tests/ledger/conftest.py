import pytest

from cortex_mem.engines.ledger.judge import ENV_MODEL, ENV_URL


@pytest.fixture(autouse=True)
def _no_judge_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """LedgerEngine() takes its judge from the environment; a test that wants one sets it."""
    monkeypatch.delenv(ENV_URL, raising=False)
    monkeypatch.delenv(ENV_MODEL, raising=False)
