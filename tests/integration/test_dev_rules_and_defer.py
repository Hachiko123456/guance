"""Tests for source-mode DanKS rules auto-discovery and clear defer error messages."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from guance import bootstrap
from guance.application.controller import GuanceController
from guance.infrastructure.capture.live_subset import (
    GameScopedUnavailable,
    NormalExchangeLiveSubsetProvider,
)


def test_discover_dev_rules_source_finds_local_verified_rules_in_source_mode(
    tmp_path: Path, monkeypatch
) -> None:
    valid_rules = tmp_path / "release" / "Guance" / "_internal" / "danks_runtime" / "rules"
    valid_rules.mkdir(parents=True)

    class FakeOracle:
        def __init__(self, path: Path) -> None:
            if Path(path) != valid_rules:
                raise ValueError("not a rules dir")

    monkeypatch.setattr(
        "guance.infrastructure.model.marvel_v2.rules_oracle.VerifiedGuandanRulesOracle",
        FakeOracle,
    )
    monkeypatch.setattr(bootstrap.sys, "frozen", False, raising=False)

    assert bootstrap._discover_dev_rules_source(tmp_path) == valid_rules

    # Frozen builds must not probe source-tree dev paths.
    monkeypatch.setattr(bootstrap.sys, "frozen", True, raising=False)
    assert bootstrap._discover_dev_rules_source(tmp_path) is None


def test_live_subset_invalidate_records_defer_code_before_raising() -> None:
    tracker = NormalExchangeLiveSubsetProvider()
    with pytest.raises(GameScopedUnavailable):
        tracker._invalidate("LIVE_RULES_PROVIDER_UNAVAILABLE", "missing rules dir")
    assert tracker.danks_defer_code == "LIVE_RULES_PROVIDER_UNAVAILABLE"


def test_controller_defer_messages_distinguish_rules_and_evidence_causes() -> None:
    cleared: list[str] = []
    logged: list[dict] = []
    controller = object.__new__(GuanceController)
    controller.viewmodel = SimpleNamespace(
        clear_advice=lambda reason: cleared.append(reason),
        hand_cases=None,
    )
    controller.log = SimpleNamespace(
        write=lambda event, **kw: logged.append({"event": event, **kw})
    )

    obs = SimpleNamespace(
        session_id="s1",
        game_id="g1",
        state_version=1,
        level=2,
        my_seat=0,
        current_seat=0,
    )

    cases = [
        ("LIVE_RULES_PROVIDER_UNAVAILABLE", "牌规目录"),
        ("EXACT_HISTORY_UNAVAILABLE", "连续捕获"),
        ("LIVE_DECLARATION_AMBIGUOUS", "牌型无法唯一确认"),
        ("LIVE_PLAY_DOES_NOT_BEAT", "压制关系冲突"),
        ("LIVE_EXCHANGE_VARIANT_UNSUPPORTED", "进贡/还贡"),
        ("UNKNOWN_CUSTOM_CODE", "公开证据不足"),
    ]
    for code, expected_fragment in cases:
        cleared.clear()
        logged.clear()
        controller._live_subset = SimpleNamespace(danks_defer_code=code)
        controller._record_advice_deferred(obs)
        assert len(cleared) == 1
        assert expected_fragment in cleared[0]
        assert logged[0]["error_code"] == code
        if code == "LIVE_RULES_PROVIDER_UNAVAILABLE":
            assert "公开证据不足" not in cleared[0]
