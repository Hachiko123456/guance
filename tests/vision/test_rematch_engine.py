"""Offline application contract. Only DispatchResult doubles receive an input.

Room prices, table markers, button rectangles and game updates here are
synthetic. The subprocess tests actually terminate a Python process and reopen
its SQLite file. No native input, capture, Qt, network or game is needed.
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from guance.application.rematch import RematchEngine
from guance.application.rematch_types import DispatchResult, FrameObservation, Scene, Venue, WindowRef

ROOM = Venue("经典中级场", 600, 70_000, 4_000)
OTHER_ROOM = Venue("经典·初级场", 100, 5_000, 500)
WINDOW = WindowRef(15, 314, (20, 50, 1020, 850), 120, 2)
SIZE = (1000, 800)
BUTTON = (600, 560, 800, 640)
SETTLEMENT = Scene("settlement", BUTTON)
PLAYING = Scene("playing", room_name=ROOM.name, base_score=ROOM.base_score, reason="venue_visible")


class Rig:
    def __init__(self, path, session="stream-1"):
        self.now = 100.0
        self.wall = 1_800_000_000.0
        self.engine = RematchEngine(path, clock=lambda: self.now, wall_clock=lambda: self.wall)
        self.path = path
        self.session = session
        self.window = WINDOW
        self.seq = 0
        self.sends = []

    @property
    def state(self):
        return self.engine.snapshot()

    def advance(self, seconds):
        self.now += seconds
        self.wall += seconds

    def observation(self, scene):
        self.advance(0.05)
        self.seq += 1
        return FrameObservation(self.window, self.seq, self.now, SIZE, scene)

    def send(self, observation, guard):
        assert guard() is True
        self.sends.append(observation.seq)
        return DispatchResult("sent")

    def frame(self, scene, dispatch=None):
        return self.engine.frame(self.observation(scene), dispatch or self.send)

    def room(self, venue=ROOM):
        for _ in range(2):
            self.frame(Scene("room", venue=venue))

    def game(self, kind, game_id="game-1", version=1):
        self.engine.game(kind, self.session, game_id, version)

    def start(self, limit=None, deadline=None):
        self.engine.set_running(True)
        self.room()
        assert self.engine.arm(ROOM, limit, deadline)
        self.game("deal")
        self.frame(PLAYING)
        assert self.state["confirmed"] == self.state["reserved"] == 0

    def terminal(self, game_id="game-1"):
        self.game("playing", game_id, 2)
        self.game("ended", game_id, 3)
        self.game("settlement", game_id, 4)

    def request(self, dispatch=None):
        assert self.frame(SETTLEMENT, dispatch) is None
        return self.frame(SETTLEMENT, dispatch)


@pytest.fixture
def rig(tmp_path):
    instance = Rig(tmp_path / "rematch.sqlite")
    try:
        yield instance
    finally:
        instance.engine.close()


def test_room_discovery_is_distinct_from_monitoring_and_permission(rig):
    engine = rig.engine
    expected = {"enabled", "available", "phase", "message", "room", "ticket", "cap",
                "base_score", "room_ready", "confirmed", "reserved", "limit", "mode",
                "deadline", "running", "events"}
    assert expected <= rig.state.keys()
    assert rig.state["available"] and not rig.state["room_ready"]
    room = Scene("room", venue=ROOM)
    first = rig.observation(room)
    for item in [first, first, replace(first, seq=first.seq + 1)]:
        engine.frame(item, rig.send)
    assert not rig.state["room_ready"]
    rig.advance(2)
    rig.frame(room)
    assert not rig.state["room_ready"]
    rig.frame(room)
    assert not rig.state["room_ready"] and not engine.arm(ROOM, 2)
    engine.set_running(True)
    rig.frame(room)
    assert not rig.state["room_ready"]
    rig.frame(room)
    state = rig.state
    assert state["room_ready"] and state["running"] and not state["enabled"]
    assert (state["room"], state["ticket"], state["cap"], state["base_score"]) == (
        ROOM.name, ROOM.ticket, ROOM.cap, ROOM.base_score)
    assert not engine.arm(replace(ROOM, cap=ROOM.cap + 1), 2)
    assert engine.arm(ROOM, 2) and not engine.arm(ROOM, 3)
    assert rig.state["mode"] == "count" and rig.state["room_ready"]
    rig.advance(2)
    assert not rig.state["room_ready"]
    engine.stop("user")
    assert not engine.arm(ROOM, 1)
    assert rig.sends == []


@pytest.mark.parametrize(("limit", "deadline"), [
    (0, None), (-1, None), (True, None), (2.5, None), (2**70, None),
    (1, True), (1, float("nan")), (1, float("inf")), (None, 1_600_000_000.0),
])
def test_invalid_user_terms_never_arm(rig, limit, deadline):
    rig.engine.set_running(True)
    rig.room()
    assert not rig.engine.arm(ROOM, limit, deadline)
    assert not rig.state["enabled"]


@pytest.mark.parametrize("bad", [
    Scene("room"), Scene("room", venue=replace(ROOM, name="排位赛")),
    Scene("room", venue=replace(ROOM, name="经典私人标识123场")),
    Scene("room", venue=replace(ROOM, ticket=-1)), Scene("room", venue=replace(ROOM, cap=0)),
    Scene("room", venue=replace(ROOM, base_score=True)),
    Scene("room", venue=ROOM, room_name=OTHER_ROOM.name),
    Scene("room", venue=ROOM, base_score=ROOM.base_score + 1),
    PLAYING, replace(SETTLEMENT, venue=ROOM), Scene("other", venue=ROOM),
])
def test_partial_terms_other_surfaces_or_nonclassic_cannot_quote_fees(rig, bad):
    rig.engine.set_running(True)
    rig.frame(bad)
    rig.frame(bad)
    assert not rig.state["room_ready"] and not rig.engine.arm(ROOM, 1)


@pytest.mark.parametrize("anchor", ["room_then_deal", "deal_then_marker", "playing_then_marker"])
def test_direct_late_arm_requires_verifiable_current_game_and_first_deal_is_free(rig, anchor):
    rig.engine.set_running(True)
    rig.room()
    if anchor == "room_then_deal":
        rig.game("deal")
    else:
        rig.advance(5)
        rig.game("deal" if anchor == "deal_then_marker" else "playing")
        assert not rig.engine.arm(ROOM, 1)
        rig.frame(Scene("playing", room_name=ROOM.name))
        assert not rig.engine.arm(ROOM, 1)
        rig.frame(PLAYING)
    assert rig.engine.arm(ROOM, 1) and rig.state["confirmed"] == 0
    if anchor == "room_then_deal":
        rig.frame(PLAYING)  # late arm can precede the first verified live table marker
    rig.terminal()
    assert rig.request().status == "sent"
    rig.game("deal", "game-2")
    assert rig.state["reserved"] == 1 and rig.state["confirmed"] == 0
    rig.frame(PLAYING)
    assert rig.state["confirmed"] == 1 and rig.state["reserved"] == 0
    assert not rig.state["enabled"]


def test_terms_learned_after_an_unrelated_deal_cannot_retroactively_bind_it(rig):
    rig.engine.set_running(True)
    rig.game("deal", "unrelated")
    rig.room()
    assert rig.engine.arm(ROOM, 1)
    rig.game("settlement", "unrelated", 6)
    rig.request()
    assert not rig.sends
    rig.game("deal", "fresh")
    rig.frame(PLAYING)  # the intervening unrelated page cancelled the pre-deal room witness
    rig.terminal("fresh")
    assert rig.request().status == "sent"


@pytest.mark.parametrize("evidence", [
    "table_only", "other_room", "different_score", "name_only", "score_only",
    "before_deal", "same_clock_tick", "after_settlement", "table_reason_only", "matching_table",
])
def test_first_deal_needs_its_own_post_deal_table_proof_before_any_claim(rig, evidence):
    rig.engine.set_running(True)
    rig.room(ROOM)
    assert rig.engine.arm(ROOM, 1)
    # These were sampled before the deal. One boundary case deliberately has
    # the same clock tick as the observed deal and cannot establish ordering.
    queued = rig.observation(PLAYING)
    if evidence != "same_clock_tick":
        rig.advance(.01)
    rig.game("deal")
    if evidence in ("before_deal", "same_clock_tick"):
        rig.engine.frame(queued, rig.send)
        rig.engine.frame(queued, rig.send)
    elif evidence == "other_room":
        rig.frame(Scene("playing", room_name=OTHER_ROOM.name, base_score=OTHER_ROOM.base_score))
    elif evidence == "different_score":
        rig.frame(replace(PLAYING, base_score=OTHER_ROOM.base_score))
    elif evidence == "name_only":
        rig.frame(replace(PLAYING, base_score=None))
    elif evidence == "score_only":
        rig.frame(replace(PLAYING, room_name=""))
    elif evidence == "table_reason_only":
        rig.frame(replace(PLAYING, reason="table_visible"))
    elif evidence == "matching_table":
        rig.frame(PLAYING)
    for _ in range(4):
        rig.frame(Scene("playing", reason="table_visible"))
    rig.terminal()
    if evidence == "after_settlement":
        rig.frame(PLAYING)
    calls = []
    def dispatch(frame, guard):
        calls.append(frame.seq)
        return rig.send(frame, guard)
    rig.request(dispatch)
    rig.request(dispatch)
    expected = int(evidence == "matching_table")
    assert len(calls) == len(rig.sends) == expected
    assert rig.state["reserved"] == expected and rig.state["confirmed"] == 0
    with closing(sqlite3.connect(rig.path)) as db:
        assert db.execute("SELECT count(*) FROM steps").fetchone() == (expected,)


def test_previous_games_matching_table_and_duplicate_deal_cannot_prove_successor(rig):
    rig.engine.set_running(True)
    rig.room()
    assert rig.engine.arm(ROOM, 2)
    rig.game("deal", "first")
    old_table = rig.observation(PLAYING)
    rig.engine.frame(old_table, rig.send)
    rig.terminal("first")
    assert rig.request().status == "sent"
    rig.game("deal", "next")
    rig.engine.frame(old_table, rig.send)
    rig.game("deal", "first", 100)
    rig.game("deal", "next", 1)
    rig.frame(Scene("playing", reason="table_visible"))
    rig.terminal("next")
    rig.request()
    assert len(rig.sends) == 1 and rig.state["reserved"] == 1 and rig.state["confirmed"] == 0


def test_only_two_distinct_fresh_stable_post_authority_frames_can_claim(rig):
    rig.start()
    rig.game("ended", version=2)
    rig.frame(replace(SETTLEMENT, button=(-5, 0, 10, 10)))  # no admissible button
    rig.request()
    before = rig.observation(SETTLEMENT)
    rig.advance(0.05)
    rig.game("settlement", version=3)
    rig.engine.frame(before, rig.send)  # processed after authority, sampled earlier
    first = rig.observation(SETTLEMENT)
    for observation in [first, first, replace(first, seq=30),
                        replace(first, seq=31, captured_at=rig.now + 1)]:
        rig.engine.frame(observation, rig.send)
    rig.advance(0.05)
    rig.engine.frame(replace(first, captured_at=rig.now), rig.send)  # reused sequence
    rig.advance(2)
    rig.frame(SETTLEMENT)  # first witness expired
    rig.frame(replace(SETTLEMENT, button=(620, 560, 820, 640)))
    rig.frame(SETTLEMENT)
    assert rig.sends == []
    assert rig.frame(replace(SETTLEMENT, button=(601, 560, 801, 640))).status == "sent"
    for ver in (3, 3, 4, 5):
        rig.game("settlement", version=ver)
        rig.request()
    assert len(rig.sends) == 1
    assert rig.state["confirmed"] == 0 and rig.state["reserved"] == 1


def test_manual_page_exit_then_replayed_old_ui_can_never_request_that_game(rig):
    rig.start(3)
    rig.terminal()
    rig.frame(SETTLEMENT)
    rig.frame(PLAYING)  # the user has already left this page
    rig.request()
    assert rig.sends == []
    rig.game("deal", "game-2")
    rig.request()  # old pixels still on screen while the new game is entering
    assert rig.state["confirmed"] == 0
    rig.frame(PLAYING)
    assert rig.state["confirmed"] == 1 and rig.state["enabled"]
    rig.terminal("game-2")
    assert rig.request().status == "sent" and len(rig.sends) == 1


def test_visual_result_left_before_authoritative_settlement_cannot_reopen(rig):
    rig.start(1)
    rig.game("ended", version=2)
    rig.frame(SETTLEMENT)
    rig.frame(Scene("other", reason="insufficient_visual"))
    rig.game("settlement", version=3)
    rig.request()
    assert not rig.sends and rig.state["reserved"] == 0
    rig.game("deal", "game-2")
    rig.frame(PLAYING)
    assert not rig.state["enabled"] and rig.state["confirmed"] == 1


def test_queued_preconsent_frames_cannot_trigger_when_delivered_after_late_arm(rig):
    rig.engine.set_running(True)
    rig.room()
    rig.game("deal")
    rig.frame(PLAYING)
    rig.terminal()
    queued = [rig.observation(SETTLEMENT), rig.observation(SETTLEMENT)]
    rig.advance(0.05)
    assert rig.engine.arm(ROOM, 1)
    for observation in queued:
        rig.engine.frame(observation, rig.send)
    rig.frame(SETTLEMENT)
    assert not rig.sends
    assert rig.frame(SETTLEMENT).status == "sent" and len(rig.sends) == 1


@pytest.mark.parametrize("changed", [
    Scene("room", venue=replace(ROOM, ticket=601)), Scene("room", venue=replace(ROOM, cap=72_000)),
    Scene("room", venue=OTHER_ROOM), replace(PLAYING, room_name=OTHER_ROOM.name),
    replace(PLAYING, base_score=500), replace(SETTLEMENT, room_name=OTHER_ROOM.name),
    Scene("other", reason="reward"), Scene("other", reason="replay"), Scene("other", reason="lobby"),
    Scene("other", reason="blocking_dialog"), Scene("other", reason="venue_terms_unverified"),
])
def test_fee_room_and_unsafe_page_changes_revoke_permission_on_first_frame(rig, changed):
    rig.start()
    rig.terminal()
    rig.frame(SETTLEMENT)
    rig.frame(changed)
    assert not rig.state["enabled"] and not rig.state["room_ready"]
    rig.request()
    assert not rig.sends
    rig.room(OTHER_ROOM)
    assert rig.state["room_ready"] and not rig.engine.arm(ROOM, 1)
    assert rig.engine.arm(OTHER_ROOM, 1)
    rig.game("deal", "game-2")
    rig.frame(replace(PLAYING, room_name=OTHER_ROOM.name, base_score=OTHER_ROOM.base_score))
    rig.terminal("game-2")
    assert rig.request().status == "sent"


@pytest.mark.parametrize("change", [
    {"hwnd": 16}, {"pid": 315}, {"rect": (21, 50, 1021, 850)},
    {"dpi": 144}, {"generation": 3}, {"size": (999, 800)},
])
def test_window_identity_changes_invalidate_both_samples_and_binding(rig, change):
    rig.start()
    rig.terminal()
    rig.frame(SETTLEMENT)
    frame = rig.observation(SETTLEMENT)
    if "size" in change:
        frame = replace(frame, **change)
    else:
        frame = replace(frame, window=replace(frame.window, **change))
    rig.engine.frame(frame, rig.send)
    assert not rig.state["enabled"] and not rig.state["room_ready"]
    rig.request()
    assert not rig.sends


def test_candidates_rejected_until_successor_proves_its_own_room(rig):
    rig.start(3)
    rig.terminal()
    rig.request()
    prior_marker = rig.observation(PLAYING)
    rig.advance(0.05)
    rig.game("deal", "game-2")
    rig.engine.frame(prior_marker, rig.send)
    for scene in [Scene("playing"), Scene("playing", room_name=ROOM.name),
                  Scene("playing", base_score=ROOM.base_score), SETTLEMENT]:
        rig.frame(scene)
    assert rig.state["reserved"] == 1 and rig.state["confirmed"] == 0
    rig.frame(replace(PLAYING, room_name=OTHER_ROOM.name))
    rig.frame(PLAYING)
    rig.terminal("game-2")
    rig.request()
    assert not rig.state["enabled"] and len(rig.sends) == 1
    assert rig.state["reserved"] == 1 and rig.state["confirmed"] == 0


@pytest.mark.parametrize("submitted", [False, True])
def test_return_to_exact_same_room_requires_new_consent_even_when_waiting_for_deal(rig, submitted):
    rig.start(1)
    rig.terminal()
    if submitted:
        rig.request()
    rig.frame(Scene("room", venue=ROOM))
    assert not rig.state["enabled"] and not rig.state["room_ready"]
    rig.frame(Scene("room", venue=ROOM))
    assert rig.state["confirmed"] == 0 and rig.state["room_ready"]
    rig.game("deal", "game-2")
    rig.frame(PLAYING)
    assert rig.state["confirmed"] == 0 and rig.state["reserved"] == int(submitted)
    assert len(rig.sends) == int(submitted) and not rig.state["enabled"]
    assert rig.engine.arm(ROOM, 1)
    assert rig.state["prior_reserved"] == int(submitted)


def test_new_id_before_old_terminal_or_without_a_deal_does_not_count(rig):
    rig.start(3)
    rig.game("deal", "game-2")
    rig.frame(PLAYING)
    rig.terminal("game-2")
    rig.request()
    assert not rig.state["enabled"] and not rig.sends and rig.state["confirmed"] == 0


def test_cross_connection_collision_late_events_and_unrelated_settlements(rig):
    rig.start(3)
    rig.game("settlement", "future", 200)
    rig.request()
    assert not rig.sends
    rig.terminal()
    rig.frame(SETTLEMENT)
    rig.engine.game("deal", "new-stream", "game-1", 1)
    rig.game("settlement", "game-1", 900)  # delayed from the retired connection
    rig.request()
    assert not rig.sends and not rig.state["enabled"] and not rig.state["room_ready"]
    rig.room()
    assert rig.engine.arm(ROOM, 1)
    rig.session = "new-stream"
    rig.game("deal", "game-2")
    rig.engine.game("disconnect", "stream-1", "", 0)
    rig.engine.game("deal", "stream-1", "game-3", 1)
    rig.frame(PLAYING)
    rig.terminal("game-2")
    assert rig.request().status == "sent"


def test_lost_and_restart_capture_cannot_reuse_the_old_game_or_queued_frames(rig):
    rig.start()
    rig.terminal()
    queued = rig.observation(Scene("room", venue=ROOM))
    rig.advance(0.1)
    rig.engine.lost("capture_error")
    rig.engine.set_running(False)
    rig.engine.set_running(True)
    rig.engine.frame(queued, rig.send)
    rig.frame(Scene("room", venue=ROOM))
    assert not rig.state["room_ready"]
    rig.frame(Scene("room", venue=ROOM))
    assert rig.engine.arm(ROOM, 2)
    rig.game("deal", version=100)
    rig.game("settlement", version=101)
    rig.request()
    assert not rig.sends
    rig.session = "fresh-capture-epoch"
    rig.game("deal", "genuine")
    rig.frame(PLAYING)
    rig.terminal("genuine")
    assert rig.request().status == "sent"


@pytest.mark.parametrize("limit", [1, 3, None])
def test_manual_and_requested_deals_count_once_per_real_successor_with_limits(rig, limit):
    rig.start(limit)
    loops = limit or 5
    for n in range(1, loops + 1):
        old, new = f"game-{n}", f"game-{n+1}"
        rig.terminal(old)
        if n % 2 == 1:
            assert rig.request().status == "sent"
            assert rig.state["reserved"] == 1
        rig.game("deal", new)
        rig.game("deal", new)
        rig.frame(PLAYING)
        rig.frame(PLAYING)
        rig.game("deal", old, 900)
        rig.game("settlement", old, 999)
        assert (rig.state["confirmed"], rig.state["reserved"]) == (n, 0)
    assert len(rig.sends) == (loops + 1) // 2
    assert rig.state["enabled"] is (limit is None)
    if limit:
        rig.terminal(f"game-{loops + 1}")
        rig.request()
        assert len(rig.sends) == (loops + 1) // 2


def test_120_concurrent_duplicate_manual_and_automatic_transitions(rig):
    rig.start()
    saved_guards = []
    with ThreadPoolExecutor(max_workers=6) as workers:
        for i in range(1, 121):
            old, new = f"game-{i}", f"game-{i + 1}"
            rig.terminal(old)
            rig.frame(SETTLEMENT)
            if i % 3:
                second = rig.observation(SETTLEMENT)
                def dispatch(observation, guard):
                    saved_guards.append(guard)
                    return rig.send(observation, guard)
                race = threading.Barrier(6)
                def submit_duplicate():
                    race.wait(5)
                    return rig.engine.frame(second, dispatch)
                futures = [workers.submit(submit_duplicate) for _ in range(6)]
                results = [f.result(5) for f in futures]
                assert sum(r == DispatchResult("sent") for r in results) == 1
            rig.game("deal", new)
            rig.request()
            rig.game("settlement", old, 600)
            rig.game("deal", old, 601)
            rig.frame(PLAYING)
            assert rig.state["confirmed"] == i and rig.state["reserved"] == 0
    assert rig.state["enabled"] and len(rig.sends) == 80
    assert len(set(rig.sends)) == 80
    assert all(guard() is False for guard in saved_guards)
    assert len(rig.state["events"]) == 12
    with closing(sqlite3.connect(rig.path)) as db:
        assert db.execute("SELECT outcome,count(*) FROM steps GROUP BY outcome ORDER BY outcome"
                          ).fetchall() == [("manual", 40), ("sent", 80)]
        assert db.execute("SELECT count(DISTINCT new_game) FROM steps").fetchone() == (120,)


@pytest.mark.parametrize("interrupt", ["stop", "deadline", "timeout", "disconnect", "lost"])
def test_pending_request_survives_interruption_and_cannot_be_replayed(rig, interrupt):
    rig.start(3, deadline=rig.wall + 8 if interrupt == "deadline" else None)
    rig.terminal()
    rig.request()
    if interrupt == "stop":
        rig.engine.stop("user")
    elif interrupt in ("deadline", "timeout"):
        rig.advance(40)
        rig.engine.tick()
    elif interrupt == "disconnect":
        rig.game("disconnect")
    else:
        rig.engine.lost("hwnd_changed")
    assert not rig.state["enabled"] and rig.state["reserved"] == 1
    rig.request()
    assert len(rig.sends) == 1 and not rig.engine.arm(ROOM, 3)
    rig.game("deal", "game-2")
    rig.frame(PLAYING)
    associated = interrupt in ("stop", "deadline", "timeout")
    assert rig.state["confirmed"] == int(associated)
    assert rig.state["reserved"] == int(not associated)
    assert not rig.state["enabled"]


def test_deadline_checked_amid_final_dispatch_without_a_timer_tick(rig):
    rig.start(3, rig.wall + 1)
    rig.terminal()
    def delayed_send(frame, guard):
        assert guard()
        rig.wall += 2
        assert not guard()
        return DispatchResult("not_sent")
    assert rig.request(delayed_send).status == "not_sent"
    assert rig.sends == [] and not rig.state["enabled"] and rig.state["reserved"] == 0


@pytest.mark.parametrize("answer", [
    None, True, False, "sent", {"status": "sent"}, DispatchResult("unexpected"),
    DispatchResult("uncertain"), RuntimeError("private exception contents"),
])
def test_ambiguous_return_or_raise_remains_reserved_through_restart(rig, answer):
    rig.start(1)
    rig.terminal()
    def ambiguous(observation, guard):
        rig.send(observation, guard)
        if isinstance(answer, Exception):
            raise answer
        return answer
    result = rig.request(ambiguous)
    assert result.status == "uncertain" and not rig.state["enabled"] and rig.state["reserved"] == 1
    rig.request()
    assert len(rig.sends) == 1
    rig.engine.close()
    reopened = Rig(rig.path)
    try:
        assert not reopened.state["running"] and not reopened.state["enabled"]
        assert reopened.state["reserved"] == 1 and reopened.state["confirmed"] == 0
        reopened.engine.set_running(True)
        reopened.room()
        assert not reopened.engine.arm(ROOM, 1)
        reopened.game("deal")
        assert not reopened.engine.arm(ROOM, 1)
        reopened.terminal()
        reopened.request()
        assert not reopened.sends
        reopened.game("deal", "new-hand")
        reopened.frame(PLAYING)
        assert reopened.engine.arm(ROOM, 1)
        assert reopened.state["prior_reserved"] == 1 and reopened.state["reserved"] == 0
    finally:
        reopened.engine.close()


def test_stop_before_or_after_guard_is_linearizable(rig):
    # The second interleaving models a native send already admitted but still
    # in progress. stop must join it; in the first it must revoke native preflight.
    with ThreadPoolExecutor(max_workers=2) as workers:
        for guard_passed in (False, True):
            number = 1 if not guard_passed else 2
            rig.engine.set_running(True)
            rig.room()
            if number > 1:
                rig.game("deal", "game-2")
            assert rig.engine.arm(ROOM, 3)
            if number == 1:
                rig.game("deal")
            rig.frame(PLAYING)
            rig.terminal(f"game-{number}")
            rig.frame(SETTLEMENT)
            entered, release = threading.Event(), threading.Event()
            order = []
            def synchronous_send(observation, guard):
                if guard_passed:
                    assert guard()
                entered.set()
                assert release.wait(5)
                if guard_passed or guard():
                    order.append("input")
                    return DispatchResult("sent")
                return DispatchResult("not_sent")
            def stop():
                rig.engine.stop("user")
                order.append("stop_returned")
            in_flight = workers.submit(rig.frame, SETTLEMENT, synchronous_send)
            assert entered.wait(5)
            stopped = workers.submit(stop)
            end = time.monotonic() + 4
            while rig.state["enabled"] and time.monotonic() < end:
                time.sleep(0.001)
            try:
                assert not rig.state["enabled"] and not stopped.done()
            finally:
                release.set()
            assert in_flight.result(5).status == ("sent" if guard_passed else "not_sent")
            stopped.result(5)
            assert order == (["input", "stop_returned"] if guard_passed else ["stop_returned"])
            rig.request()
            assert not rig.sends


def test_manual_new_deal_during_dispatch_revokes_guard_and_counts_once(rig):
    rig.start(3)
    rig.terminal()
    def manual_won(_frame, guard):
        assert guard()
        rig.game("deal", "game-2")
        rig.frame(PLAYING)
        assert not guard()
        return DispatchResult("not_sent")
    assert rig.request(manual_won).status == "not_sent"
    assert rig.state["confirmed"] == 1 and rig.state["reserved"] == 0 and rig.state["enabled"]
    rig.game("deal", "game-2")
    rig.game("settlement", "game-1", 99)
    rig.terminal("game-2")
    assert rig.request().status == "sent" and len(rig.sends) == 1


def test_two_live_engines_cannot_claim_the_same_old_game(tmp_path):
    path = tmp_path / "shared.db"
    rigs = [Rig(path), Rig(path)]
    try:
        for r in rigs:
            r.start(1)
            r.terminal()
            r.frame(SETTLEMENT)
        race = threading.Barrier(2)
        def claim(r):
            race.wait(5)
            return r.frame(SETTLEMENT)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(claim, rigs))
        assert sum(v == DispatchResult("sent") for v in results) == 1
        assert sum(len(r.sends) for r in rigs) == 1
    finally:
        for r in rigs:
            r.engine.close()


@pytest.mark.parametrize("stage", ["reserve", "outcome", "confirm"])
def test_real_sqlite_write_failures_never_send_without_a_durable_claim(rig, stage):
    rig.start(1)
    rig.terminal()
    sql = {"reserve": "BEFORE INSERT ON steps", "outcome": "BEFORE UPDATE OF outcome ON steps",
           "confirm": "BEFORE UPDATE OF new_game ON steps"}[stage]
    with closing(sqlite3.connect(rig.path)) as db:
        db.execute(f"CREATE TRIGGER write_failure {sql} BEGIN SELECT RAISE(ABORT, 'write failed'); END")
    rig.request()
    if stage == "confirm":
        rig.game("deal", "game-2")
        rig.frame(PLAYING)
    assert not rig.state["available"] and not rig.state["enabled"]
    assert len(rig.sends) == int(stage != "reserve") and rig.state["confirmed"] == 0
    rig.request()
    assert len(rig.sends) == int(stage != "reserve")
    rig.engine.close()
    recovered = Rig(rig.path)
    try:
        assert recovered.state["reserved"] == int(stage != "reserve")
        assert not recovered.state["enabled"]
    finally:
        recovered.engine.close()


def test_corrupt_existing_journal_fails_closed_without_overwriting_it(tmp_path):
    path = tmp_path / "bad.sqlite"
    path.write_bytes(b"damaged local journal" * 16)
    before = path.read_bytes()
    run = Rig(path)
    try:
        run.engine.set_running(True)
        run.room()
        assert run.state["room_ready"] and not run.state["available"]
        assert not run.engine.arm(ROOM, 1)
        assert path.read_bytes() == before
    finally:
        run.engine.close()


def _crash_child(path: Path, stage: str) -> None:
    child = Rig(path)
    child.start(3)
    child.terminal()
    child.frame(SETTLEMENT)
    if stage == "before_intent":
        os._exit(73)
    def process_boundary(_frame, guard):
        assert guard() and child.state["reserved"] == 1
        if stage == "before_send":
            os._exit(73)
        path.with_suffix(".input").write_bytes(b"simulated one input")
        if stage == "after_send":
            os._exit(73)
        return DispatchResult("sent")
    assert child.frame(SETTLEMENT, process_boundary).status == "sent"
    if stage == "after_confirmation":
        child.game("deal", "game-2")
        child.frame(PLAYING)
        assert child.state["confirmed"] == 1
    os._exit(73)


@pytest.mark.parametrize(("stage", "inputs", "pending", "confirmed"), [
    ("before_intent", 0, 0, 0), ("before_send", 0, 1, 0), ("after_send", 1, 1, 0),
    ("await_deal", 1, 1, 0), ("after_confirmation", 1, 0, 1),
])
def test_abrupt_process_death_recovers_without_resuming(rig, stage, inputs, pending, confirmed):
    rig.engine.close()
    test_file = Path(__file__).resolve()
    command = [sys.executable, "-B", "-c",
               "import runpy,sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); "
               "runpy.run_path(sys.argv[2])['_crash_child'](Path(sys.argv[3]),sys.argv[4])",
               str(test_file.parents[2] / "src"), str(test_file), str(rig.path), stage]
    exited = subprocess.run(command, capture_output=True, text=True, timeout=20)
    assert exited.returncode == 73, exited.stderr
    assert rig.path.with_suffix(".input").exists() == bool(inputs)
    recovered = Rig(rig.path)
    try:
        assert (recovered.state["confirmed"], recovered.state["reserved"]) == (confirmed, pending)
        assert not recovered.state["enabled"] and not recovered.state["room_ready"]
        recovered.engine.set_running(True)
        recovered.room()
        recovered.game("deal")
        if stage != "before_intent":
            assert not recovered.engine.arm(ROOM, 3)
        recovered.terminal()
        recovered.request()
        assert not recovered.sends
    finally:
        recovered.engine.close()


def test_snapshot_and_disk_do_not_export_raw_ids_external_reasons_or_mutable_events(rig):
    marker = "private-marker-never-export"
    rig.session = marker
    rig.start()
    rig.terminal()
    rig.request(lambda *_: DispatchResult("uncertain", marker))
    rig.engine.stop(marker)
    rig.engine.lost(marker)
    state = rig.state
    assert marker not in json.dumps(state)
    state["events"][0]["phase"] = marker
    assert marker not in json.dumps(rig.state)
    rig.engine.close()
    assert marker.encode() not in rig.path.read_bytes()


def test_last_confirmed_venue_survives_capture_stop_and_cold_restart_for_diagnostics(rig):
    expected = {"name": ROOM.name, "ticket": ROOM.ticket, "base_score": ROOM.base_score, "cap": ROOM.cap}
    rig.engine.set_running(True)
    rig.room()
    assert rig.state["last_venue"] == {}
    assert rig.engine.arm(ROOM, 3)
    rig.game("deal")
    rig.frame(PLAYING)
    rig.terminal()
    rig.request()
    rig.engine.set_running(False)
    assert rig.state["last_venue"] == expected and not rig.state["room_ready"]
    rig.state["last_venue"]["ticket"] = -1
    assert rig.state["last_venue"] == expected
    rig.engine.close()
    recovered = Rig(rig.path)
    try:
        assert recovered.state["last_venue"] == expected and recovered.state["reserved"] == 1
        assert not recovered.state["enabled"] and not recovered.state["room_ready"]
        recovered.engine.set_running(True)
        recovered.frame(PLAYING)
        assert not recovered.state["room_ready"] and not recovered.engine.arm(ROOM, 1)
        recovered.room(OTHER_ROOM)
        assert recovered.state["room_ready"] and recovered.state["last_venue"] == expected
    finally:
        recovered.engine.close()


def test_old_journal_migrates_atomically_preserving_counts_without_inventing_terms(tmp_path):
    path = tmp_path / "old.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE plans (id INTEGER PRIMARY KEY, quota INTEGER, deadline REAL)")
        db.execute("CREATE TABLE steps (old_game BLOB PRIMARY KEY NOT NULL, plan INTEGER NOT NULL, "
                   "outcome TEXT NOT NULL, new_game BLOB UNIQUE)")
        db.execute("INSERT INTO plans VALUES (1,3,NULL)")
        db.execute("INSERT INTO steps VALUES (?,1,'sent',NULL)", (b"p" * 32,))
        db.execute("INSERT INTO steps VALUES (?,1,'manual',?)", (b"o" * 32, b"n" * 32))
    migrated = Rig(path)
    try:
        assert migrated.state["last_venue"] == {} and migrated.state["available"]
        assert (migrated.state["limit"], migrated.state["confirmed"], migrated.state["reserved"]) == (3, 1, 1)
        migrated.engine.set_running(True)
        migrated.room(OTHER_ROOM)
        assert not migrated.engine.arm(OTHER_ROOM, 1)
        migrated.game("deal", "newly-observed")
        assert migrated.engine.arm(OTHER_ROOM, 1)
        assert migrated.state["last_venue"]["name"] == OTHER_ROOM.name
        assert migrated.state["prior_reserved"] == 1
    finally:
        migrated.engine.close()
    with closing(sqlite3.connect(path)) as db, db:
        assert db.execute("SELECT venue_name FROM plans ORDER BY id").fetchall() == [(None,), (OTHER_ROOM.name,)]
        # Even a malformed or locally edited historical label isn't exported.
        db.execute("UPDATE plans SET venue_name='经典私人标识123场' WHERE id=2")
    reopened = Rig(path)
    try:
        assert reopened.state["available"] and reopened.state["last_venue"] == {}
        assert not reopened.state["enabled"] and not reopened.state["room_ready"]
    finally:
        reopened.engine.close()


def test_room_animation_deal_table_and_post_request_matching_run_end_to_end(rig):
    rig.engine.set_running(True)
    rig.room()
    assert rig.engine.arm(ROOM, 2, room_revision=rig.state["room_revision"])
    transition = Scene("other", reason="insufficient_visual")
    table_only = Scene("playing", reason="table_visible")
    rig.frame(transition)
    assert rig.state["enabled"] and not rig.state["room_ready"]
    rig.game("deal")
    rig.frame(transition)
    rig.frame(table_only)
    assert not rig.state["room_ready"] and rig.state["confirmed"] == 0
    rig.frame(PLAYING)
    assert rig.state["room_ready"] and rig.state["confirmed"] == 0
    rig.terminal()
    rig.frame(transition)  # result animation before any button has appeared
    assert rig.request().status == "sent"
    rig.frame(transition)
    assert rig.state["reserved"] == 1 and rig.state["enabled"]
    rig.game("deal", "game-2")
    rig.frame(transition)
    rig.frame(table_only)
    rig.request()  # stale result UI paints after the network deal
    assert rig.state["confirmed"] == 0 and len(rig.sends) == 1
    rig.frame(PLAYING)
    assert rig.state["confirmed"] == 1 and rig.state["reserved"] == 0
    rig.terminal("game-2")
    rig.request()
    rig.game("deal", "game-3")
    rig.frame(PLAYING)
    assert rig.state["confirmed"] == 2 and len(rig.sends) == 2 and not rig.state["enabled"]


@pytest.mark.parametrize("intervening", [
    Scene("other"), Scene("other", reason="settlement_unverified"),
    Scene("settlement", button=None), replace(SETTLEMENT, button=(-3, 0, 20, 20)),
])
def test_interrupted_button_candidate_cannot_resume_on_repainted_old_page(rig, intervening):
    rig.start(2)
    rig.terminal()
    rig.frame(SETTLEMENT)
    rig.frame(intervening)
    rig.request()
    rig.game("settlement", version=12)
    rig.request()
    assert rig.sends == [] and rig.state["confirmed"] == rig.state["reserved"] == 0
    rig.game("deal", "game-2")
    rig.frame(PLAYING)
    rig.terminal("game-2")
    assert rig.request().status == "sent"
    assert rig.state["confirmed"] == 1


def test_persistent_unknown_expires_and_repeated_frames_do_not_generate_events_or_tokens(rig):
    rig.start()
    unknown = Scene("other", reason="insufficient_visual")
    rig.frame(unknown)
    snapshot = rig.state
    assert snapshot["enabled"] and not snapshot["room_ready"]
    for _ in range(50):
        rig.frame(unknown)
    assert rig.state["events"] == snapshot["events"]
    assert rig.state["room_revision"] == snapshot["room_revision"]
    rig.advance(6)
    rig.engine.tick()
    snapshot = rig.state
    assert not snapshot["enabled"] and not snapshot["room_ready"]
    assert snapshot["events"][-1]["kind"] == "scene_timeout"
    for _ in range(50):
        rig.frame(unknown)
    assert rig.state["events"] == snapshot["events"]
    assert rig.state["room_revision"] == snapshot["room_revision"]
    rig.terminal()
    rig.request()
    assert not rig.sends


def test_only_complete_playing_label_refreshes_the_modal_proof(rig):
    rig.engine.set_running(True)
    rig.room()
    rig.game("deal")
    rig.frame(PLAYING)
    token = rig.state["room_revision"]
    for _ in range(40):
        rig.frame(Scene("playing", reason="table_visible"))
    assert not rig.state["room_ready"] and not rig.engine.arm(ROOM, 1, room_revision=token)
    rig.frame(PLAYING)
    assert rig.state["room_ready"] and rig.state["room_revision"] != token
    assert rig.engine.arm(ROOM, 1, room_revision=rig.state["room_revision"])


@pytest.mark.parametrize("change", ["window", "terms_aba", "new_game", "stop", "age", "unknown"])
def test_modal_revision_is_compared_under_the_arm_lock_even_for_equal_terms(rig, change):
    rig.engine.set_running(True)
    rig.room()
    token = rig.state["room_revision"]
    if change == "window":
        rig.window = replace(WINDOW, generation=WINDOW.generation + 1)
    elif change == "terms_aba":
        rig.room(replace(ROOM, ticket=601))
    elif change == "new_game":
        rig.game("deal")
        rig.frame(PLAYING)
    elif change == "stop":
        rig.engine.stop("user")
    elif change == "age":
        rig.advance(2)
    else:
        rig.frame(Scene("other"))
    if change != "new_game":
        rig.room()
    assert rig.state["room_ready"]
    assert not rig.engine.arm(ROOM, 1, room_revision=token)
    new_token = rig.state["room_revision"]
    assert new_token != token
    if change != "new_game":
        for _ in range(60):
            rig.frame(Scene("room", venue=ROOM))
        assert rig.state["room_revision"] == new_token
    assert rig.engine.arm(ROOM, 1, room_revision=new_token)


def test_stopped_capture_drops_all_room_and_game_evidence_until_new_observation(rig):
    rig.start()
    rig.engine.set_running(False)
    stopped = rig.state
    for _ in range(20):
        rig.room()
        rig.game("deal", "stale")
    assert rig.state == stopped
    rig.engine.set_running(True)
    assert not rig.engine.arm(ROOM, 1)
    rig.room()
    assert rig.engine.arm(ROOM, 1)
    rig.game("deal", "previously-unseen-old-game")
    rig.terminal("previously-unseen-old-game")
    rig.request()
    assert not rig.sends
    rig.session = "new-run-and-connection"
    rig.game("deal", "game-1")
    rig.frame(PLAYING)
    rig.terminal()
    assert rig.request().status == "sent"


def test_native_failure_reason_codes_have_safe_chinese_diagnostics(rig):
    rig.start(1)
    rig.terminal()
    result = rig.request(lambda *_: DispatchResult("not_sent", "window_obscured"))
    assert result.reason == "window_obscured"
    assert "遮挡" in rig.state["message"] and "未发送" in rig.state["message"]
    assert rig.state["events"][-1]["reason"] == "window_obscured"
    assert rig.state["confirmed"] == rig.state["reserved"] == 0


def test_both_witnesses_must_remain_fresh_through_final_native_guard(rig):
    rig.start()
    rig.terminal()
    rig.frame(SETTLEMENT)
    rig.advance(0.9)
    def verify(_frame, guard):
        assert guard()
        rig.advance(0.8)  # second sample still fresh, first has now expired
        assert not guard()
        return DispatchResult("not_sent", "guard_or_frame_expired")
    assert rig.frame(SETTLEMENT, verify).status == "not_sent"
    assert rig.state["reserved"] == 0 and not rig.sends and not rig.state["enabled"]


def test_only_unlabelled_table_after_manual_deal_times_out_with_zero_count(rig):
    rig.start()
    rig.terminal()
    rig.game("deal", "game-2")
    table = Scene("playing", reason="table_visible")
    for _ in range(31):
        rig.advance(1)
        rig.frame(table)
    assert not rig.state["enabled"] and rig.state["confirmed"] == rig.state["reserved"] == 0
    assert rig.state["events"][-1]["kind"] == "room_timeout"
    rig.terminal("game-2")
    rig.request()
    assert not rig.sends


def test_stop_arriving_during_journal_reservation_prevents_callback(rig, monkeypatch):
    rig.start(1)
    rig.terminal()
    rig.frame(SETTLEMENT)
    entered, release = threading.Event(), threading.Event()
    journal = rig.engine._journal
    reserve = journal.reserve
    def slow_commit(*args):
        entered.set()
        assert release.wait(5)
        return reserve(*args)
    monkeypatch.setattr(journal, "reserve", slow_commit)
    with ThreadPoolExecutor(max_workers=2) as pool:
        submitting = pool.submit(rig.frame, SETTLEMENT)
        assert entered.wait(5)
        stopping = pool.submit(rig.engine.stop, "user")
        cutoff = time.monotonic() + 4
        while rig.engine._permit.is_set() and time.monotonic() < cutoff:
            time.sleep(.001)
        try:
            assert not rig.engine._permit.is_set() and not stopping.done()
        finally:
            release.set()
        stopping.result(5)
        assert submitting.result(5).status == "not_sent"
    assert not rig.sends and not rig.state["enabled"] and rig.state["reserved"] == 0
    rig.request()
    assert not rig.sends


def test_120_fault_cycles_inject_revocation_ambiguity_and_manual_races(tmp_path):
    outcomes = []
    for number in range(120):
        # Each cycle has its own genuinely observed baseline and user consent.
        # Reuse the physical database to exercise recovery and key collisions.
        scenario = number % 6
        run = Rig(tmp_path / "fault-cycles.db", session=f"capture-{number}")
        try:
            run.engine.set_running(True)
            run.room()
            run.game("deal")
            assert run.engine.arm(ROOM, 1)
            run.frame(PLAYING)
            run.terminal()
            run.frame(SETTLEMENT)
            if scenario == 0:
                run.engine.stop("user")
                run.frame(SETTLEMENT)
            elif scenario == 1:
                run.engine.lost("connection_changed")
                run.frame(SETTLEMENT)
            else:
                def fault(observation, guard):
                    assert guard()
                    if scenario == 2:
                        run.engine.stop("user")
                        assert not guard()
                        return DispatchResult("not_sent", "guard_closed")
                    if scenario == 3:
                        run.send(observation, guard)
                        raise OSError("after the simulated send")
                    if scenario == 4:
                        run.game("deal", "game-2")
                        run.frame(PLAYING)
                        assert not guard()
                        return DispatchResult("not_sent", "user_input")
                    run.send(observation, guard)
                    return DispatchResult("sent")
                run.frame(SETTLEMENT, fault)
            if scenario == 5:
                run.advance(31)
                run.engine.tick()
            for _ in range(3):
                run.game("settlement", version=80)
                run.request()
            assert not run.state["enabled"]
            assert (len(run.sends), run.state["reserved"], run.state["confirmed"]) == (
                int(scenario in (3, 5)), int(scenario in (3, 5)), int(scenario == 4))
            outcomes.append((len(run.sends), run.state["reserved"], run.state["confirmed"]))
        finally:
            run.engine.close()
    assert tuple(map(sum, zip(*outcomes, strict=True))) == (40, 40, 20)
