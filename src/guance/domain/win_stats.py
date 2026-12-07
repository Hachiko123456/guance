"""Pure domain logic for GuanDan team outcome evaluation and win-rate statistics.

No Qt, Win32, filesystem, or network dependencies: evaluates team win/loss and
level delta strictly from observed public finish ranks, and aggregates session,
overall, and per-model statistics without retaining private hands or identities.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

OutcomeTier = Literal[
    "double_win",
    "single_win",
    "narrow_win",
    "narrow_loss",
    "single_loss",
    "double_loss",
]

_TIER_META: dict[OutcomeTier, tuple[bool, int, str, str]] = {
    "double_win": (True, 3, "双上 (+3)", "双上"),
    "single_win": (True, 2, "单上 (+2)", "单上"),
    "narrow_win": (True, 1, "小胜 (+1)", "小胜"),
    "narrow_loss": (False, -1, "小负 (-1)", "小负"),
    "single_loss": (False, -2, "被单下 (-2)", "单下"),
    "double_loss": (False, -3, "被双下 (-3)", "双下"),
}


_ROOM_LABELS: dict[str, tuple[str, str]] = {
    "classic_entry": ("经典初级场", "初级"),
    "classic_middle": ("经典中级场", "中级"),
    "classic_advanced": ("经典高级场", "高级"),
    "classic_master": ("经典大师场", "大师"),
    "": ("未分类", "未知"),
    "unknown": ("未分类", "未知"),
}

_ROOM_SORT_ORDER: dict[str, int] = {
    "": 0,
    "classic_entry": 1,
    "classic_middle": 2,
    "classic_advanced": 3,
    "classic_master": 4,
    "unknown": 99,
}


def classify_room_tag(
    ticket: int | None = None,
    base_score: int | None = None,
    cap: int | None = None,
) -> str:
    """Classify a room into a canonical privacy-safe tag from observed fee terms."""
    t = ticket if (type(ticket) is int and ticket >= 0) else None
    b = base_score if (type(base_score) is int and base_score > 0) else None
    c = cap if (type(cap) is int and cap > 0) else None
    if (t, b, c) == (100, 1000, 20000):
        return "classic_entry"
    if (t, b, c) == (600, 4000, 70000):
        return "classic_middle"
    if b == 1000 and t in (None, 100) and c in (None, 20000):
        return "classic_entry"
    if b == 4000 and t in (None, 600) and c in (None, 70000):
        return "classic_middle"
    if b is not None:
        return f"classic_base_{b}"
    return ""


def normalize_room_filter(room_filter: str | None) -> str:
    """Normalize a requested stats room filter ('' means all rooms)."""
    raw = str(room_filter or "").strip().lower()
    if not raw or raw == "all":
        return ""
    if raw in ("unknown", "unclassified"):
        return "unknown"
    return raw[:40]


def room_display_label(room_tag: str) -> str:
    tag = str(room_tag or "").strip()
    if tag in _ROOM_LABELS:
        return _ROOM_LABELS[tag][0]
    if tag.startswith("classic_base_") and tag[13:].isdigit():
        return f"经典场(底{tag[13:]})"
    return tag or "未分类"


def room_short_label(room_tag: str) -> str:
    tag = str(room_tag or "").strip()
    if tag in _ROOM_LABELS:
        return _ROOM_LABELS[tag][1]
    if tag.startswith("classic_base_") and tag[13:].isdigit():
        return f"底{tag[13:]}"
    return tag[:8] if tag else ""


def room_sort_key(room_tag: str) -> tuple[int, str]:
    tag = str(room_tag or "").strip()
    if not tag:
        return (99, "")
    return (_ROOM_SORT_ORDER.get(tag, 50), tag)


def relative_seat_label(my_seat: int, target_seat: int) -> str:
    """Return relation of target_seat to my_seat under counterclockwise play."""
    if type(my_seat) is not int or type(target_seat) is not int:
        return ""
    if my_seat not in range(4) or target_seat not in range(4):
        return ""
    diff = (my_seat - target_seat) % 4
    return ("self", "right", "partner", "left")[diff]


def format_beans_delta(value: int | None) -> str:
    if value is None:
        return "—"
    v = int(value)
    if v > 0:
        return f"+{v:,}"
    return f"{v:,}"


def format_beans_compact(value: int | None) -> str:
    if value is None:
        return ""
    v = int(value)
    sign = "+" if v > 0 else ("-" if v < 0 else "")
    av = abs(v)
    if av >= 10000:
        w = av / 10000.0
        txt = f"{w:.2f}".rstrip("0").rstrip(".")
        return f"{sign}{txt}w"
    if av >= 1000:
        k = av / 1000.0
        txt = f"{k:.1f}".rstrip("0").rstrip(".")
        return f"{sign}{txt}k"
    return f"{sign}{av}"


@dataclass(frozen=True, slots=True)
class GameOutcome:
    """Verified GuanDan team outcome for one completed game."""

    won: bool
    grade_delta: int
    tier: OutcomeTier
    label: str
    short_label: str
    my_rank: int
    partner_rank: int


@dataclass(frozen=True, slots=True)
class MatchRecord:
    """One privacy-safe completed game record for local win-rate tracking."""

    session_id: str
    game_id: str
    recorded_at: str
    model_id: str
    model_version: str
    level: int
    won: bool
    grade_delta: int
    tier: OutcomeTier
    my_rank: int
    partner_rank: int
    autoplay_used: bool = False

    @property
    def game_key(self) -> tuple[str, str]:
        return (self.session_id, self.game_id)

    @property
    def label(self) -> str:
        return _TIER_META[self.tier][2]

    @property
    def short_label(self) -> str:
        return _TIER_META[self.tier][3]

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "game_id": self.game_id,
            "recorded_at": self.recorded_at,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "level": int(self.level),
            "won": bool(self.won),
            "grade_delta": int(self.grade_delta),
            "tier": self.tier,
            "my_rank": int(self.my_rank),
            "partner_rank": int(self.partner_rank),
            "autoplay_used": bool(self.autoplay_used),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MatchRecord | None:
        if not isinstance(data, Mapping):
            return None
        session_id = str(data.get("session_id", "") or "").strip()
        game_id = str(data.get("game_id", "") or "").strip()
        tier = str(data.get("tier", "") or "")
        if not session_id or not game_id or tier not in _TIER_META:
            return None
        expected_won, expected_delta, _, _ = _TIER_META[tier]  # type: ignore[index]
        try:
            level = int(data.get("level", 0) or 0)
            my_rank = int(data.get("my_rank", -1))
            partner_rank = int(data.get("partner_rank", -1))
        except (TypeError, ValueError):
            return None
        if my_rank not in (-1, 1, 2, 3, 4) or partner_rank not in (-1, 1, 2, 3, 4):
            return None
        return cls(
            session_id=session_id,
            game_id=game_id,
            recorded_at=str(data.get("recorded_at", "") or ""),
            model_id=str(data.get("model_id", "") or "unknown"),
            model_version=str(data.get("model_version", "") or ""),
            level=level,
            won=expected_won,
            grade_delta=expected_delta,
            tier=tier,  # type: ignore[arg-type]
            my_rank=my_rank,
            partner_rank=partner_rank,
            autoplay_used=bool(data.get("autoplay_used", False)),
        )


def evaluate_game_outcome(
    my_seat: int, finish_ranks_by_seat: Sequence[int]
) -> GameOutcome | None:
    """Derive exact GuanDan team win/loss and grade delta from public finish ranks.

    Supports both ``ended`` snapshots (where 2 or 3 seats have finished with ranks
    ``1..3`` and unfinished seats hold ``-1``) and ``settled`` snapshots (all 4
    seats ranked ``1..4``). Returns ``None`` whenever the observer seat or team
    completion is unconfirmed.
    """
    if type(my_seat) is not int or my_seat not in range(4):
        return None
    if len(finish_ranks_by_seat) != 4:
        return None
    ranks: list[int] = []
    for value in finish_ranks_by_seat:
        if type(value) is not int or value not in (-1, 1, 2, 3, 4):
            return None
        ranks.append(value)

    finished = {seat: rank for seat, rank in enumerate(ranks) if rank in (1, 2, 3, 4)}
    # Finished ranks must form a valid contiguous prefix 1..k with no duplicates.
    if not finished or sorted(finished.values()) != list(range(1, len(finished) + 1)):
        return None
    # A GuanDan hand ends only when at least one team has both players finished.
    team0_done = 0 in finished and 2 in finished
    team1_done = 1 in finished and 3 in finished
    if not (team0_done or team1_done):
        return None

    first_seat = next(seat for seat, rank in finished.items() if rank == 1)
    first_partner = (first_seat + 2) % 4
    partner_of_first_rank = finished.get(first_partner, 4)

    my_team = {my_seat, (my_seat + 2) % 4}
    won = first_seat in my_team
    if partner_of_first_rank == 2:
        tier: OutcomeTier = "double_win" if won else "double_loss"
    elif partner_of_first_rank == 3:
        tier = "single_win" if won else "single_loss"
    elif partner_of_first_rank == 4:
        tier = "narrow_win" if won else "narrow_loss"
    else:
        return None

    _, grade_delta, label, short_label = _TIER_META[tier]
    # Infer rank 4 for the lone remaining player when 3 seats have finished.
    resolved = list(ranks)
    if len(finished) == 3:
        for seat in range(4):
            if resolved[seat] == -1:
                resolved[seat] = 4
    partner_seat = (my_seat + 2) % 4
    return GameOutcome(
        won=won,
        grade_delta=grade_delta,
        tier=tier,
        label=label,
        short_label=short_label,
        my_rank=resolved[my_seat],
        partner_rank=resolved[partner_seat],
    )


def _format_signed_int(value: int) -> str:
    return f"+{value}" if value > 0 else str(value)


def _format_signed_float(value: float) -> str:
    return f"+{value:.2f}" if value > 0 else f"{value:.2f}"


def tier_labels(tier: str) -> tuple[str, str]:
    """Return (label, short_label) for a known outcome tier."""
    meta = _TIER_META.get(tier)  # type: ignore[arg-type]
    if meta is None:
        return (tier, tier)
    return (meta[2], meta[3])


def summarize_counts(
    *,
    games: int,
    wins: int,
    grade_sum: int,
    double_wins: int = 0,
    single_wins: int = 0,
    narrow_wins: int = 0,
    narrow_losses: int = 0,
    single_losses: int = 0,
    double_losses: int = 0,
    streak: int = 0,
    autoplay_games: int = 0,
) -> dict[str, Any]:
    """Format pre-aggregated match counters into the canonical summary dict."""
    games = max(0, int(games))
    wins = max(0, min(games, int(wins)))
    losses = games - wins
    grade_sum = int(grade_sum)
    win_rate = round((wins * 100.0 / games), 1) if games else 0.0
    mean_grade = round((grade_sum / games), 2) if games else 0.0
    streak = int(streak)
    streak_label = (
        f"{streak} 连胜" if streak > 0 else f"{abs(streak)} 连败" if streak < 0 else "—"
    )
    return {
        "games": games,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "win_rate_text": f"{win_rate:.1f}%" if games else "—",
        "grade_sum": grade_sum,
        "grade_sum_text": _format_signed_int(grade_sum) if games else "0",
        "mean_grade": mean_grade,
        "mean_grade_text": _format_signed_float(mean_grade) if games else "0.00",
        "double_wins": max(0, int(double_wins)),
        "single_wins": max(0, int(single_wins)),
        "narrow_wins": max(0, int(narrow_wins)),
        "narrow_losses": max(0, int(narrow_losses)),
        "single_losses": max(0, int(single_losses)),
        "double_losses": max(0, int(double_losses)),
        "streak": streak,
        "streak_label": streak_label,
        "autoplay_games": max(0, int(autoplay_games)),
    }


def format_quick_summary(
    session_summary: Mapping[str, Any],
    total_summary: Mapping[str, Any],
) -> str:
    """Build the single-line header summary string for session and total stats."""
    if session_summary["games"] > 0:
        quick_summary = (
            f"本轮 {session_summary['wins']}胜{session_summary['losses']}负 "
            f"({session_summary['win_rate_text']} · {session_summary['grade_sum_text']}级)"
        )
        if total_summary["games"] > session_summary["games"]:
            quick_summary += (
                f" | 累计 {total_summary['wins']}胜{total_summary['losses']}负 "
                f"({total_summary['win_rate_text']})"
            )
        return quick_summary
    if total_summary["games"] > 0:
        return (
            f"累计 {total_summary['wins']}胜{total_summary['losses']}负 "
            f"({total_summary['win_rate_text']} · {total_summary['grade_sum_text']}级)"
        )
    return "战绩：等待首局结算"


def summarize_records(records: Iterable[MatchRecord]) -> dict[str, Any]:
    """Aggregate win rate, net grade delta, tier counts, and streak for a record list."""
    items = list(records)
    games = len(items)
    wins = sum(1 for item in items if item.won)
    grade_sum = sum(item.grade_delta for item in items)

    counts = {tier: 0 for tier in _TIER_META}
    for item in items:
        counts[item.tier] = counts.get(item.tier, 0) + 1

    streak = 0
    if items:
        last_won = items[-1].won
        for item in reversed(items):
            if item.won == last_won:
                streak += 1
            else:
                break
        if not last_won:
            streak = -streak

    autoplay_games = sum(1 for item in items if item.autoplay_used)
    return summarize_counts(
        games=games,
        wins=wins,
        grade_sum=grade_sum,
        double_wins=counts["double_win"],
        single_wins=counts["single_win"],
        narrow_wins=counts["narrow_win"],
        narrow_losses=counts["narrow_loss"],
        single_losses=counts["single_loss"],
        double_losses=counts["double_loss"],
        streak=streak,
        autoplay_games=autoplay_games,
    )


def build_win_stats_snapshot(
    all_records: Sequence[MatchRecord],
    session_records: Sequence[MatchRecord],
    *,
    current_model_id: str = "",
) -> dict[str, Any]:
    """Build a presentation-ready summary dict across session, current model, and all-time."""
    session_summary = summarize_records(session_records)
    total_summary = summarize_records(all_records)
    active_model = current_model_id.strip() if isinstance(current_model_id, str) else ""
    current_model_records = (
        [r for r in all_records if r.model_id == active_model] if active_model else []
    )
    current_model_summary = summarize_records(current_model_records)

    grouped: dict[str, list[MatchRecord]] = {}
    for record in all_records:
        key = record.model_id or "unknown"
        grouped.setdefault(key, []).append(record)
    by_model: list[dict[str, Any]] = []
    for model_id, items in sorted(grouped.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        summary = summarize_records(items)
        by_model.append({
            "model_id": model_id,
            "is_current": bool(active_model and model_id == active_model),
            **summary,
        })

    recent = [
        {
            "game_id": r.game_id,
            "level": r.level,
            "won": r.won,
            "grade_delta": r.grade_delta,
            "tier": r.tier,
            "label": r.label,
            "short_label": r.short_label,
            "model_id": r.model_id,
            "autoplay_used": r.autoplay_used,
            "recorded_at": r.recorded_at,
        }
        for r in reversed(all_records[-12:])
    ]

    last_result = f"上局：{all_records[-1].label}" if all_records else ""
    quick_summary = format_quick_summary(session_summary, total_summary)

    return {
        "session": session_summary,
        "total": total_summary,
        "current_model": current_model_summary,
        "current_model_id": active_model,
        "by_model": by_model,
        "recent": recent,
        "session_games": session_summary["games"],
        "total_games": total_summary["games"],
        "last_result": last_result,
        "quick_summary": quick_summary,
    }
