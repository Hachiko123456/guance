"""Pure domain Single Source of Truth (SSOT) for table doubling, room fees, and settlement risk.

Zero Qt, Win32, SQLite, filesystem, or network dependencies. Used uniformly by:
  - ``domain/state.py`` (live real-time ``table["table_economics"]`` during play & settlement)
  - ``infrastructure/storage/replays.py`` (live public replays & historical capture backfill)
  - ``infrastructure/storage/win_stats_repository.py`` (SQLite persistence & stats snapshots)
  - ``infrastructure/storage/data_transfer.py`` (multi-machine export/import)

Verified 100.00% exact across observed Tencent Daguandan non-bankrupt settlements:
  - ``my_effective_mult = m[self] * (m[opp_left] + m[opp_right]) / 2``
  - ``gross_risk(g) = min(room_cap, round(my_effective_mult * room_base_score * g))``
    for grade multipliers ``g in (1, 2, 4)``.
  - Net win = ``gross_risk(g) - room_ticket``; net loss = ``-(gross_risk(g) + room_ticket)``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .win_stats import classify_room_tag, relative_seat_label


def parse_four_ints(raw: Any) -> tuple[int, int, int, int] | None:
    """Parse a 4-seat sequence or CSV string into a strict 4-int tuple, or None."""
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if len(parts) != 4:
            return None
        try:
            return (int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]))
        except ValueError:
            return None
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        try:
            vals = tuple(int(v) for v in raw)
        except (TypeError, ValueError):
            return None
        if any(isinstance(v, bool) for v in raw):
            return None
        return (vals[0], vals[1], vals[2], vals[3])
    return None


def format_four_ints_csv(values: Sequence[int] | None) -> str:
    parsed = parse_four_ints(values)
    if parsed is None:
        return ""
    return ",".join(str(v) for v in parsed)


def _clean_int(value: Any, *, minimum: int | None = None) -> int | None:
    if value is None or isinstance(value, bool) or value == "":
        return None
    try:
        num = int(value)
    except (TypeError, ValueError):
        return None
    if minimum is not None and num < minimum:
        return None
    return num


def _clean_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool) or value == "":
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if (num == num and abs(num) != float("inf")) else None


def normalize_double_timeline(
    raw_timeline: Sequence[Mapping[str, Any]] | None,
    *,
    my_seat: int = -1,
) -> tuple[dict[str, Any], ...]:
    """Attach relative-seat labels to an ordered cmd=3003 pre-play doubling timeline."""
    if not raw_timeline:
        return ()
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_timeline[:16]):
        if not isinstance(item, Mapping):
            continue
        seat = _clean_int(item.get("seat"))
        if seat is not None and seat not in range(4):
            seat = None
        snap = parse_four_ints(item.get("seat_snapshot"))
        mult = _clean_int(item.get("mult"), minimum=1)
        if mult is None and seat is not None and snap is not None:
            mult = max(1, snap[seat])
        entry: dict[str, Any] = {"step": idx + 1}
        if seat is not None:
            entry["seat"] = seat
            rel = relative_seat_label(my_seat, seat)
            if rel:
                entry["rel_seat"] = rel
        if mult is not None:
            entry["mult"] = mult
        if snap is not None:
            entry["seat_snapshot"] = list(snap)
        vals = item.get("reported_values")
        if isinstance(vals, (list, tuple)) and vals:
            clean_vals = [round(v, 4) for v in (_clean_float(x) for x in vals) if v is not None]
            if clean_vals:
                entry["reported_values"] = clean_vals
        out.append(entry)
    return tuple(out)


@dataclass(frozen=True, slots=True)
class TableEconomicsSnapshot:
    """Privacy-safe, canonical room fees, per-seat doubling breakdown, and settlement risk."""

    room_tag: str
    room_ticket: int | None
    room_base_score: int | None
    room_cap: int | None

    my_seat: int
    seat_double_multipliers: tuple[int, int, int, int] | None
    double_source: str  # "settled" | "live_3003" | "none"

    my_double_mult: int
    partner_double_mult: int
    opp_left_double_mult: int
    opp_right_double_mult: int

    partner_doubled: bool
    partner_super_doubled: bool
    opp_2x_seats: tuple[str, ...]
    opp_4x_seats: tuple[str, ...]

    my_team_avg_mult: float | None
    opp_team_avg_mult: float | None
    my_effective_mult: float | None

    risk_gross_1x: int | None
    risk_gross_2x: int | None
    risk_gross_4x: int | None
    risk_win_net_1x: int | None
    risk_win_net_2x: int | None
    risk_win_net_4x: int | None
    risk_loss_net_1x: int | None
    risk_loss_net_2x: int | None
    risk_loss_net_4x: int | None
    max_risk_beans: int | None

    # Settled actuals (populated once 3008 arrives; None during live play)
    seat_bean_deltas: tuple[int, int, int, int] | None
    seat_settlement_flags: tuple[int, int, int, int] | None
    my_bean_delta: int | None
    net_bean_delta: int | None
    grade_multiplier: int | None
    table_multiplier: float | None
    double_factor: float | None
    server_duration_s: int | None
    bankruptcy_protected: bool

    double_timeline: tuple[dict[str, Any], ...] = ()

    @property
    def table_double_mults_csv(self) -> str:
        return format_four_ints_csv(self.seat_double_multipliers)

    @property
    def table_bean_deltas_csv(self) -> str:
        return format_four_ints_csv(self.seat_bean_deltas)

    @property
    def table_settle_flags_csv(self) -> str:
        return format_four_ints_csv(self.seat_settlement_flags)

    def to_dict(self) -> dict[str, Any]:
        """Serialize into canonical JSON-safe dictionary for state, replays, and exports."""
        data: dict[str, Any] = {
            "room": {
                "tag": self.room_tag,
                "ticket": self.room_ticket,
                "base_score": self.room_base_score,
                "cap": self.room_cap,
            },
            "double_source": self.double_source,
            "seat_double_multipliers": (
                list(self.seat_double_multipliers)
                if self.seat_double_multipliers is not None
                else None
            ),
            "my_double_mult": self.my_double_mult,
            "partner_double_mult": self.partner_double_mult,
            "opp_left_double_mult": self.opp_left_double_mult,
            "opp_right_double_mult": self.opp_right_double_mult,
            "partner_doubled": self.partner_doubled,
            "partner_super_doubled": self.partner_super_doubled,
            "opp_2x_seats": list(self.opp_2x_seats),
            "opp_4x_seats": list(self.opp_4x_seats),
            "my_team_avg_mult": self.my_team_avg_mult,
            "opp_team_avg_mult": self.opp_team_avg_mult,
            "my_effective_mult": self.my_effective_mult,
            "risk": {
                "gross_1x": self.risk_gross_1x,
                "gross_2x": self.risk_gross_2x,
                "gross_4x": self.risk_gross_4x,
                "win_net_1x": self.risk_win_net_1x,
                "win_net_2x": self.risk_win_net_2x,
                "win_net_4x": self.risk_win_net_4x,
                "loss_net_1x": self.risk_loss_net_1x,
                "loss_net_2x": self.risk_loss_net_2x,
                "loss_net_4x": self.risk_loss_net_4x,
                "max_risk_beans": self.max_risk_beans,
            },
            "bankruptcy_protected": self.bankruptcy_protected,
        }
        if self.double_timeline:
            data["double_timeline"] = list(self.double_timeline)
        return data


def compute_table_economics(
    *,
    my_seat: int = -1,
    seat_double_multipliers: Any = None,
    live_seat_snapshot: Any = None,
    room_ticket: Any = None,
    room_base_score: Any = None,
    room_cap: Any = None,
    room_tag: str = "",
    seat_bean_deltas: Any = None,
    seat_settlement_flags: Any = None,
    grade_multiplier: Any = None,
    table_multiplier: Any = None,
    double_factor: Any = None,
    server_duration_s: Any = None,
    double_timeline: Sequence[Mapping[str, Any]] | None = None,
) -> TableEconomicsSnapshot:
    """Compute canonical room fees, relative doubling breakdown, and exact 1x/2x/4x settlement risk."""
    seat = int(my_seat) if (isinstance(my_seat, int) and not isinstance(my_seat, bool) and my_seat in range(4)) else -1
    ticket = _clean_int(room_ticket, minimum=0)
    base = _clean_int(room_base_score, minimum=1)
    cap = _clean_int(room_cap, minimum=1)
    tag = str(room_tag or "").strip()[:40] or classify_room_tag(ticket, base, cap)

    settled_mults = parse_four_ints(seat_double_multipliers)
    live_mults = parse_four_ints(live_seat_snapshot)
    if settled_mults is not None and all(1 <= v <= 64 for v in settled_mults):
        mults: tuple[int, int, int, int] | None = settled_mults
        double_source = "settled"
    elif live_mults is not None and all(1 <= v <= 64 for v in live_mults):
        mults = live_mults
        double_source = "live_3003"
    else:
        mults = None
        double_source = "none"

    my_mult = 1
    partner_mult = 1
    opp_left_mult = 1
    opp_right_mult = 1
    opp_2x: list[str] = []
    opp_4x: list[str] = []
    my_team_avg: float | None = None
    opp_team_avg: float | None = None
    my_eff_mult: float | None = None

    if mults is not None and seat in range(4):
        partner_seat = (seat + 2) % 4
        left_seat = (seat + 1) % 4
        right_seat = (seat + 3) % 4
        my_mult = max(1, mults[seat])
        partner_mult = max(1, mults[partner_seat])
        opp_left_mult = max(1, mults[left_seat])
        opp_right_mult = max(1, mults[right_seat])
        for rel_label, m_val in (("left", opp_left_mult), ("right", opp_right_mult)):
            if m_val >= 4:
                opp_4x.append(rel_label)
            elif m_val >= 2:
                opp_2x.append(rel_label)
        my_team_avg = round((my_mult + partner_mult) / 2.0, 4)
        opp_team_avg = round((opp_left_mult + opp_right_mult) / 2.0, 4)
        my_eff_mult = round(my_mult * opp_team_avg, 4)

    def _gross(grade_mult: int) -> int | None:
        if base is None:
            return None
        eff = my_eff_mult if my_eff_mult is not None else 1.0
        raw = int(round(eff * base * grade_mult))
        return min(cap, raw) if cap is not None else raw

    g1 = _gross(1)
    g2 = _gross(2)
    g4 = _gross(4)

    w1 = None if (g1 is None or ticket is None) else (g1 - ticket)
    w2 = None if (g2 is None or ticket is None) else (g2 - ticket)
    w4 = None if (g4 is None or ticket is None) else (g4 - ticket)
    l1 = None if (g1 is None or ticket is None) else -(g1 + ticket)
    l2 = None if (g2 is None or ticket is None) else -(g2 + ticket)
    l4 = None if (g4 is None or ticket is None) else -(g4 + ticket)

    beans = parse_four_ints(seat_bean_deltas)
    flags = parse_four_ints(seat_settlement_flags)
    my_bean = beans[seat] if (beans is not None and seat in range(4)) else None
    net_bean = (my_bean - ticket) if (my_bean is not None and ticket is not None) else None
    bankrupt = bool(flags is not None and any(f == 2 for f in flags))

    g_mult = _clean_int(grade_multiplier, minimum=1)
    t_mult = _clean_float(table_multiplier)
    d_fac = _clean_float(double_factor)
    s_dur = _clean_int(server_duration_s, minimum=0)

    timeline = normalize_double_timeline(double_timeline, my_seat=seat)

    return TableEconomicsSnapshot(
        room_tag=tag,
        room_ticket=ticket,
        room_base_score=base,
        room_cap=cap,
        my_seat=seat,
        seat_double_multipliers=mults,
        double_source=double_source,
        my_double_mult=my_mult,
        partner_double_mult=partner_mult,
        opp_left_double_mult=opp_left_mult,
        opp_right_double_mult=opp_right_mult,
        partner_doubled=partner_mult >= 2,
        partner_super_doubled=partner_mult >= 4,
        opp_2x_seats=tuple(opp_2x),
        opp_4x_seats=tuple(opp_4x),
        my_team_avg_mult=my_team_avg,
        opp_team_avg_mult=opp_team_avg,
        my_effective_mult=my_eff_mult,
        risk_gross_1x=g1,
        risk_gross_2x=g2,
        risk_gross_4x=g4,
        risk_win_net_1x=w1,
        risk_win_net_2x=w2,
        risk_win_net_4x=w4,
        risk_loss_net_1x=l1,
        risk_loss_net_2x=l2,
        risk_loss_net_4x=l4,
        max_risk_beans=g4,
        seat_bean_deltas=beans,
        seat_settlement_flags=flags,
        my_bean_delta=my_bean,
        net_bean_delta=net_bean,
        grade_multiplier=g_mult,
        table_multiplier=round(t_mult, 4) if t_mult is not None else None,
        double_factor=round(d_fac, 4) if d_fac is not None else None,
        server_duration_s=s_dur,
        bankruptcy_protected=bankrupt,
        double_timeline=timeline,
    )


def extract_table_economics_from_table(
    table: Mapping[str, Any],
    *,
    room_tag: str = "",
    room_ticket: int | None = None,
    room_base_score: int | None = None,
    room_cap: int | None = None,
) -> TableEconomicsSnapshot:
    """Single canonical extractor from a ``GameState.to_table_dict()`` snapshot."""
    s_metrics = table.get("settlement_metrics")
    if not isinstance(s_metrics, Mapping):
        s_metrics = {}
    mult_ev = table.get("multiplier_evidence")
    if not isinstance(mult_ev, Mapping):
        mult_ev = {}

    t_ticket = table.get("room_ticket") if room_ticket is None else room_ticket
    t_base = table.get("room_base_score") if room_base_score is None else room_base_score
    if t_base is None:
        t_base = s_metrics.get("base_score")
    t_cap = table.get("room_cap") if room_cap is None else room_cap
    t_tag = str(room_tag or "").strip() or str(table.get("room_tag") or "").strip()

    try:
        my_seat = int(table.get("my_seat", -1))
    except (TypeError, ValueError):
        my_seat = -1

    raw_timeline = None
    existing_econ = table.get("table_economics")
    if isinstance(existing_econ, Mapping) and isinstance(existing_econ.get("double_timeline"), (list, tuple)):
        raw_timeline = existing_econ.get("double_timeline")
    elif isinstance(mult_ev.get("double_timeline"), (list, tuple)):
        raw_timeline = mult_ev.get("double_timeline")

    return compute_table_economics(
        my_seat=my_seat,
        seat_double_multipliers=s_metrics.get("seat_double_multipliers"),
        live_seat_snapshot=mult_ev.get("reported_seat_snapshot"),
        room_ticket=t_ticket,
        room_base_score=t_base,
        room_cap=t_cap,
        room_tag=t_tag,
        seat_bean_deltas=s_metrics.get("seat_bean_deltas"),
        seat_settlement_flags=s_metrics.get("seat_settlement_flags"),
        grade_multiplier=s_metrics.get("grade_multiplier"),
        table_multiplier=s_metrics.get("table_multiplier"),
        double_factor=s_metrics.get("double_factor"),
        server_duration_s=s_metrics.get("server_duration_s"),
        double_timeline=raw_timeline,
    )


__all__ = [
    "TableEconomicsSnapshot",
    "compute_table_economics",
    "extract_table_economics_from_table",
    "format_four_ints_csv",
    "normalize_double_timeline",
    "parse_four_ints",
]
