"""Qt-free presentation projection helpers extracted from GuanceViewModel.

Keeping pure formatting, localization, table/counter projection, and candidate
scoring helpers out of the QObject shell keeps ``GuanceViewModel`` lean and
directly unit-testable without a Qt event loop.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
import math
from typing import Any

from guance.domain.cards import CardCodecError, card_parts
from .formatting import (
    counter_rank_order,
    display_card,
    kind_name,
    public_play_display_order,
    safe_text,
    seat_name,
)

DEVICE_REASON_LABELS: dict[str, str] = {
    "CUDA_PROBE_OK": "CUDA 执行探测成功",
    "FORCED_CPU": "已强制使用 CPU",
    "LEGACY_CPU_CONTRACT": "旧 CPU 契约",
    "CPU_ONLY_TORCH": "当前 Torch 为 CPU-only 构建",
    "NO_CUDA_DEVICE": "未检测到可用 CUDA 设备",
    "CUDA_NOT_AVAILABLE": "CUDA 不可用",
    "CUDA_INIT_UNAVAILABLE": "CUDA 初始化不可用",
    "CUDA_PROBE_OOM": "CUDA 显存不足",
    "CUDA_PROBE_FAILED": "CUDA 执行探测失败",
    "TORCH_UNAVAILABLE": "Torch 不可用",
}

_TERMINAL_PHASES = frozenset({
    "idle", "error", "stopped", "stopping", "ended", "settled",
    "game_over", "finished", "complete", "settlement",
})


def display_rank(value: Any) -> str:
    if isinstance(value, dict):
        return safe_text(value.get("rank", "?"), 12)
    try:
        rank = int(value)
    except (TypeError, ValueError):
        return safe_text(value, 12)
    return {1: "A", 11: "J", 12: "Q", 13: "K", 14: "小王", 15: "大王"}.get(rank, str(rank))


def device_summary(metadata: Mapping[str, Any]) -> str:
    requested = str(metadata.get("requested_device", "") or "")
    actual = str(metadata.get("actual_device", "") or "")
    reason = str(metadata.get("device_reason", "") or "")
    label = DEVICE_REASON_LABELS.get(reason, reason)
    if actual.startswith("cuda:"):
        return safe_text(f"当前使用 GPU 推理（{actual}）", 160)
    if actual == "cpu":
        if metadata.get("device_fallback") is True:
            detail = f"GPU 不可用，当前使用 CPU 推理：{label}"
            if requested:
                detail += f"（请求：{requested}）"
            return safe_text(detail, 160)
        if reason == "FORCED_CPU":
            return "已强制使用 CPU 推理"
        if reason == "LEGACY_CPU_CONTRACT":
            return "旧 CPU 契约：当前使用 CPU 推理"
        return "当前使用 CPU 推理"
    if reason:
        detail = f"推理设备尚未确定：{label}"
        if requested:
            detail += f"（请求：{requested}）"
        return safe_text(detail, 160)
    return ""


def project_model_metadata(value: Any, status: str) -> dict[str, Any]:
    """Expose only bounded, provider-neutral metadata to QML."""
    source = value if isinstance(value, Mapping) else {}

    def text(key: str, *aliases: str, limit: int = 200) -> str:
        raw = source.get(key)
        if raw in (None, ""):
            for alias in aliases:
                raw = source.get(alias)
                if raw not in (None, ""):
                    break
        return safe_text(raw, limit).strip()

    raw_capabilities = source.get("capabilities", {})
    capabilities: dict[str, bool] = {}
    if isinstance(raw_capabilities, Mapping):
        for key, enabled in raw_capabilities.items():
            if isinstance(key, str) and key and type(enabled) is bool and len(key) <= 64:
                capabilities[key] = enabled
    result: dict[str, Any] = {
        "status": text("status", limit=32) or safe_text(status, 32),
        "provider": text("provider"),
        "backend": text("backend"),
        "runtime": text("runtime"),
        "model_version": text("model_version"),
        "capabilities": capabilities,
        "fingerprint": text("fingerprint", "model_sha256", limit=128),
    }
    for key, limit in (
        ("runtime_version", 80), ("runtime_contract", 80), ("bundle_fingerprint", 128),
        ("deployment_fingerprint", 128), ("score_kind", 80),
        ("classification", 80), ("formal_evaluation_status", 80),
        ("champion_status", 80), ("requested_device", 16), ("actual_device", 16),
        ("device_reason", 64), ("torch_cuda_build", 32), ("device_evidence", 128),
    ):
        item_val = text(key, limit=limit)
        if item_val:
            result[key] = item_val
    iteration = source.get("iteration")
    if type(iteration) is int and 0 <= iteration < 2**31:
        result["iteration"] = iteration
    for key in ("experimental", "production_ready", "strength_claim", "public_self_supported",
                "device_fallback"):
        if type(source.get(key)) is bool:
            result[key] = source[key]
    summary = device_summary(result)
    if summary:
        result["device_summary"] = summary
    return result


def localize_certificate_summary(state: str, value: Any) -> str:
    text = safe_text(value, 300).strip()
    lower = text.lower()
    if any("\u4e00" <= char <= "\u9fff" for char in text):
        return text
    if state in {"trusted", "ready", "installed", "already_trusted"}:
        return "本机证书已受信任，可以直接开始使用。"
    if "not present" in lower or "missing" in lower:
        return "尚未生成本机证书；点击“开始使用”会先显示授权说明。"
    if "already trusted" in lower or "trust check completed" in lower:
        return "本机证书已受信任，可以直接开始使用。"
    return "尚未确认本机证书信任状态；首次使用会先显示授权说明。"


def localize_error(value: Any, error_code: Any = "") -> str:
    text = safe_text(value, 500).strip()
    if not text:
        return ""
    if any("\u4e00" <= char <= "\u9fff" for char in text):
        return text
    haystack = f"{error_code} {text}".lower()
    if "certificate" in haystack or "capture ca" in haystack or "trusted" in haystack:
        return "本机证书尚未受信任。请点击“开始使用”，在授权框中勾选同意后继续；未授权不会修改网络。"
    if "helper" in haystack and "not found" in haystack:
        return "未找到采集组件。请修复安装并确认采集助手（guance-capture.exe / mitmdump.exe）已存在后重试。"
    if "addon" in haystack and "not found" in haystack:
        return "未找到采集规则文件。请修复安装后重试。"
    if "listener" in haystack or "port" in haystack:
        return "采集组件未能启动监听。请检查端口 18080 是否被占用，修复后再试。"
    if "proxy" in haystack:
        return "本机代理设置未能安全应用。请点击“修复网络”恢复设置后重试。"
    if "model_output" in haystack:
        return "建议未通过校验。请在诊断中查看失败原因。"
    if "model_inference" in haystack or "model_timeout" in haystack:
        return "模型计算遇到问题。请在诊断中查看失败原因。"
    if "model_unavailable" in haystack:
        return "当前运行环境不支持所选模型格式或缺少对应运行时（严禁静默回退）。请在设置中检查并切换当前环境受支持的模型（如 [ONNX] 或 [PT]），或在诊断中查看原因。"
    if "model" in haystack:
        return "模型暂不可用。请在设置中检查已选模型，在诊断中查看原因。"
    if "protocol_rejected" in haystack or "protocol frame rejected" in haystack:
        return "本局协议数据未通过校验，已跳过本局同步。请人工接管本局，等待下一局发牌自动恢复（详情见诊断）。"
    if (
        "state_invalid" in haystack
        or "confirmed state rejected" in haystack
        or "state_out_of_order" in haystack
        or "seat_evidence_conflict" in haystack
        or "manual_seat_conflict" in haystack
    ):
        return "本局牌桌状态校验异常，已跳过本局同步。请人工接管本局，等待下一局发牌自动恢复（详情见诊断）。"
    if (
        "capture_paused" in haystack
        or "frame_sequence" in haystack
        or "frame_direction" in haystack
        or "reconnect" in haystack
    ):
        return "本局连接或数据流中断，已跳过本局同步。请人工接管本局，等待下一局发牌自动恢复（详情见诊断）。"
    if (
        "live_state_unavailable" in haystack
        or "live_protocol" in haystack
        or "live_exchange" in haystack
        or "previous_result" in haystack
    ):
        return "本局处于暂不支持的对局形态，已跳过本局推荐，等待下一局发牌自动恢复（详情见诊断）。"
    if "capture" in haystack or "runtime" in haystack:
        return "采集服务未能启动。请打开“诊断”查看具体原因，修复后再试。"
    return text


def build_table_rows(
    data: Mapping[str, Any], *, level: int, my_seat: int, fallback_phase: str
) -> list[dict[str, Any]]:
    history = [item for item in data.get("history", ()) if isinstance(item, Mapping)]
    latest_trick = max((int(item.get("trick", 0) or 0) for item in history), default=0)
    selected: dict[int, Mapping[str, Any]] = {}
    for item in history:
        try:
            seat = int(item.get("player", -1))
        except (TypeError, ValueError):
            seat = -1
        if seat in range(4) and int(item.get("trick", 0) or 0) == latest_trick:
            selected[seat] = item
    order = [(my_seat + offset) % 4 for offset in (0, 3, 2, 1)] if my_seat in range(4) else [0, 1, 2, 3]
    remaining = data.get("remaining", ())
    finish_ranks = data.get("finish_ranks_by_seat", ())
    raw_current = data.get("current_seat", -1)
    try:
        current_seat = int(raw_current)
    except (TypeError, ValueError):
        current_seat = -1
    phase = str(data.get("phase", fallback_phase)).strip().lower()
    live = phase not in _TERMINAL_PHASES
    rank_labels = {1: "头游", 2: "二游", 3: "三游", 4: "末游"}
    rows: list[dict[str, Any]] = []
    for index, seat in enumerate(order):
        item = selected.get(seat)
        kind = str(item.get("kind", "none")) if item else "none"
        cards = [
            display_card(card, level)
            for card in public_play_display_order(item.get("cards", ()), level, item.get("combo_type"))
        ] if item else []
        try:
            count = int(remaining[seat])
        except (IndexError, KeyError, TypeError, ValueError):
            count = 0
        if my_seat in range(4):
            label = seat_name(seat, my_seat)
            absolute = f"座位 {seat}"
        else:
            label = f"座位 {seat}"
            absolute = label
        finish_rank = -1
        try:
            if 0 <= seat < len(finish_ranks):
                candidate_rank = int(finish_ranks[seat])
                if candidate_rank in range(1, 5):
                    finish_rank = candidate_rank
        except (TypeError, ValueError):
            finish_rank = -1
        rows.append({
            "seat": seat,
            "name": label,
            "absolute": absolute,
            "arrow": "" if index == 0 else "→",
            "count": count,
            "finishRank": finish_rank,
            "finishRankLabel": rank_labels.get(finish_rank, ""),
            "active": live and seat == current_seat,
            "kind": kind,
            "kindLabel": "过牌" if kind == "pass" else ("出牌" if kind == "play" else "未出牌"),
            "cards": cards,
        })
    return rows


def build_card_counter(data: Mapping[str, Any]) -> tuple[list[dict[str, Any]], int]:
    raw = data.get("card_counter", ())
    by_rank: dict[str, Mapping[str, Any]] = {}
    if isinstance(raw, Mapping):
        raw = [
            {"rank": rank, **(value if isinstance(value, Mapping) else {})}
            for rank, value in raw.items()
        ]
    for item in raw if isinstance(raw, (list, tuple)) else ():
        if isinstance(item, Mapping):
            by_rank[str(item.get("rank", ""))] = item
    active_level = 0
    for rank_str, item in by_rank.items():
        if bool(item.get("is_level", False)):
            try:
                parsed = int(rank_str)
            except (TypeError, ValueError):
                parsed = 0
            if 1 <= parsed <= 13:
                active_level = parsed
                break
    if active_level == 0:
        try:
            raw_lvl = int(data.get("level", 0) or 0)
        except (TypeError, ValueError):
            raw_lvl = 0
        if 1 <= raw_lvl <= 13:
            active_level = raw_lvl
    rank_values = counter_rank_order(active_level)
    result: list[dict[str, Any]] = []
    for rank in rank_values:
        item = by_rank.get(str(rank), {})

        def number(key: str) -> int:
            try:
                return max(0, int(item.get(key, 0) or 0))
            except (TypeError, ValueError):
                return 0

        total_value = number("total")
        if total_value <= 0:
            total_value = 2 if rank in (14, 15) else 8
        played_value = number("played")
        in_hand_value = number("in_hand")
        if "remaining" in item:
            remaining_value = number("remaining")
        elif "unseen" in item:
            remaining_value = number("unseen")
        else:
            remaining_value = max(0, total_value - played_value - in_hand_value)
        result.append({
            "rank": rank,
            "label": display_rank(rank),
            "total": total_value,
            "played": played_value,
            "inHand": in_hand_value,
            "partnerInHand": 0,
            "publicRemaining": remaining_value,
            "remaining": remaining_value,
            "unseen": remaining_value,
            "isLevel": bool(item.get("is_level", False)),
            "bombRisk": bool(rank < 14 and remaining_value >= 4),
        })
    try:
        total = int(
            data.get(
                "counter_public_remaining_total",
                data.get("counter_unseen_total", sum(item["remaining"] for item in result)),
            )
            or 0
        )
    except (TypeError, ValueError):
        total = sum(item["unseen"] for item in result)
    return result, max(0, total)


def project_card_counter_excluding_partner(
    data: Mapping[str, Any],
    *,
    partner_cards: Iterable[int],
) -> tuple[list[dict[str, Any]], int]:
    """Pure display-only card counter excluding synced teammate unplayed cards.

    Deduplicates against own physical hand codes and publicly played physical card
    codes so transient E2EE/WebSocket timing skew never double-subtracts a card.
    Never mutates ``data`` or any domain/storage structure.
    """
    base_rows, _base_total = build_card_counter(data)
    known_seen: set[int] = set()
    raw_hand = data.get("hand", ())
    if isinstance(raw_hand, (list, tuple, set, frozenset)):
        for code in raw_hand:
            if type(code) is int:
                try:
                    card_parts(code)
                    known_seen.add(code)
                except (CardCodecError, ValueError, TypeError):
                    pass
    raw_history = data.get("history", ())
    if isinstance(raw_history, (list, tuple)):
        for entry in raw_history:
            if not isinstance(entry, Mapping):
                continue
            if str(entry.get("kind", "")).strip().lower() != "play":
                continue
            played_cards = entry.get("cards", ())
            if isinstance(played_cards, (list, tuple)):
                for code in played_cards:
                    if type(code) is int:
                        try:
                            card_parts(code)
                            known_seen.add(code)
                        except (CardCodecError, ValueError, TypeError):
                            pass

    partner_unplayed: set[int] = set()
    for code in partner_cards:
        if type(code) is int and code not in known_seen:
            try:
                card_parts(code)
                partner_unplayed.add(code)
            except (CardCodecError, ValueError, TypeError):
                pass
    partner_by_rank = Counter(card_parts(code)[1] for code in partner_unplayed)

    projected: list[dict[str, Any]] = []
    for row in base_rows:
        rank = int(row["rank"])
        pub_rem = max(0, int(row["remaining"]))
        partner_cnt = min(pub_rem, int(partner_by_rank.get(rank, 0)))
        enemy_rem = max(0, pub_rem - partner_cnt)
        projected.append({
            **row,
            "partnerInHand": partner_cnt,
            "publicRemaining": pub_rem,
            "remaining": enemy_rem,
            "unseen": enemy_rem,
            "bombRisk": bool(rank < 14 and enemy_rem >= 4),
        })
    enemy_total = sum(int(row["remaining"]) for row in projected)
    return projected, max(0, enemy_total)


def build_hand_history(
    data: Mapping[str, Any], *, level: int, my_seat: int, limit: int = 24
) -> list[dict[str, Any]]:
    """Return bounded reverse-chronological public plays for the collapsible trick log."""
    raw_history = data.get("history", ())
    if not isinstance(raw_history, (list, tuple)):
        return []
    entries = [item for item in raw_history if isinstance(item, Mapping)][-max(1, int(limit)):]
    rows: list[dict[str, Any]] = []
    for item in reversed(entries):
        try:
            seat = int(item.get("player", -1))
        except (TypeError, ValueError):
            seat = -1
        kind = str(item.get("kind", "play"))
        trick = int(item.get("trick", 0) or 0)
        name = seat_name(seat, my_seat) if (my_seat in range(4) and seat in range(4)) else (
            f"座位 {seat}" if seat in range(4) else "—"
        )
        if kind == "pass":
            cards: list[dict[str, Any]] = []
            card_text = "过牌"
            kind_label = "过牌"
        else:
            ordered = public_play_display_order(item.get("cards", ()), level, item.get("combo_type"))
            cards = [display_card(code, level) for code in ordered]
            card_text = " ".join(str(card.get("rank", "?")) for card in cards) or "出牌"
            kind_label = kind_name(str(item.get("combo_type") or "play"))
        rows.append({
            "index": int(item.get("index", 0) or 0),
            "trick": trick + 1,
            "seat": seat,
            "name": name,
            "isSelf": bool(my_seat in range(4) and seat == my_seat),
            "kind": kind,
            "kindLabel": kind_label,
            "cards": cards,
            "cardText": card_text,
        })
    return rows


def build_lead_action_summary(
    data: Mapping[str, Any], *, level: int, my_seat: int
) -> str:
    """Build a concise one-line summary of the current trick lead / pressure state."""
    if not data:
        return ""
    if bool(data.get("free_lead", False)):
        return "自由领出"
    lead = data.get("lead_action")
    if not isinstance(lead, Mapping):
        return ""
    try:
        seat = int(lead.get("player", -1))
    except (TypeError, ValueError):
        seat = -1
    actor = seat_name(seat, my_seat) if (my_seat in range(4) and seat in range(4)) else (
        f"座位 {seat}" if seat in range(4) else ""
    )
    cards = [
        display_card(code, level)
        for code in public_play_display_order(lead.get("cards", ()), level, lead.get("combo_type"))
    ]
    faces = " ".join(str(c.get("rank", "?")) for c in cards[:6])
    if len(cards) > 6:
        faces += "…"
    combo = kind_name(str(lead.get("combo_type") or lead.get("kind") or ""))
    combo_prefix = f"{combo} " if combo and combo != "出牌" else ""
    if actor and faces:
        return f"当前压牌 · {actor} {combo_prefix}{faces}"
    if faces:
        return f"当前压牌 · {combo_prefix}{faces}"
    return ""


def display_claims(item: Mapping[str, Any], advice: Mapping[str, Any]) -> list[str]:
    """Format claims only for explicit legacy/FableDan rank semantics."""
    claims = item.get("claim", [])
    if not isinstance(claims, (list, tuple)):
        return []
    claim_kind = safe_text(item.get("claim_kind", ""), 64).strip().lower()
    provider = safe_text(advice.get("provider", ""), 64).strip().lower()
    model_version = safe_text(advice.get("model_version", ""), 64).strip().lower()
    metadata = advice.get("metadata")
    legacy_metadata = isinstance(metadata, Mapping) and bool(metadata.get("legacy"))
    if claim_kind == "fabledan_rank_index":
        return [display_rank(value) for value in claims]
    explicit_legacy = (
        not provider
        or (
            provider in {"fabledan", "builtin.fabledan"}
            and (model_version in {"", "legacy"} or legacy_metadata)
        )
    )
    if explicit_legacy:
        return [display_rank(value) for value in claims]
    return [safe_text(value, 24) for value in claims]


def format_advice_candidates(data: Mapping[str, Any], *, level: int) -> list[dict[str, Any]]:
    """Build QML-ready Top-5 advice candidates with wild-card claim text and relative score bars."""
    candidates: list[dict[str, Any]] = []
    numeric_scores: list[float] = []
    for item in data.get("candidates", [])[:5]:
        raw_kind = item.get("kind", "")
        is_pass = raw_kind == 0 or raw_kind == "0" or str(raw_kind).lower() in {"pass", "过牌"}
        kind_key = "pass" if is_pass else str(raw_kind)
        raw_codes = item.get("cards", ())
        codes = (
            list(raw_codes)
            if kind_key == "play"
            else public_play_display_order(raw_codes, level, kind_key)
        )
        cards = [display_card(code, level) for code in codes]
        card_codes = [int(code) for code in codes if isinstance(code, int) and not isinstance(code, bool)]
        kind = kind_name(kind_key)
        claims = display_claims(item, data)
        claim_text = ("配牌作 " + " / ".join(claims)) if claims else ""
        score = item.get("score")
        if type(score) not in (int, float) or not math.isfinite(float(score)):
            score = None
        else:
            numeric_scores.append(float(score))
        score_kind = safe_text(item.get("score_kind", data.get("score_kind", "")), 80)
        score_label = (
            "策略/路径分数（非胜率）"
            if any(token in score_kind.lower() for token in ("policy", "path", "marvel", "logit"))
            else "模型分数（非胜率）"
        )
        candidates.append({
            "cards": cards,
            "cardCodes": card_codes,
            "kind": kind,
            "pass": is_pass,
            "claim": claims,
            "claimText": claim_text,
            "score": score,
            "scoreKind": score_kind,
            "scoreLabel": score_label,
            "scoreRatio": 0.0,
        })

    # Compute intra-turn relative preference width (strictly a visual bar comparing
    # candidates within the same turn, never a calibrated win probability).
    if numeric_scores:
        hi = max(numeric_scores)
        lo = min(numeric_scores)
        span = hi - lo
        for cand in candidates:
            val = cand["score"]
            if val is None:
                cand["scoreRatio"] = 0.0
            elif span <= 1e-6:
                cand["scoreRatio"] = 1.0
            else:
                cand["scoreRatio"] = round(0.22 + 0.78 * ((float(val) - lo) / span), 3)
    return candidates


__all__ = [
    "DEVICE_REASON_LABELS",
    "build_card_counter",
    "project_card_counter_excluding_partner",
    "build_hand_history",
    "build_lead_action_summary",
    "build_table_rows",
    "device_summary",
    "display_claims",
    "display_rank",
    "format_advice_candidates",
    "localize_certificate_summary",
    "localize_error",
    "project_model_metadata",
]
