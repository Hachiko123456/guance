"""Chinese diagnostics for a single hand case, shared by the GUI and ZIP export."""

from __future__ import annotations

import re
from collections import Counter

from guance.application.hand_review import printed_face
from guance.domain.cards import CardCodecError

_EMPTY = {
    "headline": "这个回合缺少可定位的核对记录。",
    "recommendation": "当时采用的候选或目标牌未记录。",
    "selection": "缺少可核对的手牌画面，无法确认实际抬起了哪些牌。",
    "finding": "现有证据不足以判断选牌是否符合建议。",
    "basis": "未找到对应时刻的记录。",
}
_SUITS = {"C": "梅花", "S": "黑桃", "H": "红桃", "D": "方块"}
_NAMES = {rank + suit: name + rank for suit, name in _SUITS.items()
          for rank in ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")}
_NAMES.update(BJ="小王", RJ="大王")
_TURN = ("session_id", "game_id", "state_version")
_VISUAL = ("vision", "display")
_STABLE = ("ready", "pass", "match", "mismatch")
_MODEL = ("submitted", "deferred", "model_ready", "model_error")
_END = ("turn_changed", "game_changed", "session_changed", "closed")
_EVIDENCE_ERRORS = {
    "unverified_hand": "手牌与当前回合尚未核实",
    "target_mismatch": "记录的目标牌与模型候选不同",
    "target_slots_mismatch": "目标牌位与候选牌面不符",
    "selection_geometry_mismatch": "选中位置与画面中的牌角高度不符",
    "invalid_slots": "记录的牌位超出手牌范围",
    "invalid_candidate": "候选序号无法核实",
}
_FAULTS = {
    "model_timeout": "model_error", "model_error": "model_error", "long_wait": "vision",
    "selection_mismatch": "vision", "display_mismatch": "display",
    "vision_error": "vision", "capture_error": "vision", "worker_exited": "runtime",
}
_REASONS = {
    "hand_obscured": "手牌被遮挡", "uncertain_corner": "部分牌角不清晰",
    "unstable_layout": "牌位尚未稳定", "hand_changed": "窗口手牌与当前局面不符",
    "resizing": "窗口尺寸改变，正在重新定位", "confirming_hand": "正在复核手牌位置",
    "inconsistent_hand": "识别到的手牌数量异常", "target_unavailable": "手牌中缺少候选牌",
    "waiting_table": "等待清晰的牌桌画面", "waiting_hand": "等待完整的本人手牌",
    "frame_stale": "画面已超时", "waiting_frame": "等待新的窗口画面",
    "waiting_window": "等待游戏窗口", "ambiguous_window": "检测到多个游戏窗口",
    "unavailable_window": "游戏窗口暂时不可见", "capture_error": "窗口取帧失败",
    "vision_error": "手牌识别出错", "protocol_hand": "界面正在显示协议手牌",
    "waiting_context": "正在等待本回合的建议", "waiting_advice": "正在等待本回合的建议",
    "model_pending": "模型仍在计算", "waiting_model": "正在等待模型",
    "model_loading": "正在加载模型", "model_unavailable": "模型不可用",
    "MODEL_UNAVAILABLE": "模型不可用", "MODEL_NOT_LOADED": "模型尚未加载",
    "no_candidate": "没有可用候选", "no_candidates": "没有可用候选",
    "timeout": "模型计算超时", "model_timeout": "模型计算超时", "MODEL_TIMEOUT": "模型计算超时",
    "MODEL_WORKER_EXITED": "模型工作进程已退出", "worker_exited": "模型工作进程已退出",
    "MODEL_INFERENCE_FAILED": "模型计算失败", "MODEL_OUTPUT_INVALID": "模型结果未通过校验",
    "MODEL_INPUT_AMBIGUOUS": "公开出牌的牌型存在歧义",
    "MODEL_INPUT_INVALID": "模型输入未通过校验", "MODEL_LOAD_FAILED": "模型加载失败",
    "MODEL_OUTPUT_NOT_BEATING": "推荐出牌无法压过桌面牌型",
    "MODEL_INPUT_UNSUPPORTED": "公开局面输入不完整或不受支持",
    "invalid_advice": "模型结果未通过校验", "invalid_context": "建议与当前回合不符",
    "insufficient_public_evidence": "公开证据不足", "insufficient_evidence": "证据不足",
    "LIVE_DECLARATION_AMBIGUOUS": "公开出牌的牌型存在歧义",
    "LIVE_PLAY_DOES_NOT_BEAT": "公开出牌与已确认的压牌关系冲突",
    "history_incomplete": "公开行动记录不完整",
    "turn_changed": "回合已切换", "game_changed": "牌局已切换",
    "session_changed": "采集会话已切换", "state_changed": "局面已更新",
    "closed": "手牌预览已关闭", "paused": "手牌预览已暂停", "waiting_turn": "等待本人回合",
}


def _mapping(value):
    return value if type(value) is dict else {}


def _string(value):
    return value if type(value) is str and len(value) <= 128 else ""


def _number(value, low=0, high=2**63 - 1):
    return type(value) is int and low <= value <= high


def _compatible(left, right, keys):
    for key in keys:
        if key not in left or key not in right:
            continue
        a, b = left[key], right[key]
        if key == "state_version":
            if not _number(a) or not _number(b) or a != b:
                return False
        elif not (type(a) is str and type(b) is str and len(a) <= 128 and a == b):
            return False
    return True


def _same_request(left, right):
    return (bool(_string(left.get("request_id"))) and left["request_id"] == right.get("request_id")
            and _compatible(left, right, _TURN))


def _faces(values, *, codes=False):
    if type(values) not in (list, tuple) or len(values) > 27:
        return None
    faces = []
    for value in values:
        if codes:
            if not _number(value, 0, 333):
                return None
            try:
                face = printed_face(value)
            except CardCodecError:
                return None
        else:
            face = _string(value)
            if face.endswith("H*"):
                face = face[:-1]
            if face not in _NAMES:
                return None
        faces.append(face)
    if any(n > 2 for n in Counter(faces).values()) or codes and len(set(values)) != len(values):
        return None
    return tuple(faces)


def _slots(row, field, hand):
    slots = row.get(field)
    if (not hand or type(slots) not in (list, tuple) or len(slots) > len(hand)
            or not all(_number(i, 1, len(hand)) for i in slots) or len(set(slots)) != len(slots)):
        return None
    return tuple(sorted(slots))


def _cards(faces):
    return "、".join(f"{n}张{_NAMES[f]}" for f, n in Counter(faces).items())


def _positions(slots):
    return "左起第" + "、".join(map(str, slots)) + "张"


def _rank(row):
    index = row.get("candidate_index")
    rank = row.get("candidate_rank")
    if index is not None:
        if not _number(index, 0, 4) or "candidate_rank" in row and rank != index + 1:
            return None
        rank = index + 1 if "candidate_rank" not in row else rank
    count = row.get("candidate_count", 5)
    return rank if _number(count, 1, 5) and _number(rank, 1, count) else None


def _timeline(events, manifest):
    if type(events) not in (list, tuple) or len(events) > 256:
        return []
    if any(type(row) is not dict or not _compatible(row, manifest, _TURN) for row in events):
        return []
    if not any("seq" in row or "last_seq" in row for row in events):
        return list(events)
    if not all(_number(row.get("seq")) and _number(row.get("last_seq", row["seq"]), row["seq"])
               for row in events):
        return []
    rows = sorted(events, key=lambda row: row["seq"])
    if any(a.get("last_seq", a["seq"]) >= b["seq"] for a, b in zip(rows, rows[1:])):
        return []
    return rows


def _record_index(rows, seq):
    if _number(seq):
        for i, row in enumerate(rows):
            if _number(row.get("seq")) and row["seq"] <= seq <= row.get("last_seq", row["seq"]):
                return i
    return None


def _focus(rows, manifest, triggers):
    for i in reversed(range(len(rows))):
        mark = rows[i]
        if mark.get("kind") != "mark":
            continue
        incident = next((t for t in triggers if t.get("cause") == "mark"
                         and t.get("seq") == mark.get("seq")
                         and _compatible(t, mark, ("request_id",))), {})
        j = _record_index(rows[:i], mark.get("related_seq"))
        if j is not None:
            row = rows[j]
            if (_compatible(mark, row, _TURN)
                    and (not _string(row.get("request_id")) or not _string(mark.get("request_id"))
                         or _same_request(mark, row))):
                return j, "标记时", incident
        return None, "标记时", incident
    if manifest.get("marked") is True:
        return None, "标记时", {}
    for incident in sorted(triggers, key=lambda t: t["seq"], reverse=True):
        kind = _FAULTS.get(_string(incident.get("cause")))
        j = _record_index(rows, incident["seq"])
        if (kind and j is not None and rows[j].get("kind") == kind
                and _compatible(incident, rows[j], ("request_id",))):
            return j, "异常留证时", incident
    # A final clear records the end of the turn. Describe the last reviewable
    # observation and report the subsequent clear separately.
    ended = False
    for i in reversed(range(len(rows))):
        row = rows[i]
        kind, reason = row.get("kind"), row.get("reason")
        if kind == "cleared" and reason in _END:
            ended = True
            continue
        if ended and reason in ("waiting_turn", "waiting_advice", "context_cleared", "paused"):
            continue
        if kind in (*_VISUAL, *_MODEL, "cleared"):
            return i, "清框前" if ended else "最近一次记录中", {}
    return (len(rows) - 1 if rows else None), "最近一次记录中", {}


def _usable(row):
    return not row.get("evidence_error") and row.get("hand_verified", True) is True


def _paired_frame(rows, index):
    """Join only adjacent visual states from the same candidate and frame."""
    row = rows[index]
    for prev in reversed(rows[:index]):
        if prev.get("kind") == "mark":
            continue
        frame = row.get("last_frame_seq", row.get("frame_seq"))
        first = prev.get("frame_seq")
        last = prev.get("last_frame_seq", first)
        status = row.get("status")
        if (prev.get("kind") in _VISUAL and prev["kind"] != row["kind"] and _usable(prev)
                and _same_request(row, prev) and _rank(row) is not None and _rank(row) == _rank(prev)
                and _number(row.get("epoch", 0)) and row.get("epoch") == prev.get("epoch")
                and prev.get("status") == status and _usable(row)
                and (status != "waiting" or row.get("reason") == prev.get("reason"))
                and _faces(row.get("target_faces")) == _faces(prev.get("target_faces"))
                and _number(frame) and _number(first) and _number(last, first)
                and first <= frame <= last):
            return prev
        break
    return {}


def _choice(choices, rank):
    if type(choices) not in (list, tuple) or not 1 <= rank <= len(choices) <= 5:
        return None
    choice = _mapping(choices[rank - 1])
    if not _number(choice.get("rank", rank), rank, rank):
        return None
    cards = _faces(choice.get("cards"), codes=True)
    kind = _string(choice.get("kind"))
    is_pass = kind in ("pass", "PASS", "不出", "过牌")
    if not is_pass and kind not in (
        "single", "pair", "triple", "full", "straight", "serial_pair", "serial_triple", "bomb",
        "sflush", "rocket", "play", "Single", "Pair", "Triple", "TriplePlus", "Straight",
        "StraightPair", "StraightTriple", "Bomb", "StraightFlush", "FourKings",
        "单张", "对子", "三张", "三带二", "顺子", "三连对", "钢板", "炸弹", "同花顺", "四王炸", "出牌",
    ):
        return None
    return cards if cards is not None and is_pass == (not cards) else None


def _candidate(rows, index, source, rank):
    row = rows[index]
    for prev in reversed(rows[:index + 1]):
        kind = prev.get("kind")
        if kind == "model_ready":
            if not _same_request(prev, row) and prev is not row:
                return None
            choices = prev.get("candidates")
            break
        if kind in (*_MODEL, "turn", "cleared"):
            return None
    else:
        choices = None
    if choices is None:
        result = _mapping(source.get("result"))
        if result.get("status") != "ready" or not _same_request(row, result):
            return None
        choices = result.get("candidates")
    return _choice(choices, rank)


def _target(row, model):
    status = row.get("status")
    faces = _faces(row.get("target_faces"))
    if "target_faces" in row and faces is None:
        return None
    if status == "pass" and not faces and not row.get("target_slots"):
        faces = ()
    elif not faces:
        # An empty target by itself never identifies a suggested pass.
        return None
    if model is not None and Counter(model) != Counter(faces):
        return None
    return faces if status != "pass" or not faces else None


def _compare(target, selected):
    missing = Counter(target) - Counter(selected)
    extra = Counter(selected) - Counter(target)
    if not missing and not extra:
        return ("实选与建议一致", "选中手牌的牌面和张数与建议一致。" if target
                else "建议过牌，画面中没有抬起手牌，选牌状态一致。")
    details = []
    if missing:
        details.append("少选" + _cards(missing.elements()))
    if extra:
        details.append("多选" + _cards(extra.elements()))
    wrong_suit = any(a not in ("BJ", "RJ") and a[:-1] == b[:-1] and a[-1] != b[-1]
                     for a in missing for b in extra)
    return "实选与建议不一致", "，".join(details) + "。" + ("有同点数的牌选错了花色。" if wrong_suit else "")


def _visual(summary, rows, index, source):
    row = rows[index]
    rank = _rank(row)
    no_target = (row.get("candidate_index") == -1 and row.get("candidate_count") == 0
                 and not row.get("target_faces") and row.get("status") != "pass")
    if not _usable(row) or (not no_target and rank is None and any(
            field in row for field in ("candidate_index", "candidate_rank", "candidate_count"))):
        reason = _EVIDENCE_ERRORS.get(_string(row.get("evidence_error")), "这条核对记录未通过校验")
        summary["finding"] = reason + "，无法判断实选与建议是否一致。"
        return "手牌核对记录不完整"
    paired = _paired_frame(rows, index)
    vision, display = (row, paired) if row["kind"] == "vision" else (paired, row)
    hidden = display.get("visible", True) is not True or display.get("published", True) is not True
    if hidden:
        display = {}
    model = _candidate(rows, index, source, rank) if rank else None
    target = _target(row, model)
    hand = _faces(row.get("faces"))
    view = _mapping(source.get("view"))
    if "hand" in view:
        own = _faces(view["hand"], codes=True)
        if (not own or not hand or Counter(own) != Counter(hand) or not _compatible(view, row, _TURN)
                or ("my_seat" in view and "current_seat" in view and view["my_seat"] != view["current_seat"])):
            summary["finding"] = "手牌与本回合的本人手牌记录无法核对。"
            return "手牌证据不足"
    selected = _slots(vision, "selected_slots", hand) if vision.get("status") in _STABLE else None
    if selected is not None and _faces(vision.get("faces")) != hand:
        selected = None
    framed = _slots(display, "target_slots", hand)
    shown = _slots(display, "selected_slots", hand)
    if target is not None:
        prefix = f"第{rank}个候选" if rank else "当时的候选"
        summary["recommendation"] = prefix + ("建议出" + _cards(target) if target else "建议过牌") + "。"
        if framed and Counter(hand[i - 1] for i in framed) == Counter(target):
            summary["recommendation"] += "界面目标在" + _positions(framed) + "。"
    elif no_target:
        summary["recommendation"] = "当时没有可核对的推荐目标。"
    if hidden:
        summary["recommendation"] += "此时界面没有发布可见的牌框。"
    if selected is not None:
        faces = tuple(hand[i - 1] for i in selected)
        if selected:
            position = _positions(selected)
            if len(selected) == 1 and hand.count(faces[0]) == 2:
                side = "左" if hand.index(faces[0]) == selected[0] - 1 else "右"
                position += f"，两张同面牌中靠{side}的一张"
            summary["selection"] = "画面中抬起了" + _cards(faces) + "（" + position + "）。"
        else:
            summary["selection"] = "画面中没有抬起手牌，实际选中0张。"
    elif shown is not None:
        summary["selection"] = ("界面标出已选" + _cards(hand[i - 1] for i in shown)
                                + "（" + _positions(shown) + "）" if shown else "界面未标出已选牌")
        summary["selection"] += "，缺少同帧识别，无法确认实际抬起的牌。"
    title = "选牌证据不足"
    if target is not None and selected is not None:
        title, summary["finding"] = _compare(target, faces)
    if (display.get("display_selection_differs_from_frame") is True
            or shown is not None and selected is not None and shown != selected):
        title = "界面标记与画面不一致"
        summary["finding"] += "界面标出的已选位置与画面抬起位置不同。"
    elif target and framed and selected and framed != selected:
        if Counter(hand[i - 1] for i in framed) == Counter(target) == Counter(faces):
            summary["finding"] += "界面目标和实选位于同面牌的不同位置。"
    return title


def _stage(summary, rows, index, source):
    row = rows[index]
    kind, status = row.get("kind"), row.get("status")
    reason = _string(row.get("reason")) or _string(status)
    if kind in _VISUAL and status in _STABLE:
        return _visual(summary, rows, index, source)
    if kind == "cleared":
        summary["recommendation"] = "当时的界面目标已清除。"
    if kind in (*_VISUAL, "cleared") and reason in ("waiting_advice", "waiting_context"):
        # The presenter emits a generic wait after model failures and deferrals.
        # Only an uninterrupted decision for this turn can explain that wait.
        for prev in reversed(rows[:index]):
            if prev.get("kind") in (*_MODEL, "turn"):
                if (prev.get("kind") in ("deferred", "model_error") and _compatible(row, prev, _TURN)
                        and (not row.get("request_id") or _same_request(row, prev))):
                    kind, reason = prev["kind"], _string(prev.get("reason"))
                break
            if prev.get("kind") == "cleared" and prev.get("reason") not in ("waiting_advice", "waiting_context"):
                break
            if prev.get("kind") in _VISUAL and prev.get("status") in _STABLE:
                break
    detail = _REASONS.get(reason)
    if kind in ("deferred", "model_error"):
        title = "模型暂缓给出建议" if kind == "deferred" else "模型未能给出建议"
        summary["recommendation"] = title + "，当时没有可用的推荐目标。"
        summary["finding"] = (detail or ("已记录暂缓，具体原因未记录" if kind == "deferred"
                                          else "模型出错，具体原因未记录")) + "。"
        return title + ("，" + detail if detail else "")
    rank = 1 if kind == "model_ready" else _rank(row)
    if rank and (kind == "model_ready" or kind in _VISUAL and _usable(row)):
        candidate = _candidate(rows, index, source, rank)
        if candidate is not None:
            summary["recommendation"] = (f"模型第{rank}个候选建议" +
                                         ("出" + _cards(candidate) if candidate else "过牌") + "。")
    if kind == "model_ready":
        summary["finding"] = "模型结果已返回，缺少此时的选牌核对。"
        return "模型已返回候选"
    if kind == "submitted":
        summary["finding"] = "模型请求已提交，此时尚未记录计算结果。"
        return "正在等待模型结果"
    if kind == "runtime" and detail:
        summary["finding"] = detail + "，缺少此时的选牌核对。"
        return detail
    if kind in _VISUAL and status == "waiting":
        if summary["recommendation"] == _EMPTY["recommendation"]:
            summary["recommendation"] = "当时没有可核对的界面目标牌。"
        else:
            summary["recommendation"] += "此时尚无可核对的目标牌位。"
        summary["finding"] = (detail or "手牌核对正在等待，具体原因未记录") + "，无法确认实选。"
        return detail or "手牌核对正在等待"
    if kind == "cleared":
        summary["finding"] = (detail or "已记录清框，具体原因未记录") + "。"
        return "界面已清除目标牌框"
    return "缺少可核对的手牌记录"


def _coverage(manifest, incident):
    # Only report images retained by this archive. A mark can reference an
    # earlier camera frame, so a trigger-role image is not a post-trigger frame.
    refs, inventory = incident.get("frames"), manifest.get("frames")
    if (type(refs) is not list or len(refs) > 13
            or type(inventory) is not list or len(inventory) > 6):
        return "触发前后的关键帧覆盖未确认。"
    present = {_string(_mapping(f).get("sha256")) for f in inventory}
    ns = incident.get("monotonic_ns")
    if not _number(ns):
        return "触发前后的关键帧时间未确认。"
    spans = {"before": [], "after": []}
    at_trigger = False
    for ref in refs:
        ref = _mapping(ref)
        sha, role, when = _string(ref.get("sha256")), _string(ref.get("role")), ref.get("monotonic_ns")
        if (not re.fullmatch("[0-9a-f]{64}", sha) or sha not in present or not _number(when)
                or role not in ("before", "after", "trigger")):
            return "触发前后的关键帧覆盖未确认。"
        if role == "trigger":
            if when > ns:
                return "触发帧的记录时间不一致。"
            if when == ns:
                at_trigger = True
                continue
            role = "before"
        delta = ns - when if role == "before" else when - ns
        if not 0 <= delta <= (15 if role == "before" else 5) * 1_000_000_000:
            return "触发前后的关键帧时间不一致。"
        spans[role].append((when, sha))
    segments = []
    for side, label in (("before", "触发前"), ("after", "触发后")):
        frames = set(spans[side])
        if frames:
            ms = max(abs(ns - when) for when, _ in frames) // 1_000_000
            seconds = f"{ms // 1000}.{ms % 1000:03d}".rstrip("0").rstrip(".")
            segments.append(f"{label}保留{len(frames)}张关键帧，最远相隔{seconds}秒")
        else:
            segments.append(f"{label}缺少关键帧")
    if at_trigger:
        segments.append("保留了触发当时的关键帧")
    end = incident.get("end")
    if end in (*_END, "request_changed", "window_changed", "interrupted", "archive_end",
               "scope_limit", "context_cleared", "state_changed", "stopped", "capture_stopped",
               "paused", "other_turn"):
        segments.append("留证提前结束")
    elif end == "collecting":
        segments.append("留证仍在进行")
    return "，".join(segments) + "。"


def summarize_case(manifest, source, events) -> dict[str, str]:
    """Describe the latest explicit mark, or the last reviewable event in an unmarked case."""
    manifest, source = _mapping(manifest), _mapping(source)
    rows = _timeline(events, manifest)
    window = _mapping(manifest.get("capture_window")) if manifest.get("schema_version") != 1 else {}
    raw = window.get("triggers")
    triggers = []
    if _number(window.get("version"), 1, 1) and type(raw) is list and len(raw) <= 16:
        triggers = [t for t in raw if type(t) is dict and _number(t.get("seq"))]
    index, moment, incident = _focus(rows, manifest, triggers)
    summary = dict(_EMPTY)
    basis = []
    if index is not None:
        row = rows[index]
        summary["headline"] = moment + "，" + _stage(summary, rows, index, source) + "。"
        stage = {"vision": "手牌识别记录", "display": "界面显示记录", "cleared": "界面清框记录",
                 "mark": "标记记录", "turn": "回合记录"}.get(_string(row.get("kind")), "回合事件")
        prefix = {"标记时": "人工标记关联到", "异常留证时": "异常留证关联到",
                  "清框前": "依据清框前的", "最近一次记录中": "依据最近的"}
        basis.append(prefix[moment] + stage + "。")
        if row.get("kind") in _VISUAL:
            if _paired_frame(rows, index):
                basis.append("同帧保留了识别和界面显示记录。")
            elif row["kind"] == "vision":
                basis.append("该帧缺少对应的界面显示记录。")
            else:
                basis.append("该候选缺少可配对的同帧识别记录。")
        rank = _rank(row)
        for later in rows[index + 1:]:
            if not _same_request(row, later) or later.get("kind") in (*_MODEL, "turn", "cleared"):
                break
            next_rank = _rank(later)
            if rank and next_rank and rank != next_rank and later.get("kind") in _VISUAL:
                basis.append(f"随后切换到第{next_rank}个候选。")
                break
        for later in rows[index + 1:]:
            if (later.get("kind") == "cleared" and later.get("reason") in _END
                    and _compatible(later, row, _TURN)):
                basis.append("此后" + _REASONS[later["reason"]] + "，旧牌框已清除。")
                break
    elif moment == "标记时":
        summary["headline"] = "本回合已标记，关联时刻的记录缺失。"
        basis.append("标记缺少可定位的关联事件。")
    else:
        basis.append(_EMPTY["basis"])
        result = _mapping(source.get("result"))
        if result.get("status") == "ready" and _compatible(result, manifest, (*_TURN, "request_id")):
            first = _choice(result.get("candidates"), 1)
            if first is not None:
                summary["recommendation"] = ("保存的模型首选建议" + ("出" + _cards(first) if first else "过牌")
                                             + "。当时实际采用的候选未确认。")
    if incident:
        basis.append(_coverage(manifest, incident))
    elif window and moment in ("标记时", "异常留证时"):
        basis.append("缺少与此时刻关联的留证时间窗。")
    recovery = _mapping(manifest.get("recovery"))
    if recovery.get("status") in ("verified_prefix", "checkpoint_fallback"):
        basis.append("进程中断后已恢复部分记录。")
        if recovery.get("tail_discarded") is True:
            basis.append("损坏的尾部记录已舍弃。")
    origin = _mapping(source.get("declared_facts")).get("history_origin")
    if origin == "synthetic_normal_entry":
        basis.append("模型使用的公开局面来自合成回放。")
    elif origin == "live_capture":
        basis.append("公开局面来自现场采集记录。")
    else:
        basis.append("公开局面的来源未确认。")
    omitted = _mapping(manifest.get("omissions"))
    if "timeline" in omitted:
        basis.append("回合时间线不完整。")
    if "crops" in omitted:
        basis.append("缺少可复看的手牌局部图。")
    summary["basis"] = "".join(basis)
    return summary


def summary_text(summary) -> str:
    """Render the five lines produced by summarize_case for a UTF-8 text member."""
    summary = _mapping(summary)
    lines = []
    for key, fallback in _EMPTY.items():
        value = summary.get(key)
        lines.append(value if type(value) is str and 0 < len(value) <= 2048 else fallback)
    return "\n".join(lines) + "\n"
