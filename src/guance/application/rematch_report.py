"""Human-readable part of the existing support ZIP for continuous games."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


_EVENTS = {
    "room_verified": "已读到完整场次条款", "armed": "用户已开启", "deal": "收到发牌",
    "game_bound": "已核对本局场次", "settlement": "收到本局结算", "await_button": "等待核验按钮",
    "reserved": "已登记一次续局意图", "sent": "已向窗口发送一次点击", "await_deal": "等待新发牌",
    "not_sent": "最终核验未发送", "uncertain": "输入结果待核实",
    "deal_unattributed": "同场新局已开始，已确认预留名额", "deal_manual": "观察到手动续入新局",
    "limit": "已达到目标局数", "manual_stop": "用户已停止", "deadline": "已到截止时间",
    "recovered": "已读回上次未决记录", "capture_stopped": "采集已停止",
    "confirmed_stopped": "停止后收到已提交请求对应的发牌", "deal_timeout": "等待新发牌超时",
}


def append_summary(path: Path, state: dict, capture=None) -> None:
    last = state.get("last_venue")
    if last:
        terms = (f"上次确认的场次为{last['name']}，底分 {last['base_score']}，门票 {last['ticket']} 豆，"
                 f"单局输赢封顶 {last['cap']} 豆。")
    elif state.get("room"):
        terms = (f"当前画面显示{state['room']}，底分 {state['base_score']}，门票 {state['ticket']} 豆，"
                 f"单局输赢封顶 {state['cap']} 豆。")
    else:
        terms = "当前没有已核验的场次条款"
    mode = "持续到我停止" if state.get("limit") is None else f"再续 {state['limit']} 局"
    lines = ["掼策 · 连续对局", "", str(state["message"]), terms,
             f"本次已确认 {state['confirmed']} 局，待确认 {state['reserved']} 局。",
             f"更早计划中待人工核对 {state.get('prior_reserved', 0)} 局。"]
    events = state.get("events", [])
    if state.get("enabled") or state.get("confirmed") or state.get("reserved") or state.get("limit") is not None:
        lines.append(f"本次设置为「{mode}」。")
    if events:
        lines.extend(["", "最近的状态变化"])
    for event in events:
        label = _EVENTS.get(event["kind"], event["kind"])
        game = f" · 局标识 {event['game']}" if event.get("game") else ""
        reason = f" · {event['reason']}" if event.get("reason") else ""
        lines.append(f"{event['seq']}. {label}{game}{reason}")
    with ZipFile(path, "a", ZIP_DEFLATED) as archive:
        if capture is not None:
            timestamp, outcome, png = capture
            lines.extend(["", f"最近一次按钮局部取自 {timestamp}，{_EVENTS[outcome]}。"])
            archive.writestr("续局按钮.png", png)
        archive.writestr("续局摘要.txt", "\n".join(lines) + "\n")
