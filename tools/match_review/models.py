"""Core constants, fixed D01-D15 taxonomy, privacy firewall, and atomic I/O helpers."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

TOOL_VERSION = "1.0.0"
SCHEMA_VERSION = 1
RULES_VERSION = "danks.gd-rules.c618f537.v1"
TAXONOMY_VERSION = "danks-review-taxonomy-v2.0"
MATERIAL_VERSION = "match-review-material-v1"

FORBIDDEN_EXPORT_KEYS = frozenset({
    "remaining_hands",
    "opponent_hands",
    "hidden_hands",
    "private_hands",
    "partner_hand",
    "partner_cards",
    "eval_obs",
    "partner_eval_obs",
    "nicknames",
    "player_names",
    "openid",
    "unionid",
    "cookie",
    "cookies",
    "authorization",
    "private_key",
    "ca_key",
})

QUADRANTS: dict[str, str] = {
    "Q1_FIRST_RACE": "争头游阶段（无人走完，双方争夺头游）",
    "Q2_DOUBLE_UP": "冲双上阶段（队友已头游，本家争二游锁 +4）",
    "Q3_PREVENT_DOUBLE_DOWN": "防双下阶段（对手已头游，本家保二/保三防 -4）",
    "Q4_ENDGAME_3P_1V1": "残局精准算杀阶段（场上仅剩 1 名未走对手）",
}


@dataclass(frozen=True)
class DimensionSpec:
    code: str
    name: str
    opportunity: str
    l1_hard_flags: str
    l2_llm_focus: str


DIMENSIONS: dict[str, DimensionSpec] = {
    "D01": DimensionSpec(
        "D01",
        "起手计划与牌力分层",
        "每局首次本家行动及首次自由领出",
        "初始最少手数 H_min、炸弹/配牌/控牌数、opening_strength 分桶、非常规/进还贡隔离",
        "开局路线是否匹配牌力强弱（抢权冲刺 vs 清散配合），禁止把烂牌直接归因策略差",
    ),
    "D02": DimensionSpec(
        "D02",
        "自由领出与牌型封锁",
        "每次本家自由领出",
        "向报1/2/3/4/5对手送同张数牌、领出后 H_min 恶化、领出牌型与大小",
        "牌型选择、清散顺序、保权、主动送队友与针对报少对手的封锁",
    ),
    "D03": DimensionSpec(
        "D03",
        "跟牌、让权与座次博弈",
        "每次本家非领出（按无解/仅普通/仅炸/皆可拆分）",
        "有普通接法却过牌、过大代价接小牌、高控牌压低牌",
        "卡下家/顶上家、让权后是否可回收、最后拦截者责任",
    ),
    "D04": DimensionSpec(
        "D04",
        "炸弹时机与火力管理",
        "每次有可用炸弹决策及每次实际用炸",
        "用炸后重夺领出权/被反炸、败局烂炸残留、按 Q1/Q2/Q3 分层",
        "早炸浪费、晚炸失机、无意义以大换小、连续互炸、留炸保二/冲双上",
    ),
    "D05": DimensionSpec(
        "D05",
        "拆炸与强牌型破坏",
        "出牌前持有天然4+炸/同花顺/四王或潜在配炸且本手消耗其组成牌",
        "拆天然四炸/五+炸（区分是否保留四炸）、拆四王、拆天然同花顺、消耗配牌潜在炸",
        "比较保留方案与实打的 H_min 及控制权交换，区分被迫保命拆与无故拆炸",
    ),
    "D06": DimensionSpec(
        "D06",
        "逢人配价值利用（分档）",
        "持红桃级牌且存在可用/保留路线",
        "用配分档 T1(高值:同花顺/高炸/一手走完) / T2(中值:顺/连对/钢板/三带二) / T3(低值:小对/裸单/残局烂配)、双配未协同",
        "是否错失更高价值配牌组合、裸出配牌、双配分散浪费或烂在手里",
    ),
    "D07": DimensionSpec(
        "D07",
        "级牌与大小王控权",
        "每次打出大小王或非红桃级牌",
        "拆对王、早中局低威胁下交大王/主级牌单张",
        "顶层控权资源管理，是否过早失权导致残局无回手能力",
    ),
    "D08": DimensionSpec(
        "D08",
        "防跑与残局拦截",
        "压桌为未走对手且处于争头游/冲双上/防双下关键态",
        "按对手出后 1/2/3/4/5/6/7+ 张分层 × (有炸过牌/有普通过牌) × 对手下轮直接走完/事后可阻断",
        "对手少牌有炸放跑、普通牌挡不住尾牌、漏判另一家短牌威胁",
    ),
    "D09": DimensionSpec(
        "D09",
        "团队配合与接风",
        "队友压桌、队友报少(<=5)、接风或我方有喂牌机会",
        "压队友领先牌、队友<=5时未配合、标注 partner_obs(明/盲/未知)",
        "该让不让、合理压队友抢权/走完、主动喂队友、接风权利用（盲队友仅作条件判断）",
    ),
    "D10": DimensionSpec(
        "D10",
        "冲刺收尾与必胜算杀",
        "本家可1手走完或进入残局收尾阶段",
        "可一手走完却未走、残局步数次优、双上/保二阶段分离",
        "残局出牌顺序错置、可稳双上却贪牌、头游已定后按争名次标准独立评价",
    ),
    "D11": DimensionSpec(
        "D11",
        "公开信息与记牌推演",
        "场上出现关键断张/大王出完/级牌出完等强公开信息节点",
        "大王耗尽标记、主级牌耗尽标记、对手连续过同牌型线索",
        "是否忽视两副牌守恒与明确过牌语境（区分必然、可能与猜测）",
    ),
    "D12": DimensionSpec(
        "D12",
        "系统执行与运行异常",
        "全部本家回合（独立于策略失误）",
        "无建议、建议暂缓/出错、实打偏离Top1、托管 is_hosted、Blade超时熔断、双开同步未对齐",
        "严格隔离技术与执行异常，禁止把执行/托管问题归咎于模型策略",
    ),
    "D13": DimensionSpec(
        "D13",
        "加倍决策独立审计",
        "每个已结算局的开局加倍记录",
        "double_mode、double_decision、opening_strength、my_double_mult、加倍净豆与封顶",
        "将加倍失误（弱牌加倍/强牌漏加倍）与出牌质量彻底拆账",
    ),
    "D14": DimensionSpec(
        "D14",
        "结果归因与收益拆解",
        "全部已结算局",
        "胜率、6种名次分布、DanKS 4:2:1 效用、房间级差、净豆",
        "区分牌运起伏与本家可控损益；三种收益口径严禁互代",
    ),
    "D15": DimensionSpec(
        "D15",
        "开放发现池",
        "D01-D14 之外的新战术模式",
        "需附清晰定义 + 正例 + 反例/边界条件，跨独立局复现后才升级固定维度",
        "捕获新策略版本产生的新盲区或反常行为模式",
    ),
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_obj(value: Any) -> str:
    return sha256_text(canonical_json(value))


def assert_no_forbidden_keys(obj: Any, *, context: str = "payload", _depth: int = 0) -> None:
    """Recursively verify that no private/forbidden key enters review artifacts or upload packs."""
    if _depth > 12:
        raise ValueError(f"{context}: nesting too deep")
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            kl = str(k).strip().lower()
            if kl in FORBIDDEN_EXPORT_KEYS:
                raise ValueError(f"{context}: forbidden private key {k!r}")
            assert_no_forbidden_keys(v, context=context, _depth=_depth + 1)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            assert_no_forbidden_keys(item, context=context, _depth=_depth + 1)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(text.encode("utf-8"))
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: Any, *, indent: int | None = 2) -> None:
    assert_no_forbidden_keys(payload, context=str(path.name))
    if indent is None:
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
    else:
        raw = json.dumps(payload, ensure_ascii=False, indent=indent, allow_nan=False) + "\n"
    atomic_write_text(path, raw)


def atomic_write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    lines: list[str] = []
    for idx, row in enumerate(rows):
        assert_no_forbidden_keys(row, context=f"{path.name}:line{idx + 1}")
        lines.append(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    content = ("\n".join(lines) + "\n") if lines else ""
    atomic_write_text(path, content)
    return len(lines)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name}:line {line_no}: invalid JSON ({exc})") from None
        if not isinstance(obj, dict):
            raise ValueError(f"{path.name}:line {line_no}: expected JSON object")
        out.append(obj)
    return out


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float] | None:
    """Two-sided Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return None
    p = max(0.0, min(1.0, successes / total))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def danks_421_utility(my_rank: int, partner_rank: int) -> float | None:
    """Canonical DanKS team 4:2:1 payoff from my_rank and partner_rank (1..4)."""
    if my_rank not in (1, 2, 3, 4) or partner_rank not in (1, 2, 3, 4) or my_rank == partner_rank:
        return None
    pair = tuple(sorted((my_rank, partner_rank)))
    return {
        (1, 2): 4.0,
        (1, 3): 2.0,
        (1, 4): 1.0,
        (2, 3): -1.0,
        (2, 4): -2.0,
        (3, 4): -4.0,
    }.get(pair)
