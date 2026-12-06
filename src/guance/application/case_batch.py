"""Recompute bounded, portable hand cases without touching the live session."""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import CancelledError
from itertools import islice, zip_longest
from pathlib import Path
from threading import Event
from typing import Protocol

from guance.contracts import (
    DECLARED_FACTS_SCHEMA, CanonicalAdviceResult, CanonicalPublicGameView, DeclaredFacts,
    ModelContractError, PublicRecommendationRequestV2, RequestIdentity, decode_canonical_advice,
    validate_advice_for_view,
)
from guance.domain.cards import RANK_NAMES, card_parts
from guance.ports.model import ModelBackendError

MAX_CASES = 8
SCORE_ABS_TOLERANCE = 1e-4
_LABELS = {
    "match": "一致", "different": "结果有差异", "missing_input": "输入缺失",
    "different_weights": "不同权重", "weights_unavailable": "权重不可用",
    "recomputed_only": "已复算，缺少原始对照", "error": "出错", "cancelled": "已取消",
}
_KINDS = {
    "single": "单张", "pair": "对子", "triple": "三张", "full": "三带二", "straight": "顺子",
    "serial_pair": "三连对", "serial_triple": "钢板", "bomb": "炸弹", "sflush": "同花顺",
    "rocket": "四王炸", "pass": "过牌",
}
_SCORE_KINDS = {"danks_v3_selector_logit", "policy"}
_WEIGHT_ERRORS = {
    "MODEL_SOURCE_INVALID": "缺少正式 DanKS 模型包。",
    "MANIFEST_MISSING": "缺少正式模型包的 manifest.json。",
    "MANIFEST_INVALID": "正式模型包清单无效。",
    "ARTIFACT_PATH_INVALID": "权重路径未通过模型包校验。",
    "ARTIFACT_MISSING": "缺少固定的 DanKS 权重文件。",
    "ARTIFACT_SIZE_MISMATCH": "本地权重文件的字节数与正式权重不符。",
    "ARTIFACT_HASH_MISMATCH": "模型包声明或权重文件的 SHA-256 与正式权重不符。",
    "SHA256SUMS_INVALID": "正式模型包的校验清单无效。",
    "MODEL_VERSION_UNSUPPORTED": "所选模型包的版本与正式 DanKS 不符。",
    "PROTOCOL_UNSUPPORTED": "所选模型包使用了不兼容的工作进程协议。",
    "CONTRACT_UNSUPPORTED": "所选模型包使用了不兼容的输入或输出格式。",
    "BACKEND_UNSUPPORTED": "所选模型包的后端与正式 DanKS 不符。",
    "RUNTIME_UNSUPPORTED": "所选模型包的运行时与正式 DanKS 不符。",
    "CLAIM_UNSUPPORTED": "所选模型包的属性未通过正式 DanKS 校验。",
}


class _Archive(Protocol):
    manifest: dict
    source: dict
    events: list[dict]


class _FrozenDict(dict):
    """Read-only snapshot, including its nested rows, suitable for a queued signal."""

    def _readonly(self, *args, **kwargs):
        raise TypeError("immutable batch progress")

    __setitem__ = __delitem__ = __ior__ = clear = pop = popitem = setdefault = update = _readonly

    def to_dict(self) -> dict:
        """Create native dict/list values for Qt's QVariantMap conversion."""
        return _copy_tree(self, frozen=False)


def _copy_tree(value, *, frozen: bool):
    if isinstance(value, dict):
        cls = _FrozenDict if frozen else dict
        return cls((k, _copy_tree(v, frozen=frozen)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        cls = tuple if frozen else list
        return cls(_copy_tree(v, frozen=frozen) for v in value)
    return value


class _Issue(Exception):
    def __init__(self, status: str, message: str, code: str):
        super().__init__(message)
        self.status, self.message, self.code = status, message, code


def _model_issue(code: str) -> _Issue:
    if code in _WEIGHT_ERRORS:
        return _Issue("weights_unavailable", _WEIGHT_ERRORS[code], code)
    if code in {"MODEL_INPUT_INVALID", "MODEL_INPUT_UNSUPPORTED", "MODEL_INPUT_AMBIGUOUS"}:
        return _Issue("missing_input", "局面、声明或公开行动顺序未通过正式模型校验。", code)
    message = {
        "MODEL_TIMEOUT": "模型加载或本例复算超时。",
        "MODEL_WORKER_EXITED": "本批的模型进程已退出。",
        "MODEL_UNAVAILABLE": "正式 CPU 推理运行时不可用。",
        "MODEL_LOAD_FAILED": "正式 CPU 模型加载失败。",
        "RESPONSE_MISMATCH": "工作进程返回的模型、请求或局面身份不符。",
    }.get(code, "正式 CPU 模型未返回可用候选。")
    return _Issue("error", message, code)


def _outcome(row: dict, status: str, message: str, code: str = "") -> None:
    row.update(status=status, label=_LABELS[status], message=message, error_code=code)


def _case_view(manifest: dict, source: dict) -> CanonicalPublicGameView:
    if not isinstance(source.get("view"), dict):
        raise _Issue("missing_input", "缺少当时提交的本人公开局面。", "VIEW_MISSING")
    view = CanonicalPublicGameView.from_dict(source["view"])
    if (type(manifest.get("state_version")) is not int
            or view.key != (manifest.get("session_id"), manifest.get("game_id"), manifest["state_version"])):
        raise _Issue("error", "保存的局面与案例回合不符。", "VIEW_IDENTITY_MISMATCH")
    return view


def _model_request(view: CanonicalPublicGameView, source: dict) -> PublicRecommendationRequestV2:
    if not isinstance(source.get("declared_facts"), dict):
        raise _Issue("missing_input", "缺少当时的声明和历史连续性事实。", "FACTS_MISSING")
    facts = DeclaredFacts.from_dict(source["declared_facts"])
    facts.validate_for_view(view)
    if (facts.schema != DECLARED_FACTS_SCHEMA or facts.history_origin not in {"live_capture", "synthetic_normal_entry"}
            or facts.public_history_complete != "known" or facts.history_complete_value is not True
            or facts.transport_contiguous != "known" or facts.transport_value is not True):
        raise _Issue("missing_input", "缺少可核验的历史来源、完整性或传输连续性。", "HISTORY_UNVERIFIED")
    target = facts.current_winning_declaration
    if target.status != ("absent" if view.free_lead else "known"):
        raise _Issue("missing_input", "缺少本轮领出状态或当前最大牌的声明。", "DECLARATION_MISSING")
    if target.declaration is not None:
        target.declaration.validate_for_level(view.level)
    # Trusted protocol projections carry one actual declaration fact per
    # action. Historical synthetic normal-entry fixtures can omit this array.
    if facts.history_origin == "live_capture" and len(facts.history_declarations) != len(view.public_history):
        raise _Issue("missing_input", "协议历史缺少逐步对应的出牌或过牌声明。", "PROTOCOL_HISTORY_MISSING")
    if facts.history_declarations:
        for action, fact in zip(view.public_history, facts.history_declarations, strict=True):
            if fact.status != ("absent" if action.kind == "pass" else "known"):
                raise _Issue("missing_input", "公开行动的声明尚未确认。", "HISTORY_DECLARATION_UNVERIFIED")
            if fact.declaration is not None:
                fact.declaration.validate_for_level(view.level)
            if action == view.lead_action and fact.declaration != target.declaration:
                raise _Issue("missing_input", "当前最大牌与协议历史中的声明不符。", "DECLARATION_CONFLICT")
    # submit() assigns its own fresh wire identity. An unsubmitted historical
    # turn may have no historical request id and can still be recomputed.
    identity = RequestIdentity("offline-recompute", *view.key)
    return PublicRecommendationRequestV2(identity, view, facts)


def _candidates(result: CanonicalAdviceResult) -> list[dict]:
    rows = []
    for rank, candidate in enumerate(result.candidates, 1):
        if candidate.rank != rank or candidate.kind not in _KINDS:
            raise ModelContractError("MODEL_OUTPUT_INVALID")
        cards = sorted(candidate.cards)
        faces = []
        for code in cards:
            suit, point, _ = card_parts(code)
            if suit:
                faces.append(("", "黑桃", "红桃", "梅花", "方块")[suit] + RANK_NAMES.get(point, str(point)))
            else:
                faces.append("大王" if point == 15 else "小王")
        rows.append({"rank": rank, "kind": candidate.kind, "cards": cards, "faces": faces,
                     "score": candidate.score, "score_kind": candidate.score_kind
                     if candidate.score_kind in _SCORE_KINDS else ""})
    return rows


def _show_candidates(candidates: list[dict]) -> str:
    lines = []
    for item in candidates:
        action = " ".join([_KINDS[item["kind"]], *item["faces"]])
        score = item["score"]
        score_text = "得分缺失" if score is None else f"得分 {score:.9g}"
        lines.append(f"第{item['rank']}名 {action}（{score_text}）")
    return "\n".join(lines)


def _differences(original: list[dict], recomputed: list[dict], score_kind_changed: bool) -> list[dict]:
    differences = []
    for rank, (old, new) in enumerate(zip_longest(original, recomputed), 1):
        fields = []
        delta = None
        if old is None or new is None:
            fields.append("added" if old is None else "removed")
        else:
            fields.extend(key for key in ("kind", "cards", "score_kind") if old[key] != new[key])
            if score_kind_changed:
                fields.append("result_score_kind")
            if not score_kind_changed and old["score_kind"] == new["score_kind"]:
                delta = new["score"] - old["score"]
                if not math.isclose(new["score"], old["score"], rel_tol=0, abs_tol=SCORE_ABS_TOLERANCE):
                    fields.append("score")
        if fields:
            labels = {"added": "新增候选", "removed": "缺少候选", "kind": "牌型不同",
                      "cards": "实体牌不同（含副本）", "score_kind": "得分类型不同",
                      "result_score_kind": "整组得分类型不同", "score": "得分超出容差"}
            differences.append({"rank": rank, "fields": fields, "original": old, "recomputed": new,
                                "score_delta": delta if delta is not None and math.isfinite(delta) else None,
                                "message": f"第{rank}名" + "、".join(labels[field] for field in fields)})
    return differences


def _original(archive: _Archive, view: CanonicalPublicGameView, row: dict) -> CanonicalAdviceResult | None:
    wire = archive.source.get("result")
    if wire is None:
        return None
    baseline = decode_canonical_advice(wire)
    if baseline.key != view.key or baseline.request_id != archive.manifest.get("request_id"):
        raise _Issue("error", "原结果与保存的请求或回合不符。", "ORIGINAL_IDENTITY_MISMATCH")
    if baseline.provider != "danks_v3" or baseline.metadata.get("test_only") is True:
        raise _Issue("error", "原结果不属于正式 DanKS。", "ORIGINAL_MODEL_UNSUPPORTED")
    row["original_fingerprint"] = baseline.model_fingerprint
    if baseline.status == "ready" and not baseline.error_code and not baseline.error_message:
        # Even with missing declarations we can show the saved ranking after
        # binding its request and verifying every card is the observer's.
        own_hand = set(view.hand)
        if any(not own_hand.issuperset(c.cards) for c in baseline.candidates):
            raise ModelContractError("MODEL_OUTPUT_INVALID")
        row["original_candidates"] = _candidates(baseline)
        row["original"] = _show_candidates(row["original_candidates"])
        row["original_score_kind"] = baseline.score_kind if baseline.score_kind in _SCORE_KINDS else ""
    return baseline


def _comparison_basis(archive: _Archive, request: PublicRecommendationRequestV2,
                      baseline: CanonicalAdviceResult | None, row: dict, runtime) -> str:
    recorded_id = archive.manifest.get("request_id")
    fingerprint = baseline.model_fingerprint if baseline is not None else ""
    if baseline is not None:
        validate_advice_for_view(request.view, baseline, declared_facts=request.declared_facts)
    # A recorded same-request decision can rule out the selected weights even
    # when the original result itself is unavailable. Never borrow other turns.
    for event in archive.events:
        if (event.get("kind") in {"model_ready", "model_error"} and recorded_id
                and event.get("request_id") == recorded_id
                and (event.get("session_id"), event.get("game_id"), event.get("state_version")) == request.view.key
                and event.get("model_fingerprint") and event["model_fingerprint"] != runtime.fingerprint):
            raise _Issue("different_weights", "当次模型事件记录的权重指纹与正式权重不符。", "WEIGHTS_DIFFER")
    if fingerprint and fingerprint != runtime.fingerprint:
        raise _Issue("different_weights", "原结果的权重指纹与正式权重不符。", "WEIGHTS_DIFFER")
    if not row["original_candidates"]:
        return "原案例缺少已接纳的候选。"
    if not fingerprint:
        return "原结果缺少权重指纹，无法确认同权重对照。"
    if baseline.model_version != runtime.model_version:
        return "原结果的模型版本与正式版本不符。"
    if (not row["original_score_kind"]
            or any(c["score"] is None or not c["score_kind"] for c in row["original_candidates"])):
        return "原候选的得分或得分类型缺失。"
    return ""


def _recompute(archive: _Archive, row: dict, runtime) -> None:
    version = archive.manifest.get("schema_version")
    if (type(version) is not int or version not in (1, 2)
            or archive.manifest.get("schema") != f"guance.hand-case.v{version}"):
        raise _Issue("error", "案例格式版本不受支持。", "CASE_SCHEMA_UNSUPPORTED")
    view = _case_view(archive.manifest, archive.source)
    baseline = _original(archive, view, row)
    request = _model_request(view, archive.source)
    row["history_origin"] = request.declared_facts.history_origin
    basis_missing = _comparison_basis(archive, request, baseline, row, runtime)
    result = runtime.recommend(request)
    validate_advice_for_view(request.view, result, declared_facts=request.declared_facts)
    fresh = _candidates(result)
    if not fresh or any(c["score"] is None or not c["score_kind"] for c in fresh):
        raise ModelBackendError("MODEL_OUTPUT_INVALID")
    row.update(recomputed_candidates=fresh, recomputed=_show_candidates(fresh),
               recomputed_score_kind=result.score_kind, model_fingerprint=result.model_fingerprint)
    if basis_missing:
        _outcome(row, "recomputed_only", f"已用正式权重复算。{basis_missing}")
        return
    differences = _differences(row["original_candidates"], fresh, row["original_score_kind"] != result.score_kind)
    row["differences"] = differences
    if differences:
        _outcome(row, "different", "。".join(d["message"] for d in differences) + "。")
    else:
        _outcome(row, "match", f"{len(fresh)} 个候选的排名、牌型、实体牌和得分一致。")


def recompute_cases(paths: Iterable[Path | str] | Path | str, *, bundle, cancel: Event | None = None,
                    progress: Callable[[dict], None] | None = None,
                    load_archive: Callable[[Path], _Archive] | None = None) -> dict:
    """Recompute at most eight archives sequentially, on the caller's thread.

    The production facade binds the archive reader and dedicated transport
    here. Neither the application comparisons nor the domain launch processes.
    A store can provide its signed snapshot reader in place of filesystem ZIPs.
    """
    from guance.infrastructure.danks_case_batch import DanksCaseBatch

    tokens = list(islice((paths,) if isinstance(paths, (str, Path)) else paths, MAX_CASES + 1))
    selected = tokens[:MAX_CASES]
    cancel = cancel if cancel is not None else Event()
    runtime = DanksCaseBatch(bundle, cancel)
    reader = load_archive if load_archive is not None else runtime.read_archive
    report = {"message": "", "rows": [], "total": len(selected), "limited": len(tokens) > MAX_CASES,
              "cancelled": False, "score_abs_tolerance": SCORE_ABS_TOLERANCE,
              "expected_model_fingerprint": runtime.fingerprint}

    def publish(message: str) -> None:
        report["message"] = message
        if progress is not None:
            progress(_copy_tree(report, frozen=True))

    try:
        for index, token in enumerate(selected, 1):
            row = {"index": index, "original": "暂无已核验的原始候选", "recomputed": "暂无复算候选",
                   "original_candidates": [], "recomputed_candidates": [], "differences": [],
                   "original_score_kind": "", "recomputed_score_kind": "", "history_origin": "",
                   "original_fingerprint": "", "model_fingerprint": ""}
            if not cancel.is_set():
                publish(f"正在复算第 {index}/{len(selected)} 例。")
            try:
                if cancel.is_set():
                    raise CancelledError
                try:
                    archive = reader(Path(token))
                except CancelledError:
                    raise
                except FileNotFoundError:
                    raise _Issue("error", "案例文件不存在。", "CASE_MISSING") from None
                except Exception:
                    raise _Issue("error", "案例无法读取或未通过归档校验。", "CASE_INVALID") from None
                try:
                    if cancel.is_set():
                        raise CancelledError
                    _recompute(archive, row, runtime)
                finally:
                    del archive  # release this case's decoded images before opening the next one
            except CancelledError:
                cancel.set()
                report["cancelled"] = True
                _outcome(row, "cancelled", "本例复算已取消。")
            except _Issue as exc:
                _outcome(row, exc.status, exc.message, exc.code)
            except (ModelContractError, ModelBackendError) as exc:
                issue = _model_issue(exc.code)
                _outcome(row, issue.status, issue.message, issue.code)
            except Exception:
                _outcome(row, "error", "案例数据或模型复算出错。", "CASE_RECOMPUTE_ERROR")
            report["rows"].append(row)
    finally:
        runtime.close()
    counts = Counter(row["status"] for row in report["rows"])
    summary = "，".join(f"{label} {counts[key]} 例" for key, label in _LABELS.items() if counts[key])
    message = f"共 {len(selected)} 例，{summary}。" if selected else "没有可复算的案例。"
    if report["limited"]:
        message += f"每批最多 {MAX_CASES} 例，本次已取前 {MAX_CASES} 例。"
    publish(message)
    return report
