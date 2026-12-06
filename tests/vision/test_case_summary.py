"""Offline expectations for the Chinese case summary and its normal diagnostics page."""

import hashlib
import json
import os
import zipfile
from pathlib import Path

import pytest

from guance.application.case_summary import summarize_case, summary_text

ROOT = Path(__file__).resolve().parents[2]
PHASE_ONE = ROOT / "release" / "掼策一期诊断样例.zip"
SAMPLE_SHA = "bca41bc589c44abd1722e2ef390fb6f2c2be0fff675bc0b28313cd8859df3af7"
KEY = dict(session_id="private-session", game_id="private-game", state_version=42,
           request_id="private-request")
FACES = ["5C", "5C", "5S", "5S", "JD"]


def event(seq, kind, **fields):
    return {**KEY, "seq": seq, "kind": kind, **fields}


def visual(seq, kind="vision", **fields):
    return event(seq, kind, **{
        "status": "ready", "frame_seq": 10, "epoch": 1, "candidate_index": 0,
        "faces": FACES, "selected_slots": [1], "target_faces": ["5C"], "target_slots": [1],
        **fields,
    })


def text_and_fields(manifest, source, rows):
    summary = summarize_case(manifest, source, rows)
    assert list(summary) == ["headline", "recommendation", "selection", "finding", "basis"]
    assert all(type(line) is str and line for line in summary.values())
    text = summary_text(summary)
    assert text.encode("utf-8").decode("utf-8").splitlines() == list(summary.values())
    return text, summary


def test_delivered_phase_one_mark_selects_the_left_club_before_pass_and_clear():
    if not PHASE_ONE.is_file():
        pytest.skip("一期交付的固定样例 ZIP 在此源码检出中不可用")
    assert hashlib.sha256(PHASE_ONE.read_bytes()).hexdigest() == SAMPLE_SHA
    with zipfile.ZipFile(PHASE_ONE) as z:
        manifest, source = (json.loads(z.read(k)) for k in ("manifest.json", "source.json"))
        events = [json.loads(line) for line in z.read("events.jsonl").splitlines()]
    assert manifest["marked"] and manifest["reason"] == "turn_changed"
    text, s = text_and_fields(manifest, source, events)
    assert "标记时" in s["headline"] and "一致" in s["headline"]
    assert "第5个候选" in s["recommendation"] and "1张梅花5" in s["recommendation"]
    assert "抬起了1张梅花5" in s["selection"] and "左起第1张" in s["selection"]
    assert "靠左" in s["selection"] and "没有抬起" not in s["selection"]
    assert all(x in s["basis"] for x in ("同帧", "随后切换到第2个候选", "回合已切换", "合成"))
    assert "过牌" not in s["recommendation"] and "15秒" not in s["basis"]
    assert all(manifest[k] not in text for k in ("id", "session_id", "game_id", "request_id"))


def test_phase_one_import_detail_and_utf8_export_agree_after_untrusted_text_is_replaced(tmp_path):
    from guance.infrastructure.case_archive import read_case_archive
    from guance.infrastructure.hand_cases import HandCaseStore

    if not PHASE_ONE.is_file():
        pytest.skip("一期交付的固定样例 ZIP 在此源码检出中不可用")
    store = HandCaseStore(tmp_path / "cases")
    try:
        case_id = store.import_async(PHASE_ONE).result(10)
        detail = store.detail_async(case_id).result(10)
        path = store.export(case_id, tmp_path / "案例.zip")
    finally:
        store.close()
    untrusted = tmp_path / "外部案例.zip"
    with zipfile.ZipFile(path) as existing, zipfile.ZipFile(untrusted, "w") as other:
        assert existing.namelist().count("摘要.txt") == 1
        assert existing.read("摘要.txt") == summary_text(detail).encode("utf-8")
        for entry in existing.infolist():
            data = "外部自由文本".encode("utf-8") if entry.filename == "摘要.txt" else existing.read(entry)
            other.writestr(entry, data)
    imported = read_case_archive(untrusted)
    fresh = summarize_case(imported.manifest, imported.source, imported.events)
    assert fresh["recommendation"] == detail["recommendation"]
    assert fresh["selection"] == detail["selection"] and "外部自由文本" not in summary_text(fresh)


def test_related_reference_inside_coalesced_record_wins_over_nearer_event_and_array_order():
    rows = [visual(40, last_seq=45), visual(50, status="pass", target_faces=[], target_slots=[]),
            event(60, "mark", related_seq=44), event(70, "cleared", reason="game_changed")]
    _, s = text_and_fields({}, {}, [rows[3], rows[2], rows[0], rows[1]])
    assert "梅花5" in s["recommendation"] and "一致" in s["finding"]
    assert "过牌" not in s["recommendation"] and "牌局已切换" in s["basis"]


@pytest.mark.parametrize(("selected", "target", "status", "wanted"), [
    ([3], ["5C"], "ready", ("少选1张梅花5", "多选1张黑桃5", "花色")),
    ([1], ["5C", "5C"], "ready", ("少选1张梅花5",)),
    ([1, 2], ["5C"], "ready", ("多选1张梅花5",)),
    ([], ["5C"], "ready", ("少选1张梅花5",)),
    ([1, 2], [], "pass", ("多选2张梅花5",)),
    ([], [], "pass", ("没有抬起", "状态一致")),
])
def test_comparison_uses_the_recorded_faces_and_copy_counts(selected, target, status, wanted):
    row = visual(1, selected_slots=selected, target_faces=target, status=status,
                 target_slots=list(range(1, len(target) + 1)), comparison="match", extra=["JD"])
    _, s = text_and_fields({}, {}, [row])
    assert all(t in s["finding"] for t in wanted)
    assert ("建议过牌" in s["recommendation"]) == (status == "pass")
    if not selected:
        assert "选中0张" in s["selection"]


def test_duplicate_position_and_display_disagreement_are_separate_from_card_value():
    rows = [visual(1), visual(2, "display", target_slots=[2], selected_slots=[2],
                              display_selection_differs_from_frame=True),
            event(3, "mark", related_seq=2)]
    _, s = text_and_fields({}, {}, rows)
    assert "左起第2张" in s["recommendation"] and "左起第1张" in s["selection"]
    assert "界面标出的已选位置与画面抬起位置不同" in s["finding"]


@pytest.mark.parametrize("changed", [
    {"candidate_index": 1}, {"request_id": "other"}, {"epoch": 5}, {"frame_seq": 12},
    {"state_version": 5}, {"last_frame_seq": []}, {"hand_verified": False},
])
def test_foreign_stale_or_corrupt_recognition_is_never_joined_to_a_display(changed):
    rows = [visual(1, **changed), visual(2, "display"), event(3, "mark", related_seq=2)]
    _, s = text_and_fields({}, {}, rows)
    assert "界面标出" in s["selection"] and "无法确认实际抬起" in s["selection"]
    assert "现有证据不足" in s["finding"] and "抬起了" not in s["selection"]


def test_switching_back_to_a_previous_candidate_does_not_revive_its_old_frame():
    _, s = text_and_fields({}, {}, [visual(1), visual(2, candidate_index=1),
                                    visual(3, "display"), event(4, "mark", related_seq=3)])
    assert "无法确认实际抬起" in s["selection"]


@pytest.mark.parametrize("mark", [
    event(4, "mark", related_seq=99), event(4, "mark", related_seq=-1),
    event(4, "mark", related_seq=True), event(4, "mark", related_seq=1, request_id="other"),
    event(4, "mark", related_seq=1, game_id="other"), event(4, "mark"), None,
])
def test_missing_mark_cannot_fall_back_to_the_final_target(mark):
    rows = [visual(1), visual(5, selected_slots=[])]
    if mark:
        rows.append(mark)
    text, s = text_and_fields({"marked": True, "latest": {"vision": rows[1]}}, {}, rows)
    assert "关联时刻的记录缺失" in s["headline"] and "梅花5" not in text


@pytest.mark.parametrize(("kind", "fields", "expected"), [
    ("model_error", {"reason": "MODEL_TIMEOUT"}, "模型计算超时"),
    ("deferred", {"reason": "insufficient_public_evidence"}, "公开证据不足"),
    ("model_error", {"reason": "MODEL_OUTPUT_INVALID"}, "模型结果未通过校验"),
    ("submitted", {}, "尚未记录计算结果"),
    ("vision", {"status": "waiting", "reason": "hand_obscured"}, "手牌被遮挡"),
    ("display", {"status": "waiting", "reason": "vision_error"}, "手牌识别出错"),
    ("cleared", {"reason": "turn_changed"}, "回合已切换"),
])
def test_fault_or_wait_at_mark_survives_subsequent_candidate(kind, fields, expected):
    rows = [event(1, kind, **fields), event(2, "mark", related_seq=1), visual(3)]
    _, s = text_and_fields({}, {}, rows)
    assert expected in s["finding"]
    assert "缺少" in s["selection"] and "过牌" not in s["recommendation"]


def test_waiting_after_local_deferral_retains_reason_without_copying_future_candidates():
    rows = [event(1, "deferred", reason="LIVE_DECLARATION_AMBIGUOUS"),
            event(2, "display", status="waiting", candidate_index=-1, candidate_count=0,
                  reason="waiting_advice", request_id=""), event(3, "mark", related_seq=2)]
    _, s = text_and_fields({}, {}, rows)
    assert "暂缓" in s["recommendation"] and "牌型存在歧义" in s["finding"]


def test_model_only_and_waiting_states_use_the_result_accepted_by_then():
    ready = event(2, "model_ready", candidates=[{"kind": "single", "cards": [0x4B], "rank": 1},
                                                {"kind": "pass", "cards": [], "rank": 2}])
    source = {"result": {**KEY, "request_id": "later", "status": "ready",
                         "candidates": [{"kind": "single", "cards": [0x35]}]}}
    _, model = text_and_fields({}, source, [ready, event(3, "mark", related_seq=2)])
    assert "模型第1个候选建议出1张方块J" in model["recommendation"]
    assert "缺少" in model["selection"] and "界面目标" not in model["recommendation"]
    wait = visual(4, status="waiting", reason="hand_obscured", candidate_index=1,
                  target_faces=[], faces=[], selected_slots=[], target_slots=[])
    _, paused = text_and_fields({}, source, [ready, wait])
    assert "建议过牌" in paused["recommendation"] and "遮挡" in paused["finding"]
    assert "选中0张" not in paused["selection"]


def test_empty_target_is_distinct_from_pass_even_with_explicit_empty_selection():
    _, s = text_and_fields({}, {}, [visual(1, target_faces=[], target_slots=[], selected_slots=[])])
    assert "未记录" in s["recommendation"] and "过牌" not in s["recommendation"]
    assert "选中0张" in s["selection"] and "证据不足" in s["finding"]


def test_unpublished_display_and_source_only_result_do_not_identify_visible_selection():
    _, s = text_and_fields({}, {}, [visual(2, "display", published=False)])
    assert "没有发布可见的牌框" in s["recommendation"] and "界面目标在" not in s["recommendation"]
    assert "无法确认" in s["selection"]
    source = {"result": {**KEY, "status": "ready", "candidates": [{"kind": "pass", "cards": []}]}}
    _, bare = text_and_fields(KEY, source, [])
    assert "保存的模型首选建议过牌" in bare["recommendation"]
    assert "实际采用的候选未确认" in bare["recommendation"] and "缺少" in bare["selection"]


@pytest.mark.parametrize("changes", [
    {"faces": []}, {"faces": ["5C"] * 28}, {"faces": ["5C"] * 3}, {"faces": ["5C*"]},
    {"faces": ["<img src=x>"]}, {"selected_slots": None}, {"selected_slots": [0]},
    {"selected_slots": [1, 1]}, {"selected_slots": [True]}, {"selected_slots": [28]},
    {"hand_verified": False}, {"evidence_error": "arbitrary"}, {"candidate_rank": False},
])
def test_malformed_visual_fields_do_not_assert_an_observed_selection(changes):
    text, s = text_and_fields({}, {}, [visual(1, **changes)])
    assert "无法确认" in s["selection"] and "选中0张" not in s["selection"]
    assert "抬起了1张" not in s["selection"]
    assert "<img" not in text and "arbitrary" not in text


def test_untrusted_text_ids_unrelated_hands_and_oversize_inputs_do_not_enter_summary():
    secret = "私人备注_secret_123<img src=x>"
    source = {"declared_facts": {"history_origin": secret}, "opponent_hand": [secret],
              "result": {"error_message": secret, "label": secret}}
    rows = [event(1, "model_error", reason=secret, request_id=secret, message=secret)]
    for manifest, src, events in (
        (None, None, None), ({"status": secret}, source, rows), ({}, {}, [visual(1)] * 257),
        ({}, source, [{"seq": []}]), ({}, source, [visual(1), visual(1)]),
        ({}, {"view": {"hand": [0x4B]}}, [visual(1)]),
    ):
        text, s = text_and_fields(manifest, src, events)
        assert secret not in text and "private-" not in text and "无法确认" in s["selection"]


def test_manual_coverage_counts_retained_frames_and_partial_recovery():
    old, new = "a" * 64, "b" * 64
    frames = [{"role": "before", "sha256": old, "monotonic_ns": 6_000_000_000},
              {"role": "after", "sha256": new, "monotonic_ns": 10_250_000_000}]
    incident = dict(seq=3, cause="mark", request_id=KEY["request_id"], monotonic_ns=10_000_000_000,
                    frames=frames, end="turn_changed", observed_pre_ms=15000, observed_post_ms=5000)
    manifest = {"marked": True, "frames": [{"sha256": old}, {"sha256": new}],
                "capture_window": {"version": 1, "triggers": [incident]},
                "recovery": {"status": "verified_prefix", "tail_discarded": True}}
    rows = [visual(2), event(3, "mark", related_seq=2), event(4, "cleared", reason="turn_changed")]
    _, s = text_and_fields(manifest, {}, rows)
    assert all(t in s["basis"] for t in ("触发前保留1张", "4秒", "触发后保留1张", "0.25秒",
                                         "提前结束", "已恢复部分记录", "尾部记录已舍弃"))
    assert old not in s["basis"] and "15秒" not in s["basis"]
    incident["frames"] = frames[:1]
    assert "触发后缺少关键帧" in summarize_case(manifest, {}, rows)["basis"]
    incident["request_id"] = "other"
    assert "缺少与此时刻关联" in summarize_case(manifest, {}, rows)["basis"]


def test_automatic_fault_focus_precedes_recovery_but_manual_mark_has_priority():
    trigger = {"seq": 1, "cause": "model_timeout", "request_id": KEY["request_id"], "frames": [],
               "monotonic_ns": 1, "end": "archive_end"}
    manifest = {"capture_window": {"version": 1, "triggers": [trigger]}, "frames": []}
    rows = [event(1, "model_error", reason="MODEL_TIMEOUT"), visual(2)]
    _, s = text_and_fields(manifest, {}, rows)
    assert "异常留证时" in s["headline"] and "模型计算超时" in s["finding"]
    assert "触发前缺少关键帧" in s["basis"] and "触发后缺少关键帧" in s["basis"]
    rows.append(event(3, "mark", related_seq=2))
    assert "梅花5" in summarize_case(manifest, {}, rows)["selection"]


def test_diagnostics_normal_window_picker_zip_actions_batch_rows_and_resizing(tmp_path, monkeypatch, request):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QObject, QPointF, Qt, QUrl
    from PySide6.QtGui import QFont, QFontDatabase, QRawFont
    from PySide6.QtQuick import QQuickItem
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from guance.presentation.app import create_ui
    from guance.presentation.viewmodel import GuanceViewModel

    app = QApplication.instance() or QApplication([])
    if os.name == "nt" and app.platformName() == "offscreen":
        fonts = Path(os.environ["WINDIR"]) / "Fonts"
        for filename in ("msyh.ttc", "msyhbd.ttc"):
            if (fonts / filename).is_file():
                font = QFontDatabase.addApplicationFont(str(fonts / filename))
                assert font >= 0
                request.addfinalizer(lambda fid=font: QFontDatabase.removeApplicationFont(fid))
        face = QFont("Microsoft YaHei UI")
        assert QRawFont.fromFont(face).supportsCharacter("诊")
    vm = GuanceViewModel()
    engine = create_ui(app, vm)
    window = engine.rootObjects()[0]
    request.addfinalizer(engine.deleteLater)
    page = window.findChild(QQuickItem, "diagnosticsPage")
    assert page is not None

    def items(name, parent=page):
        result = []
        for item in parent.childItems():
            if item.objectName() == name:
                result.append(item)
            result.extend(items(name, item))
        return result

    vm.navigate("diagnostics")
    window.resize(360, 400)
    QTest.qWait(60)
    picker, = items("handCasePicker")
    export, = items("exportSelectedHandCase")
    assert not export.isEnabled() and items("importHandCaseButton")[0].isVisible()
    imported, requested, exported, actions = [], [], [], []
    vm.importHandCaseRequested.connect(imported.append)
    vm.describeHandCaseRequested.connect(requested.append)
    vm.exportHandCaseRequested.connect(exported.append)
    vm.markHandCaseRequested.connect(lambda: actions.append("mark"))
    vm.recomputeHandCasesRequested.connect(lambda: actions.append("start"))
    vm.cancelHandBatchRequested.connect(lambda: actions.append("stop"))
    cases = [{"id": "a", "label": "上次回合"}, {"id": "b", "label": "已标记回合"}]
    vm.set_hand_cases(cases)
    QTest.qWait(20)
    assert picker.property("currentValue") == "a" and requested == ["a"]
    picker.forceActiveFocus()
    QTest.keyClick(window, Qt.Key.Key_Down)
    QTest.qWait(20)
    assert vm.handCaseId == picker.property("currentValue") == "b" and requested == ["a", "b"]
    vm.set_hand_cases(cases[::-1], "列表已更新")
    s = summarize_case({}, {}, [visual(1), event(2, "mark", related_seq=1)])
    vm.set_hand_summary("b", s)
    QTest.qWait(30)
    assert picker.property("currentIndex") == 0 and requested == ["a", "b"]
    assert items("handCase_selection")[0].property("text") == s["selection"]
    items("markCurrentHandCase")[0].click()
    export.click()
    file_path = tmp_path / "较早回合.zip"
    dialog = page.findChild(QObject, "importHandCaseDialog")
    assert dialog.setProperty("file", QUrl.fromLocalFile(str(file_path)))
    dialog.accepted.emit()
    assert [Path(p) for p in imported] == [file_path] and exported == ["b"]
    vm.set_hand_cases(cases, preferred="a")
    QTest.qWait(20)
    assert vm.handCaseId == picker.property("currentValue") == "a"
    items("recomputeHandCasesButton")[0].click()
    vm.set_batch_result(True, {"message": "正在复算第 1/2 例", "rows": []})
    QTest.qWait(20)
    assert items("handBatchProgress")[0].isVisible() and items("cancelHandBatchButton")[0].isVisible()
    items("cancelHandBatchButton")[0].click()
    assert actions == ["mark", "start", "stop"]
    old = "第1名 单张 梅花5（得分 1.2）\n第2名 过牌（得分 0.5）"
    fresh = "第1名 过牌（得分 0.8）"
    result = {"message": "已处理2例", "rows": [
        {"index": 1, "label": "结果有差异", "message": "首选不同", "original": old, "recomputed": fresh},
        {"index": 2, "label": "输入缺失", "message": "缺少公开局面", "original": "", "recomputed": ""},
    ]}
    vm.set_batch_result(False, result)
    vm.set_hand_summary("a", s)
    for w, h in ((360, 400), (820, 660)):
        window.resize(w, h)
        QTest.qWait(60)
        assert not items("handBatchProgress")[0].isVisible()
        assert [i.property("text") for i in items("handBatchOutcome")] == ["案例 1 · 结果有差异", "案例 2 · 输入缺失"]
        assert old in items("handBatchOriginal")[0].property("text")
        assert fresh in items("handBatchRecomputed")[0].property("text")
        for name in ("handCasePicker", "exportSelectedHandCase", "handCase_selection", "handBatchOriginal",
                     "handBatchRecomputed"):
            for item in items(name):
                x = item.mapToItem(page, QPointF(0, 0)).x()
                assert x >= 0 and x + item.width() <= page.width() + 1
                assert item.height() > 0
        image = window.grabWindow()
        assert not image.isNull() and image.width() >= w and image.height() >= h
        assert image.save(str(tmp_path / f"diagnostics-{w}.png"))
        panel = items("handBatchPanel")[0]
        page.property("contentItem").setProperty("contentY", panel.y())
        QTest.qWait(40)
        assert window.grabWindow().save(str(tmp_path / f"batch-{w}.png"))
        page.property("contentItem").setProperty("contentY", 0)
    window.hide()
