"""Join accepted model requests, window observations and local support cases."""
from __future__ import annotations

from pathlib import Path
from threading import Event, Thread

from PySide6.QtCore import QObject, Qt, Signal, Slot

from guance.contracts import (
    CanonicalPublicGameView, DeclaredFacts, decode_canonical_advice, validate_advice_for_view,
)
from guance.ports.model import DANKS_PROVIDERS
from guance.presentation.live_hand import LiveHandPresenter


def _default_window_source(owner):
    from guance.infrastructure.vision.window import GameWindowSource
    return GameWindowSource(owner)


def _default_case_store(path: Path):
    from guance.infrastructure.hand_cases import HandCaseStore
    return HandCaseStore(path)


def _default_danks_bundle_name() -> str:
    from guance.infrastructure.model.package_assets import DANKS_BUNDLE_DIR_NAME
    return DANKS_BUNDLE_DIR_NAME


def install_hand_review(
    vm,
    paths,
    *,
    source_factory=None,
    store_factory=None,
    bundle_dir_name: str | None = None,
    hand_reader=None,
):
    presenter = LiveHandPresenter(
        vm,
        source_factory=source_factory or _default_window_source,
        hand_reader=hand_reader,
    )
    return HandSession(
        vm,
        presenter,
        paths,
        store_factory=store_factory,
        bundle_dir_name=bundle_dir_name,
    )


class HandSession(QObject):
    _caseFinished = Signal(str, object)
    _batchStatus = Signal(bool, object)

    def __init__(self, vm, presenter, paths, *, store_factory=None, bundle_dir_name: str | None = None):
        super().__init__(vm)
        self.vm = vm
        self.presenter = presenter
        self.exports_dir = Path(paths["exports_dir"])
        resolved_bundle_name = bundle_dir_name or _default_danks_bundle_name()
        self._bundle = Path(paths.get("root_dir", Path(__file__).resolve().parents[3])) / "data" / "models" / "catalog" / resolved_bundle_name
        self._store_factory = store_factory or _default_case_store
        self._store = None
        self._closed = False
        self._running = False
        self._turn = None
        self._request_id = ""
        self._applied_source = None
        self._applied_view = None
        self._last_clear = ""
        self._pending_commands = set()
        self._preferred_case = ""
        self._detail_id = ""
        self._detail_again = False
        self._refresh_again = False
        self._batch_thread = None
        self._batch_cancel = Event()
        self._caseFinished.connect(self._finish_case_command, Qt.ConnectionType.QueuedConnection)
        self._batchStatus.connect(self._batch_update, Qt.ConnectionType.QueuedConnection)
        try:
            self._store = self._store_factory(Path(paths["data_dir"]) / "hand-cases")
        except OSError:
            vm.set_hand_cases([], "案例目录暂时不可写")
        presenter.evidence.connect(self._visual_evidence)
        vm.handReviewEvent.connect(self._model_event)
        vm.statusChanged.connect(self.sync)
        vm.tableChanged.connect(self.sync)
        vm.adviceChanged.connect(self.sync)
        vm.observationChanged.connect(self.sync)
        vm.markHandCaseRequested.connect(self.mark)
        vm.exportHandCaseRequested.connect(self.export)
        vm.refreshHandCasesRequested.connect(self.refresh_cases)
        vm.describeHandCaseRequested.connect(self.detail)
        vm.importHandCaseRequested.connect(self.import_case)
        vm.recomputeHandCasesRequested.connect(self.start_batch)
        vm.cancelHandBatchRequested.connect(self.cancel_batch)
        vm.pageChanged.connect(self._page)
        vm.attach_live_hand(presenter)
        self.refresh_cases()
        self.sync()

    def _record(self, event, source=None, image=None):
        if self._closed or self._store is None:
            return
        try:
            self._store.observe(event, source=source, image_png=image)
        except (OSError, ValueError):
            self.vm.set_hand_cases(self.vm.handCases, "本次案例记录不完整")

    def _turn_event(self, kind, **fields):
        session_id, game_id, version = self._turn
        return {"kind": kind, "session_id": session_id, "game_id": game_id,
                "state_version": version, "request_id": self._request_id, **fields}

    @Slot(object)
    def _model_event(self, value):
        if not self._closed and self.vm.running and not self.vm.demoMode:
            event = dict(value)
            source = event.pop("source", None)
            self._record(event, source)

    @Slot(object)
    def _visual_evidence(self, value):
        if self._closed or self._turn is None or self.vm.hand_turn() != self._turn:
            return
        event = dict(value)
        image = event.pop("png", None)
        if "session_id" in event:
            origin = (event["session_id"], event.get("game_id"), event.get("state_version"))
            if origin != self._turn or event.get("request_id") != self._request_id:
                return
        elif image is not None:
            return
        kind = "display" if event.get("kind") == "display" or event.get("edge") == "display" else "vision"
        event.update(self._turn_event(kind))
        self._record(event, image=image)

    def _invalidate(self, reason):
        if self._last_clear == reason and self._applied_source is None:
            return
        if self._turn is not None:
            self._record(self._turn_event("cleared", reason=reason))
        self._applied_source = None
        self._applied_view = None
        self._request_id = ""
        self._last_clear = reason
        self.presenter.clear_context(reason)

    @Slot()
    def sync(self):
        if self._closed:
            return
        vm = self.vm
        active = vm.running and not vm.demoMode and vm.phase not in {
            "idle", "preparing", "starting", "stopping", "stopped", "error",
        }
        if self._running != active:
            self._running = active
            self.presenter.set_running(active)
        turn = vm.hand_turn() if active else None
        if turn != self._turn:
            self._invalidate("turn_changed")
            self._turn = turn
            if turn is not None:
                self._record(self._turn_event("turn"))
        if turn is None:
            self._invalidate("waiting_turn" if active else "paused")
            return
        source = vm.hand_source()
        if source is None:
            self._invalidate("waiting_advice")
            return
        if source is self._applied_source:
            if self._applied_view is not None and not vm.matches_hand_view(self._applied_view):
                self._invalidate("hand_changed")
            return
        try:
            if hasattr(vm, "parse_hand_source"):
                view, result, facts = vm.parse_hand_source(source)
            else:
                view = CanonicalPublicGameView.from_dict(source["view"])
                result = decode_canonical_advice(source["result"])
                raw_facts = source.get("declared_facts")
                facts = DeclaredFacts.from_dict(raw_facts) if raw_facts is not None else None
            if (result.key != turn or not vm.matches_hand_view(view) or result.status != "ready"
                    or result.provider not in DANKS_PROVIDERS or not result.candidates):
                self._invalidate("hand_changed")
                return
            if hasattr(vm, "validate_hand_source"):
                vm.validate_hand_source(source, view, result, facts)
            else:
                validate_advice_for_view(view, result, declared_facts=facts)
        except (ValueError, KeyError, TypeError, OverflowError):
            self._invalidate("invalid_advice")
            return
        self._request_id = result.request_id
        self._applied_source = source
        self._applied_view = view
        self._last_clear = ""
        self._record(self._turn_event("model_ready", elapsed_ms=result.elapsed_ms), source)
        self.presenter.set_context(view, result, facts, _validated=True)

    @Slot()
    def _page(self):
        if self.vm.page == "diagnostics":
            self.refresh_cases()

    @Slot()
    def refresh_cases(self, feedback=None):
        if feedback is not None:
            self.vm.set_hand_cases(self.vm.handCases, feedback)
        if self._closed or self._store is None:
            return
        if "list" in self._pending_commands:
            self._refresh_again = True
            return
        self._queue_case_command("list", self._store.list_cases_async)

    def _queue_case_command(self, name, submit, *args):
        if name in self._pending_commands:
            return
        self._pending_commands.add(name)
        try:
            future = submit(*args)
        except (OSError, ValueError, RuntimeError):
            self._pending_commands.discard(name)
            self.vm.set_hand_cases(self.vm.handCases, "暂时无法处理案例操作")
            return
        future.add_done_callback(lambda complete: self._caseFinished.emit(name, complete))

    @Slot(str, object)
    def _finish_case_command(self, name, future):
        self._pending_commands.discard(name)
        if self._closed:
            return
        try:
            value = future.result()
        except (OSError, KeyError, ValueError, RuntimeError):
            if name == "detail" and self._detail_id != self.vm.handCaseId:
                self.detail(self.vm.handCaseId)
                return
            message = {"import": "导入失败，请选择完整的掼策诊断案例 ZIP",
                       "detail": "无法读取这条案例的证据"}.get(name, "案例操作失败，请刷新列表后重试")
            self.vm.set_hand_cases(self.vm.handCases, message)
            return
        if name == "list":
            previous = self.vm.handCaseId
            ids = {c["id"] for c in value}
            preferred = self._preferred_case
            if preferred in ids:
                self._preferred_case = ""
            self.vm.set_hand_cases(value, preferred=preferred)
            self.vm.handCaseListLoaded.emit()
            if previous and previous == self.vm.handCaseId:
                self.detail(previous)
            if self._refresh_again:
                self._refresh_again = False
                self.refresh_cases()
        elif name == "detail":
            selected = self.vm.handCaseId
            if self._detail_id == selected:
                self.vm.set_hand_summary(selected, value)
            if selected and (self._detail_id != selected or self._detail_again):
                self._detail_again = False
                self.detail(selected)
        elif name == "import":
            self._preferred_case = value
            self.refresh_cases("已导入案例")
        elif name == "mark":
            self._preferred_case = value or ""
            self.refresh_cases("已标记本回合，可在诊断页导出" if value else "暂时没有可标记的本人回合")
            self.vm.handCaseMarked.emit(value or "")
        elif name == "export":
            self.vm.set_hand_cases(self.vm.handCases, f"已导出 {value.name}")

    @Slot()
    def mark(self):
        if self._closed or self._store is None:
            return
        self._queue_case_command("mark", self._store.mark_async)

    @Slot(str)
    def export(self, case_id):
        if self._closed or self._store is None:
            return
        self._queue_case_command("export", self._store.export_async, case_id, self.exports_dir)

    @Slot(str)
    def detail(self, case_id):
        if self._closed or self._store is None or not case_id:
            return
        if "detail" in self._pending_commands:
            self._detail_again = True
            return
        self._detail_id = case_id
        self._queue_case_command("detail", self._store.detail_async, case_id)

    @Slot(str)
    def import_case(self, path):
        if not self._closed and self._store is not None and path:
            self._queue_case_command("import", self._store.import_async, Path(path))

    @Slot()
    def start_batch(self):
        if self._closed or self._store is None or self.vm.handBatchBusy:
            return
        ids = tuple(row["id"] for row in self.vm.handCases)
        if not ids:
            self.vm.set_batch_result(False, {"message": "暂无可复算的案例", "rows": []})
            return
        store = self._store
        self._batch_cancel = Event()
        self.vm.set_batch_result(True, {"message": "正在准备历史案例", "rows": []})

        def work():
            try:
                from guance.application.case_batch import recompute_cases
                from guance.infrastructure.case_archive import read_case_bytes

                def load_case(case_id):
                    data = store.portable_async(str(case_id)).result()
                    return read_case_bytes(data)

                result = recompute_cases(ids, bundle=self._bundle, cancel=self._batch_cancel,
                                         load_archive=load_case,
                                         progress=lambda item: self._batchStatus.emit(True, item.to_dict()))
            except Exception:
                result = {"message": "复算中断，请检查本地模型和案例", "rows": [], "status": "failed"}
            self._batchStatus.emit(False, result)

        self._batch_thread = Thread(target=work, name="Guance historical review", daemon=True)
        self._batch_thread.start()

    @Slot(bool, object)
    def _batch_update(self, busy, value):
        if not self._closed:
            self.vm.set_batch_result(busy, value)

    @Slot()
    def cancel_batch(self):
        self._batch_cancel.set()

    @Slot()
    def close(self):
        if self._closed:
            return
        self._invalidate("closed")
        self._closed = True
        self._batch_cancel.set()
        try:
            self.presenter.close()
        finally:
            if self._batch_thread is not None:
                self._batch_thread.join(timeout=1.5)
            if self._store is not None:
                self._store.close()
