"""Presentation-only QQuickWindow with synchronous native resize intent."""
from __future__ import annotations

from PySide6.QtCore import Property, Signal, Slot
from PySide6.QtGui import QCloseEvent
from PySide6.QtQml import QmlElement
from PySide6.QtQuick import QQuickWindow

QML_IMPORT_NAME = "Guance.Presentation"
QML_IMPORT_MAJOR_VERSION = 1


@QmlElement
class FloatingWindow(QQuickWindow):
    """Keep direct Python resize calls distinguishable from QML fit changes."""

    closeRequested = Signal()
    sizeModeChanged = Signal()
    nativeGeometryChanged = Signal()
    allowCloseChanged = Signal()

    def __init__(self, parent: QQuickWindow | None = None) -> None:
        super().__init__(parent)
        self._size_mode = "fit"
        self._allow_close = False

    def _get_allow_close(self) -> bool:
        return self._allow_close

    def _set_allow_close(self, value: bool) -> None:
        flag = bool(value)
        if flag == self._allow_close:
            return
        self._allow_close = flag
        self.allowCloseChanged.emit()

    allowClose = Property(bool, _get_allow_close, _set_allow_close, notify=allowCloseChanged)

    def _get_size_mode(self) -> str:
        return self._size_mode

    def _set_size_mode(self, value: str) -> None:
        value = str(value)
        if value not in {"fit", "manual"} or value == self._size_mode:
            return
        self._size_mode = value
        self.sizeModeChanged.emit()

    sizeMode = Property(str, _get_size_mode, _set_size_mode, notify=sizeModeChanged)
    nativeWidth = Property(int, lambda self: int(self.width()), notify=nativeGeometryChanged)
    nativeHeight = Property(int, lambda self: int(self.height()), notify=nativeGeometryChanged)

    def _mark_manual_native_resize(self) -> None:
        if self.isVisible() and not bool(self.property("applyingGeometry")) and not bool(self.property("restoringLayout")):
            self._set_size_mode("manual")
            self.setProperty("layoutDirty", True)
        self.nativeGeometryChanged.emit()

    @Slot(int)
    def setWidth(self, value: int) -> None:
        super().setWidth(value)
        self._mark_manual_native_resize()

    @Slot(int)
    def setHeight(self, value: int) -> None:
        super().setHeight(value)
        self._mark_manual_native_resize()

    def showEvent(self, event) -> None:
        if self.transientParent() is not None:
            self.setTransientParent(None)
        super().showEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._allow_close or not self.isVisible():
            event.accept()
            return
        self.closeRequested.emit()
        event.ignore()
