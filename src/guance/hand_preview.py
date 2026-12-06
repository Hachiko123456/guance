"""Standalone read-only hand review. Run with python -m guance.hand_preview."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
from time import monotonic

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from guance.application.hand_review import (
    HandReading,
    StableHand,
    check_selection,
    check_candidate,
    printed_face,
)
from guance.contracts import (
    CanonicalPublicGameView,
    DeclaredFacts,
    decode_canonical_advice,
    validate_advice_for_view,
)
from guance.infrastructure.vision.hand import HandReader
from guance.infrastructure.vision.window import GameWindowSource, image_rgb

REASONS = {
    "confirming_hand": "正在复核新牌位",
    "waiting_table": "等待清晰的牌桌画面",
    "waiting_hand": "等待本人手牌",
    "unstable_layout": "牌位未能完整定位，等待稳定画面",
    "hand_obscured": "手牌区域被遮挡，等待恢复",
    "uncertain_corner": "部分牌角不清晰，等待恢复",
    "inconsistent_hand": "可见牌面数量异常",
    "waiting_window": "等待大掼蛋窗口",
    "ambiguous_window": "检测到多个大掼蛋窗口，请保留一个",
    "waiting_frame": "等待游戏窗口画面",
    "capture_error": "取帧失败，正在重新连接",
    "resizing": "窗口尺寸变化，正在重新定位",
    "paused": "已暂停窗口预览",
    "unavailable_window": "等待游戏窗口恢复显示",
}
SUITS = {"S": "♠", "H": "♥", "C": "♣", "D": "♦"}


def face_text(face):
    base = face.removesuffix("*")
    if base in ("RJ", "BJ"):
        return "大王" if base == "RJ" else "小王"
    return base[:-1] + SUITS[base[-1]] + ("级" if face.endswith("*") else "")


def display_faces(faces):
    counts = Counter(faces)
    return "  ".join(face_text(f) + (f" ×{n}" if n > 1 else "") for f, n in counts.items())


def parse_target(value):
    text = value.strip().upper()
    if not text:
        return None
    if text in ("空选", "过牌", "PASS"):
        return ()
    for word, suit in (
        ("黑桃", "S"),
        ("红桃", "H"),
        ("梅花", "C"),
        ("方块", "D"),
        ("♠", "S"),
        ("♥", "H"),
        ("♣", "C"),
        ("♦", "D"),
    ):
        text = text.replace(word, suit)
    faces = []
    for tok in re.split(r"[\s,，、]+", text):
        if tok in ("大王", "RJ", "小王", "BJ"):
            faces.append("RJ" if tok in ("大王", "RJ") else "BJ")
            continue
        match = re.fullmatch(r"(10|[2-9AJQK])([SCHD])\*?|([SCHD])(10|[2-9AJQK])", tok)
        if not match:
            raise ValueError("每张牌需有点数和花色，例如 Q♠ 或 方块10")
        a, b, c, d = match.groups()
        faces.append(a + b if a else d + c)
    if len(faces) > 27 or max(Counter(faces).values(), default=0) > 2:
        raise ValueError("请核对目标牌张数，同面牌最多两张")
    return tuple(faces)


def load_targets(path):
    if path.stat().st_size > 2_000_000:
        raise ValueError("候选文件过大")
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("view"), dict)
        or not isinstance(data.get("result"), dict)
    ):
        raise ValueError("文件需要包含 view 和 result")
    view = CanonicalPublicGameView.from_dict(data["view"])
    result = decode_canonical_advice(data["result"])
    if (
        result.provider != "danks_v3"
        or result.status != "ready"
        or result.key != view.key
        or not result.candidates
    ):
        raise ValueError("需要同一局面版本的有效 DanKS 候选")
    declared = data.get("declared_facts")
    if declared is not None and not isinstance(declared, dict):
        raise ValueError("declared_facts 需要是对象")
    facts = DeclaredFacts.from_dict(declared) if declared is not None else None
    validate_advice_for_view(view, result, declared_facts=facts)
    return view, tuple(result.candidates)


class HandStrip(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(116)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.pixmap = QPixmap()
        self.boxes = ()
        self.targets = ()

    def set_hand(self, rgb, reading):
        if not reading.readable:
            self.pixmap = QPixmap()
            self.boxes = ()
        else:
            height, width = rgb.shape[:2]
            boxes = [c.corner for c in reading.cards]
            left = max(0, min(b[0] for b in boxes) - 4)
            top = max(0, min(b[1] for b in boxes) - 5)
            right = min(width, max(b[2] for b in boxes) + 5)
            bottom = min(height, max(b[3] for b in boxes) + 5)
            pixels = rgb[top:bottom, left:right].copy()
            image = QImage(
                pixels.data,
                right - left,
                bottom - top,
                pixels.strides[0],
                QImage.Format.Format_RGB888,
            )
            self.pixmap = QPixmap.fromImage(image.copy())
            self.boxes = tuple(
                (QRectF(x - left, y - top, r - x, b - y), c.raised)
                for (x, y, r, b), c in zip(boxes, reading.cards)
            )
        self.targets = ()
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#eff4f5"))
        if self.pixmap.isNull():
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        w, h = self.pixmap.width(), self.pixmap.height()
        scale = min((self.width() - 12) / w, (self.height() - 12) / h, 2.5)
        painter.translate((self.width() - scale * w) / 2, (self.height() - scale * h) / 2)
        painter.scale(scale, scale)
        painter.drawPixmap(0, 0, self.pixmap)
        for i, (box, raised) in enumerate(self.boxes):
            if i in self.targets:
                pen = QPen(QColor("#1555be"), 2.2 / scale, Qt.PenStyle.DashLine)
                painter.setPen(pen)
                painter.drawRect(box.adjusted(-2, -2, 2, 2))
            if raised:
                painter.setPen(QPen(QColor("#008052"), 2.4 / scale))
                painter.drawRect(box)


class ReviewWindow(QWidget):
    processed = Signal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("掼策 · 手牌核对")
        self.resize(650, 365)
        self.setMinimumWidth(345)
        self.reader = HandReader()
        self.stability = StableHand()
        self.last_check = None
        self.last_frame_size = None
        self.source = GameWindowSource(self)
        self.source.frame.connect(self.show_frame)
        self.source.waiting.connect(self.source_wait)
        self.reading = HandReading(wait_reason="waiting_window")
        self.candidate_view = None
        self.advice_choices = ()
        self.target_error = ""
        self.live = False
        self.origin = ""
        self.strip = HandStrip()
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setStyleSheet("font-size: 17px; font-weight: 600")
        self.selected = QLabel()
        self.selected.setWordWrap(True)
        self.feedback = QLabel()
        self.feedback.setWordWrap(True)
        self.feedback.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.target = QLineEdit()
        self.target.setMaxLength(210)
        self.target.setPlaceholderText("目标牌，例如 Q♠ 或 大王 大王")
        self.target.textEdited.connect(self.manual_target)
        self.combo = QComboBox()
        self.combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.combo.setVisible(False)
        self.combo.currentIndexChanged.connect(self.choose_candidate)
        self.toggle = QPushButton("连接游戏窗口")
        self.toggle.clicked.connect(self.toggle_live)
        open_frame = QPushButton("打开图片")
        open_frame.clicked.connect(self.open_image)
        open_model = QPushButton("载入候选")
        open_model.clicked.connect(self.open_model)
        toolbar = QHBoxLayout()
        for b in (self.toggle, open_frame, open_model):
            toolbar.addWidget(b)
        toolbar.addStretch()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(9)
        layout.addLayout(toolbar)
        layout.addWidget(self.status)
        layout.addWidget(self.strip, 1)
        layout.addWidget(self.selected)
        target_line = QHBoxLayout()
        target_line.addWidget(QLabel("目标"))
        target_line.addWidget(self.combo)
        target_line.addWidget(self.target, 1)
        layout.addLayout(target_line)
        layout.addWidget(self.feedback)
        self.setStyleSheet(
            "QWidget {font-family:'Microsoft YaHei UI'; font-size:14px} "
            "QPushButton,QLineEdit,QComboBox {padding:5px 8px} "
        )
        self.show_wait("waiting_window")

    def source_wait(self, reason):
        self.stability.reset()
        self.show_wait(reason)

    def start_live(self):
        self.stability.reset()
        self.origin = "实时窗口"
        self.live = True
        self.toggle.setText("暂停预览")
        self.show_wait("waiting_frame")
        self.source.start()

    def toggle_live(self):
        if self.live:
            self.source.stop()
            self.live = False
            self.toggle.setText("连接游戏窗口")
            self.show_wait("paused")
        else:
            self.start_live()

    def open_image(self):
        file, _ = QFileDialog.getOpenFileName(
            self, "选择完整窗口图片", "", "图片 (*.png *.jpg *.jpeg *.bmp)"
        )
        if file:
            self.load_image(file)

    def load_image(self, file):
        self.stability.reset()
        self.source.stop()
        self.live = False
        self.toggle.setText("连接游戏窗口")
        self.origin = Path(file).name
        img = QImage(str(file))
        if img.isNull():
            self.show_wait("图片读取失败")
            return
        self.show_frame(image_rgb(img))

    def open_model(self):
        file, _ = QFileDialog.getOpenFileName(self, "载入本地 DanKS 候选", "", "JSON (*.json)")
        if file:
            self.load_model(file)

    def load_model(self, file):
        try:
            view, choices = load_targets(Path(file))
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.target_error = "候选文件不可用 · " + str(error)[:160]
            self.candidate_view = None
            self.advice_choices = ()
            self.combo.clear()
            self.combo.hide()
            self.target.clear()
            self.update_match()
            return
        self.target_error = ""
        self.candidate_view = view
        self.advice_choices = choices
        self.combo.blockSignals(True)
        self.combo.clear()
        for c in choices:
            text = "过牌" if not c.cards else " ".join(face_text(printed_face(i)) for i in c.cards)
            self.combo.addItem(f"文件候选 {c.rank}", text)
        self.combo.blockSignals(False)
        self.combo.show()
        self.choose_candidate(0)

    def choose_candidate(self, index):
        if index >= 0:
            self.target.setText(str(self.combo.itemData(index)))
            self.update_match()

    def manual_target(self, _):
        self.target_error = ""
        self.candidate_view = None
        self.advice_choices = ()
        self.combo.hide()
        self.update_match()

    def show_wait(self, reason):
        self.last_check = None
        self.reading = HandReading(wait_reason=reason)
        self.strip.set_hand(None, self.reading)
        self.status.setText(
            (self.origin + " · " if self.origin else "") + REASONS.get(reason, reason)
        )
        self.selected.setText("")
        self.update_match()

    def show_frame(self, rgb):
        self.last_frame_size = (rgb.shape[1], rgb.shape[0])
        reading = self.reader.read(rgb)
        if self.live:
            reading = self.stability.observe(reading)
        if not reading.readable:
            self.show_wait(reading.wait_reason)
            self.processed.emit()
            return
        self.reading = reading
        self.strip.set_hand(rgb, reading)
        self.status.setText(f"{self.origin} · 手牌 {len(reading.cards)} 张")
        raised = [(i + 1, c.face) for i, c in enumerate(reading.cards) if c.raised]
        self.selected.setText(
            "已选 " + ("  ".join(f"{n}号 {face_text(f)}" for n, f in raised) if raised else "0 张")
        )
        self.update_match()
        self.processed.emit()

    def update_match(self):
        self.last_check = None
        self.strip.targets = ()
        self.strip.update()
        if self.target_error:
            self.feedback.setText(self.target_error)
            return
        try:
            target = parse_target(self.target.text())
        except ValueError as error:
            self.target_error = str(error)
            self.feedback.setText(self.target_error)
            return
        if not self.reading.readable:
            self.feedback.setText("等待可核对的完整手牌")
            return
        if target is None:
            self.feedback.setText("绿框标记已抬起的牌")
            return
        if self.candidate_view is not None and self.combo.currentIndex() >= 0:
            check = check_candidate(
                self.reading, self.advice_choices[self.combo.currentIndex()], self.candidate_view
            )
        else:
            check = check_selection(self.reading, target)
        self.last_check = check
        self.strip.targets = check.target_slots
        self.strip.update()
        if check.status == "hand_changed":
            message = "当前手牌与候选来源的手牌不一致"
        elif check.status == "target_unavailable":
            message = "手牌中缺少 " + display_faces(check.missing)
        elif check.status == "match":
            message = "选牌一致" if target else "空选一致"
        else:
            parts = []
            if check.extra:
                parts.append("多选 " + display_faces(check.extra))
            if check.missing:
                parts.append("缺选 " + display_faces(check.missing))
            message = " · ".join(parts)
        if check.target_slots:
            message += "    目标牌位 " + "、".join(str(i + 1) for i in check.target_slots)
        self.feedback.setText(message)

    def closeEvent(self, event):
        self.source.stop()
        super().closeEvent(event)


def write_check_report(app, window, image_file, destination):
    """Bounded check through the same viewer and capture path as the desktop app."""
    frames = 0
    started = monotonic()

    def observed():
        nonlocal frames
        frames += 1
        if frames >= 3 and window.reading.wait_reason != "confirming_hand":
            app.quit()

    if image_file:
        window.load_image(image_file)
        frames = int(window.last_frame_size is not None)
    else:
        window.processed.connect(observed)
        timeout = QTimer()
        timeout.setSingleShot(True)
        timeout.timeout.connect(app.quit)
        timeout.start(8000)
        QTimer.singleShot(0, window.start_live)
        app.exec()
        timeout.stop()
    window.source.stop()
    read = window.reading
    payload = {
        "source": "image" if image_file else "window",
        "frame_count": frames,
        "frame_size": window.last_frame_size,
        "elapsed_seconds": round(monotonic() - started, 3),
        "wait_reason": read.wait_reason,
        "faces": [c.face for c in read.cards],
        "selected_slots_1based": [i + 1 for i, c in enumerate(read.cards) if c.raised],
        "target_slots_1based": [i + 1 for i in window.strip.targets],
        "comparison": window.last_check.status if window.last_check else None,
        "missing": list(window.last_check.missing) if window.last_check else [],
        "extra": list(window.last_check.extra) if window.last_check else [],
        "feedback": window.feedback.text(),
        "target_error": window.target_error or None,
    }
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return 0 if frames and not window.target_error else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="掼策只读手牌核对")
    parser.add_argument("--image", help="打开已有完整窗口图片")
    parser.add_argument("--target", default="", help="可见目标牌，以空格分开")
    parser.add_argument("--candidate-file", help="含 view、result 的本地建议 JSON")
    parser.add_argument("--report", type=Path, help="将本次只读核对结果写入 JSON 后退出")
    args = parser.parse_args(argv)
    app = QApplication.instance() or QApplication([])
    window = ReviewWindow()
    window.target.setText(args.target)
    if args.candidate_file:
        window.load_model(args.candidate_file)
    if args.report:
        return write_check_report(app, window, args.image, args.report)
    if args.image:
        window.load_image(args.image)
    else:
        QTimer.singleShot(0, window.start_live)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
