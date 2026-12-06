"""Qt- and OpenCV-free value objects and ports for vision and window-input adapters.

Keeping these data structures in ``guance.ports`` allows ``application``,
``infrastructure``, and ``presentation`` to share exact shapes without
inverted ``infrastructure -> application`` or ``application -> infrastructure``
imports.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

Box = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True)
class Venue:
    name: str
    ticket: int
    cap: int
    base_score: int


@dataclass(frozen=True, slots=True)
class Scene:
    kind: str
    button: Box | None = None
    venue: Venue | None = None
    room_name: str = ""
    base_score: int | None = None
    reason: str = ""
    switch_button: Box | None = None


@dataclass(frozen=True, slots=True)
class WindowRef:
    hwnd: int
    pid: int
    rect: Box
    dpi: int
    generation: int


@dataclass(frozen=True, slots=True)
class FrameObservation:
    window: WindowRef
    seq: int
    captured_at: float
    size: tuple[int, int]
    scene: Scene


@dataclass(frozen=True, slots=True)
class DispatchResult:
    status: str
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ActionButtons:
    """Detected action button boxes in native window coordinates (half-open)."""

    play_box: Box | None = None
    play_enabled: bool = False
    pass_box: Box | None = None
    pass_enabled: bool = False
    no_double_box: Box | None = None
    no_double_enabled: bool = False
    layout: str = "none"  # "lead", "follow", "forced_pass", "double", or "none"
    double_box: Box | None = None
    double_enabled: bool = False
    double_guard_reason: str = ""

    @property
    def visible(self) -> bool:
        return self.layout != "none"


@dataclass(frozen=True, slots=True)
class VisibleCard:
    face: str
    raised: bool
    # Native frame coordinates, right and bottom excluded.
    corner: Box

    @property
    def printed(self) -> str:
        return self.face.removesuffix("*")


@dataclass(frozen=True, slots=True)
class HandReading:
    cards: tuple[VisibleCard, ...] = ()
    wait_reason: str = ""

    @property
    def readable(self) -> bool:
        return bool(self.cards) and not self.wait_reason


@dataclass(frozen=True, slots=True)
class SelectionCheck:
    status: str
    target_slots: tuple[int, ...] = ()
    missing: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()


class HandReaderPort(Protocol):
    def read(self, rgb) -> HandReading: ...


class PlayButtonDetectorPort(Protocol):
    def detect(self, rgb) -> ActionButtons: ...


class SettlementDetectorPort(Protocol):
    def detect(self, rgb) -> Scene: ...
    def detect_for_autoplay(self, rgb, *, cursor_pos: tuple[int, int] | None = None) -> Scene: ...


__all__ = [
    "ActionButtons",
    "Box",
    "DispatchResult",
    "FrameObservation",
    "HandReaderPort",
    "HandReading",
    "PlayButtonDetectorPort",
    "Scene",
    "SelectionCheck",
    "SettlementDetectorPort",
    "Venue",
    "VisibleCard",
    "WindowRef",
]
