# -*- mode: python ; coding: utf-8 -*-
"""Build the standalone window-only hand review tool."""
from pathlib import Path

root = Path(SPECPATH)
glyphs = root / "src/guance/infrastructure/vision/hand_glyphs.json"
a = Analysis(
    [str(root / "src/guance/hand_preview.py")],
    pathex=[str(root / "src")],
    datas=[(str(glyphs), "guance/infrastructure/vision")],
    excludes=["torch", "tensorflow", "matplotlib", "scipy", "pandas", "IPython",
              "PyQt5", "PyQt6", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtWebEngineCore"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, a.binaries, a.datas, [],
    name="掼策手牌核对", icon=str(root / "app.ico"), console=False, upx=False,
)
