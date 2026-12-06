---
name: guance-qml-ui
description: >-
  Guance PySide6/QtQuick (QML) Design System, minimalist dark tactical HUD guidelines,
  PyInstaller QML whitelist guardrails, objectName test contracts, and offscreen Qt
  screenshot verification workflow. Activate whenever designing, modifying, or auditing
  Guance QML views, Theme tokens, card faces, charts, or ViewModel presentation bindings.
---

# Guance QML UI Design System & Engineering Skill

This skill governs all UI design and implementation work under `src/guance/presentation/qml/`.

## 1. Visual Identity: Style A — Modern Dark Tactical HUD (Minimalist & Eye-Friendly)

Guance sits docked beside WeChat Daguandan (`520–600px` side panel or stacked bottom bar, Windows 10/11 100%–200% DPI). Every pixel must reduce cognitive load during live play.

### Core Principles
1. **Single Visual Hero on Assistant Page**: The primary play recommendation (`mainAdvicePanel`) is the unmistakable focal point. Secondary options, trick history, and telemetry stay compact or collapsed by default.
2. **Layered Surfaces Over Harsh Borders**: Distinguish elevation with subtle luminance shifts (`canvas → panel → panelElevated / inset`) and hairline borders (`line`, `lineSubtle`) rather than loud `1px` boxes everywhere.
3. **Calm Dark Default + Complete Light Support**: Default to `dark` (`Theme.dark === true`) with full support for `light` and `system`. Never hardcode light-only or dark-only text colors outside `Theme` (except physical poker card faces and gold/silver/bronze rank medals).
4. **Honest Data Semantics**:
   - Never display hidden opponent hands.
   - Never label policy logits / path scores as "胜率" (win rate); always use `策略分（非胜率）` or relative preference bars.
   - Use tabular / clean numeric hierarchy for counters, win rates, grade deltas, and latencies.

### Canonical Color Tokens (`Theme.qml`)
| Token | Dark (Default HUD) | Light (Crisp Desktop) | Semantic Role |
| :--- | :--- | :--- | :--- |
| `canvas` | `#0E1419` | `#F2F5F8` | Window backdrop |
| `panel` | `#151E26` | `#FFFFFF` | Primary card surface |
| `panelElevated` | `#1A252F` | `#F8FAFC` | Raised card / header / popup |
| `inset` | `#1C2731` | `#EEF2F6` | Secondary tile / input / inactive pill |
| `surfaceHover` | `#23313E` | `#E4EBF1` | Interactive hover surface |
| `line` | `#253441` | `#DCE4EC` | Standard card hairline |
| `lineSubtle` | `#1D2A35` | `#EAEFF4` | Inner divider |
| `ink` | `#EDF3F7` | `#13222C` | Primary text |
| `muted` | `#90A4B4` | `#5A6F7D` | Secondary labels |
| `faint` | `#607687` | `#7E92A0` | Tertiary hints & timestamps |
| `accent` | `#2EE6B8` | `#0A8470` | Active turn, primary CTA, emerald focus |
| `accentSoft` | `#12332E` | `#E3F5F0` | Active highlight fill |
| `accentText` | `#06241F` | `#FFFFFF` | Text on solid `accent` |
| `amber` | `#F2B950` | `#A6731E` | Wild cards, level badge, pause warnings |
| `amberSoft` | `#322816` | `#FDF3E0` | Warning/pause surface |
| `danger` | `#F26D6D` | `#C9423B` | Errors, low-card alarm (`≤2`), losses |
| `dangerSoft` | `#361E23` | `#FCECEC` | Error banner / loss chip |
| `heroStart` / `heroEnd` | `#10322E` / `#15222C` | `#103833` / `#172B36` | Primary advice Hero gradient |

### Scale & Geometry Tokens
- **Radii**: `radiusSm: 6`, `radiusMd: 10`, `radiusLg: 14`, `radiusPill: 999`. Never invent arbitrary radii.
- **Spacing**: `spaceXs: 4`, `spaceSm: 8`, `spaceMd: 12`, `spaceLg: 16`.
- **Typography**: `family: "Microsoft YaHei UI"`, `monoFamily: "Cascadia Mono"` (graceful fallback), sizes `11 / 12 / 13 / 15 / 17 / 22`.

### Poker Card Design (`CardFace.qml`)
- Warm ivory gradient (`#FFFDF9 → #F4EFE6`) with crisp corner rank + suit stack top-left and soft large suit watermark bottom-right.
- Red suits (`♥ ♦`, `大王`): `#C93B3B`; black suits (`♠ ♣`, `小王`): `#1C2A35`.
- Wild card (红桃级牌 `wild: true`): amber-gold border (`#E5A93B`), subtle warm tint, and compact `配` corner badge.
- Support `highlighted: true` (slight upward lift + emerald glow border) so vector hand strips visually mirror the selected recommendation.

## 2. PyInstaller & QML Module Whitelist Guardrails

`Guance.spec` deliberately ships only a strict subset of Qt6 QML plugins:
- **ALLOWED**: `QtQuick`, `QtQuick.Controls`, `QtQuick.Controls.Basic`, `QtQuick.Layouts`, `QtQuick.Templates`, `QtQuick.Window`, `Qt.labs.platform`, `Guance.Presentation 1.0`, and built-in `Canvas`.
- **FORBIDDEN**: `QtQuick.Effects`, `QtQuick.Shapes`, `QtCharts`, `QtGraphs`, `QtSvg`, `Qt5Compat.GraphicalEffects`.

All sparklines, progress bars, distribution bars, and glow effects must be built using `Rectangle`, `Gradient`, `Canvas`, `Behavior`, and `NumberAnimation`/`ColorAnimation`.

## 3. Defensive ViewModel Bindings & Test Contracts

1. **FakeViewModel compatibility**: `tests/ui_acceptance/conftest.py` loads `Main.qml` against a minimal `FakeViewModel`. Any newly added optional property or slot MUST be accessed defensively:
   - Properties: `(viewModel && viewModel.leadActionSummary) ? viewModel.leadActionSummary : ""`
   - Slots: `if (viewModel && typeof viewModel.request_open_autoplay_incidents === "function") viewModel.request_open_autoplay_incidents()`
2. **Preserve all automated `objectName` hooks**: Never rename or delete existing `objectName` attributes tested across `tests/presentation/`, `tests/ui_acceptance/`, and `tests/integration/` (including `mainAdvicePanel`, `visibleAdviceCandidates`, `displayHandFlow`, `mainCardCounter`, `cardCounterGrid`, `cardCounterTotal`, `gameOverviewSeats`, `autoplayBar`, `autoplayToggleButton`, `autoplayModeMenuButton`, `autoplayStatusText`, `floatingAdviceWindow`, `floatingButton`, `floatingCardCounter`, `floatingRecentPlayGrid`, `modelSelectorCombo`, `catalogList`, `debugCaptureSwitch`, `diagnosticsList`, `winStatsMiniBar`, `statsPage`, etc.).
3. **Preserve literal QML source checks**:
   - `SeatPlayRows.qml` must keep `modelData.finishRank === 4 ? Theme.ink : "#17202A"`.
   - `AssistantPage.qml` must keep `objectName: "floatingButton"` and `onClicked: page.floatingRequested()`.
   - `Main.qml` must keep `onFloatingRequested: window.showFloatingWindow()`, `function onFloatingVisibleChanged()`, and `floatingWindow.show()`.

## 4. Mandatory Verification Workflow

After any QML or presentation change:
1. Run offscreen Qt rendering script capturing PNGs for:
   - Assistant (idle, active turn with wild claim & candidates, autoplay paused) in **dark** and **light** at `560×840` and narrow `420×640`.
   - Stats (populated with trend, 6-tier bars, match table, model comparison, telemetry + top pauses) in **dark** and **light**.
   - Settings & Diagnostics & Floating HUD in **dark** and **light**.
2. Inspect every rendered PNG visually (`read_file`) to confirm zero text clipping, zero overlap, balanced contrast, and clear visual hierarchy.
3. Run Qt presentation, UI acceptance, and integration tests plus `--frozen-smoke` and `--exit-after 2.5`.
