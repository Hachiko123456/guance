# Guance Project Coordination

## Project

Guance is a Windows 10/11 desktop application for local Daguandan state capture, safe state reconstruction, and FableDan recommendations. This repository is a new implementation; do not copy the legacy GUI wholesale.

## Ownership for the current workflow

- The current main agent is the only writer unless the user explicitly requests a different workflow in the current message.
- The current main agent performs authorized production, test, documentation, evidence, and review work sequentially.
- Preserve unrelated user changes. Keep business logic out of QML and platform/process code out of the domain layer.

## Safety and product boundaries

- Automatic game input is restricted to explicitly user-enabled operations in the user's authorized evaluation environment (both default-off on every launch):
  1. Settlement rematch: once the user enables an explicitly confirmed classic venue and terms for this run (with immediate stop on hotkey `F9`, manual mouse movement, or window loss), the live settlement screen's verified “再来一局” button may be clicked once per settled game.
  2. Controlled evaluation auto-play: once the user enables auto-play for this run (with immediate stop on hotkey `F9`, held mouse/keyboard input, window loss, or switching foreground focus to any external window; focusing Guance's own control window holds safely in `waiting_foreground` without sending input and returns focus to the live game window when end-of-game graceful stop is armed; unattended sibling `WeChatAppEx.exe` (`Chrome_WidgetWin_0`, non-`WS_EX_TOPMOST`) focus steals may return focus to the verified live game window under six hard gates — strict host whitelist, unattended physical-input/park-position verification, non-topmost check, 1/game & 1/10-min circuit breaker, `SetForegroundWindow` + `WindowFromPoint` hit-test verification, and fresh-frame visual re-verification — failing closed immediately on any human input, occlusion, or refusal; passive mouse cursor movement alone does not pause auto-play, and if the cursor drifts during pre-click hover it re-centers onto the verified target once before clicking), verified normal classic-room turns may select cards and submit verified “出牌” or legal “不出” via `SendInput` after hand-slot verification, may handle pre-play doubling at most once per game according to the user-selected doubling mode (defaulting to `selective_2x`, with `always_no_double`, `selective_2x_dry_run`, and `manual` selectable; under `always_no_double` and `selective_2x_dry_run` clicking verified “不加倍”, and under `selective_2x` clicking the verified orange left-zone “加倍x2” button after 2-frame coordinate stability and four-layer anti-“超级加倍x4” verification only when the confirmed 27-card non-exchange classic-room opening hand meets the deterministic Formula-A threshold, failing closed to verified “不加倍” on any ambiguity, grey/disabled state, tribute/return exchange, or unstable coordinates, and never clicking “超级加倍x4”), and when continuous auto-play mode is enabled may dismiss up to 3 verified post-settlement ad-offer or bean-recharge promo modals per settled game via their isolated top-right white `×` close button (with ≥0.8 s animation cooldown and an anti-stuck cap of at most 2 clicks on the same modal position; never any ad, reward, purchase, or recharge CTA) and click the verified live settlement “换桌” button (at most once per settled game, plus at most one bounded retry per settled game — either after a triggered verified promo modal is cleanly dismissed, or if after ≥5 s the game still remains on the same verified settlement screen with ≥1 s coordinate stability and no new deal); ambiguous states (tribute/return, stacked hands, occlusion, unresolved wild-card dialog, or exit/reward/payment-confirmation/bean-shortage/unknown popups) must pause for manual takeover.
- Recommendations are suggestions; only confirmed observed actions mutate state.
- Never silently fall back from the required model in production mode.
- Never log or export cookies, authorization headers, CA private keys, or hidden opponent hands.
- Network capture is for the user's own authorized environment; do not add request replay or traffic modification.

## Validation

Use Python 3.12 x64. Run focused tests first, then the relevant pytest layers. Keep the application importable on non-Windows hosts where possible; Windows-only behavior must have explicit skips/markers.

<!-- GUANCE-CODEX-WORKFLOW:BEGIN -->
## Codex single-main-agent workflow

- By default, including this task, use only the current main agent. Never start a subagent unless the user explicitly requests one in the current message.
- Do not use analyst, architect, implementer, test_engineer, or reviewer child roles under the default workflow.
- Do not set or override a model or reasoning effort in project configuration, prompts, role files, or tool calls. Always inherit the model selected for the current user session.
- The current main agent sequentially owns authorized production, test, documentation, evidence, and final-review writes. Implementation, testing, documentation, and review are separate ordered phases; do not perform concurrent workspace writes.
- Before implementation, maintain a task-specific acceptance mapping from the original request. Record source requirements, prerequisites/input, observable expected results, verification methods, required evidence, and blocking priority. Mark unrun checks pending, then distinguish passed, failed, skipped, and unverified results.
- Completion requires the current main agent to inspect the actual tracked and untracked candidate diff, run the required final tests against the candidate state, and record exact evidence and remaining risks. A prior summary or log is not proof of completion.
- Do not create or use a fork, worktree, cloud task, new task/thread, another main session, or `codex exec` for the default workflow.
- Preserve unrelated user modifications. Never weaken or delete tests, bypass checks, silently downgrade required acceptance, add game input outside the explicit authorizations above, add request replay or traffic modification, or log/export cookies, authorization headers, CA private keys, or hidden opponent hands.
- Use `docs/agent/CONTEXT.md` for verified project entry points and commands when present, and `docs/agent/STATE.md` for the current task, writer, dependencies, evidence, blockers, remaining risks, and next step. Reconcile records with the actual tree after recovery before repeating work.
- Project-local `.codex/config.toml` may disable multi-agent operation only. It must not select a model, provider, reasoning effort, service tier, authentication, MCP, or notification settings.
<!-- GUANCE-CODEX-WORKFLOW:END -->
