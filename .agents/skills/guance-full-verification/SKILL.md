---
name: guance-full-verification
description: >-
  Guance end-to-end verification and release acceptance workflow (L0-L7 across
  quick/standard/release tiers): static gates, vendor manifest check, protocol/domain/SQLite
  tests, DanKS V3 ONNX + Torch-blocked isolation tests, vision/capture/integration with Qt
  process isolation, QML offscreen visual audit, danks-onnx packaging, pure isolated frozen
  Guance.exe verification, and Phase 8 closure audit. Activate whenever the user asks to
  run full verification, regression testing, or pre-release acceptance after major changes.
---

# Guance Full Verification Skill

Follow the canonical playbook in `docs/FULL_VERIFICATION_WORKFLOW.md` strictly whenever performing full regression testing or pre-release acceptance on `d:\project\guance`.

## Quick Dispatch Rules
1. **Confirm tier** from the user request:
   - `quick`: L0 + L1 + L2 core + touched L3/L4 layers.
   - `standard` (default after major code changes): L0 + L1 + L2 (full + Torch-blocked `sys.meta_path`) + L3 (all 3 batches) + L4 (incl. offscreen PNG visual audit if QML/Theme/ViewModel changed) + L5-A packaging tests.
   - `release` (pre-release / packaging / runtime changes): ALL layers L0 through L7, including fresh `danks-onnx` build (or current candidate `release/Guance` audit), pure isolated frozen `Guance.exe` E2E verification (`--version`, `--frozen-smoke` with all `module_guards == False`, `--exit-after 1.5`, `mitmdump`, `--model-worker` with `GUANCE_DANKS_NATIVE=1` Lead/Follow parity vs PyTorch, Torch-free `.onnx` `build_bundle` import loop), and Phase 8 no-capture closure audit (`pe`/`qt`/`crt` zero duplicates/`privacy`/`license`).
2. **Environment**: Always use `C:\Users\yhx\AppData\Local\Programs\Python\Python312\python.exe` in Windows PowerShell 5.1 (`;` instead of `&&`/`||`).
3. **Mandatory isolation**:
   - Run `tests/integration/test_autoplay_bridge.py` in its own subprocess separate from non-Qt suites.
   - Run Torch-blocked `sys.meta_path` isolation in its own subprocess and assert `"torch" not in sys.modules`.
   - Run frozen `Guance.exe` checks with stripped `PYTHONPATH`, `PATH=C:\Windows\System32;C:\Windows`, and a temporary `GUANCE_DATA_DIR`, cleaning up all temporary artifacts afterward.
4. **Known optional-artifact excludes (do NOT expand)**:
   - `tests/domain/test_declaration_fixture_identity.py`
   - `tests/integration/test_phase5_offline_acceptance.py`
   - `tests/architecture/test_marvel_v2_phase5_boundaries.py`
   Every other failure is a real blocker and must be reported/fixed — never weaken assertions or hide failures.
5. **Final output**: Record exact commands, counts, timings, sizes, and remaining risks in the standardized table from Section 5 of `docs/FULL_VERIFICATION_WORKFLOW.md` and update `docs/agent/STATE.md` when completing a tracked milestone.
