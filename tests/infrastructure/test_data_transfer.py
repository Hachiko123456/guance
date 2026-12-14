"""Comprehensive tests for multi-machine one-click dataset export & idempotent import."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import stat
import subprocess
import sys
import zipfile

import pytest

from guance.infrastructure.storage import (
    BUNDLE_SCHEMA,
    BUNDLE_SCHEMA_VERSION,
    DataTransferError,
    DataTransferService,
    SqliteWinStatsStore,
    load_or_create_device_identity,
)
from guance.infrastructure.storage.data_transfer import MAX_ROLLING_BACKUPS


def _make_machine(tmp_path: Path, name: str) -> tuple[Path, SqliteWinStatsStore, DataTransferService]:
    root = tmp_path / name
    data_dir = root / "local_data"
    config_dir = data_dir / "config"
    exports_dir = data_dir / "exports"
    config_dir.mkdir(parents=True, exist_ok=True)
    ident = load_or_create_device_identity(config_dir)
    store = SqliteWinStatsStore(
        db_path=data_dir / "data" / "guance.db",
        device_id=ident.device_id,
        device_name=ident.device_name,
    )
    service = DataTransferService(
        data_dir=data_dir,
        config_dir=config_dir,
        exports_dir=exports_dir,
        store=store,
    )
    service.rename_device(name)
    return data_dir, store, service


def _record_sample_match(
    store: SqliteWinStatsStore,
    *,
    session_id: str,
    game_id: str,
    won: bool = True,
    phase: str = "settled",
    room_tag: str = "classic_master",
    my_bean_delta: int | None = 12000,
    room_ticket: int | None = 3000,
    capture_rel_path: str = "20261207-100000/games/game-0001",
    autoplay_used: bool = False,
    autoplay_plays: int = 0,
    model_id: str = "danks_v3",
) -> None:
    ranks = [1, 3, 2, 4] if won else [3, 1, 4, 2]
    table = {
        "session_id": session_id,
        "game_id": game_id,
        "phase": phase,
        "my_seat": 0,
        "level": 2,
        "finish_ranks_by_seat": ranks,
        "room_tag": room_tag,
        "room_ticket": room_ticket,
        "my_bean_delta": my_bean_delta,
    }
    store.record_from_table(
        table,
        model_id=model_id,
        model_version="v3-onnx",
        room_tag=room_tag,
        autoplay_used=autoplay_used,
        autoplay_plays=autoplay_plays,
        capture_rel_path=capture_rel_path,
    )
    store.record_turn_telemetry(
        session_id=session_id,
        game_id=game_id,
        state_version=1,
        trick=1,
        hand_size=27,
        model_id="danks_v3",
        advice_status="ready",
        top1_kind="Single",
        top1_score=0.88,
        elapsed_ms=14.5,
    )


def _write_capture(data_dir: Path, cap_id: str, frames: str, *, closed: bool = True) -> Path:
    cap_dir = data_dir / "debug" / "captures" / cap_id
    (cap_dir / "games" / "game-0001").mkdir(parents=True, exist_ok=True)
    (cap_dir / "frames.jsonl").write_text(frames, encoding="utf-8")
    (cap_dir / "capture_status.json").write_text(
        json.dumps({"state": "closed" if closed else "recording"}),
        encoding="utf-8",
    )
    (cap_dir / "games" / "game-0001" / "metadata.json").write_text(
        json.dumps({"game_id": "game-0001", "frames": 2}),
        encoding="utf-8",
    )
    return cap_dir


def _write_training(data_dir: Path) -> None:
    ep_dir = data_dir / "training_data" / "episodes"
    man_dir = data_dir / "training_data" / "manifests"
    ep_dir.mkdir(parents=True, exist_ok=True)
    man_dir.mkdir(parents=True, exist_ok=True)
    (ep_dir / "ep-001.jsonl").write_text('{"step":1,"action":"Single"}\n', encoding="utf-8")
    (ep_dir / "ep-empty.jsonl").write_text("", encoding="utf-8")  # must be skipped
    (man_dir / "session-closed.json").write_text(
        json.dumps({"session_id": "s1", "status": "closed"}), encoding="utf-8"
    )
    (man_dir / "session-open.json").write_text(
        json.dumps({"session_id": "s2", "status": "open"}), encoding="utf-8"
    )  # must be skipped


def _build_signed_zip(
    zip_path: Path,
    *,
    source_device_id: str,
    source_device_name: str,
    members: dict[str, bytes],
    capture_origins: dict | None = None,
    bundle_id: str = "bundle-custom-001",
    tamper_member: str | None = None,
) -> Path:
    files_meta = {}
    sums = []
    for arc, data in sorted(members.items()):
        sha = hashlib.sha256(data).hexdigest()
        files_meta[arc] = {"bytes": len(data), "sha256": sha}
        sums.append((sha, arc))
    manifest = {
        "schema": BUNDLE_SCHEMA,
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "bundle_id": bundle_id,
        "mode": "full",
        "created_at": "2026-12-07T00:00:00+00:00",
        "app_version": "0.1.0",
        "db_schema_version": 4,
        "source_device_id": source_device_id,
        "source_device_name": source_device_name,
        "counts": {},
        "capture_origins": capture_origins or {},
        "files": files_meta,
    }
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    sums.append((hashlib.sha256(manifest_bytes).hexdigest(), "manifest.json"))
    sums.sort(key=lambda x: x[1])
    sums_bytes = "".join(f"{sha}  {arc}\n" for sha, arc in sums).encode("utf-8")

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arc, data in sorted(members.items()):
            payload = data + b"TAMPERED" if arc == tamper_member else data
            zf.writestr(arc, payload)
        zf.writestr("manifest.json", manifest_bytes)
        zf.writestr("SHA256SUMS", sums_bytes)
    return zip_path


def test_export_incremental_watermark_active_skip_and_privacy_firewall(tmp_path: Path) -> None:
    data_a, store_a, svc_a = _make_machine(tmp_path, "PC-Alpha")
    try:
        # Plant sensitive local files that MUST NEVER be exported
        (data_a / "config" / "mitmproxy").mkdir(parents=True, exist_ok=True)
        (data_a / "config" / "mitmproxy" / "mitmproxy-ca.pem").write_text(
            "-----BEGIN PRIVATE KEY-----\nSECRET\n", encoding="utf-8"
        )
        (data_a / "config" / "preferences.json").write_text('{"theme":"dark"}', encoding="utf-8")
        (data_a / "logs").mkdir(parents=True, exist_ok=True)
        (data_a / "logs" / "guance.log").write_text("log line\n", encoding="utf-8")

        _record_sample_match(store_a, session_id="desktop-aaa1", game_id="g1")
        _write_capture(data_a, "20261207-100000", '{"frame":1}\n', closed=True)
        active_cap = _write_capture(data_a, "20261207-110000", '{"frame":"live"}\n', closed=False)
        _write_training(data_a)

        svc_a.set_active_capture_dir_provider(lambda: active_cap)

        res1 = svc_a.export_bundle(incremental=True)
        assert res1["ok"] is True
        assert res1["empty"] is False
        assert res1["skipped_active_captures"] == 1
        assert res1["counts"]["matches"] == 1
        assert res1["counts"]["capture_sessions"] == 1
        assert res1["counts"]["training_episodes"] == 1
        assert res1["counts"]["training_manifests"] == 1

        arc1 = Path(res1["archive_path"])
        assert arc1.is_file()
        with zipfile.ZipFile(arc1, "r") as zf:
            names = set(zf.namelist())
        assert "manifest.json" in names
        assert "SHA256SUMS" in names
        assert "training_data/episodes/ep-001.jsonl" in names
        assert "training_data/episodes/ep-empty.jsonl" not in names
        assert "training_data/manifests/session-closed.json" in names
        assert "training_data/manifests/session-open.json" not in names
        # Active capture skipped; sensitive files absent
        assert not any("20261207-110000" in n for n in names)
        assert not any("mitmproxy" in n or "preferences" in n or "device.json" in n or ".pem" in n for n in names)

        # Second incremental export with zero changes -> empty=True, no new file
        res2 = svc_a.export_bundle(incremental=True)
        assert res2["ok"] is True
        assert res2["empty"] is True
        assert "archive_path" not in res2

        # Enrich existing match (e.g., settle/backfill) -> incremental export detects changed fingerprint
        store_a.database.conn.execute(
            "UPDATE matches SET net_bean_delta = 99999 WHERE session_id = ? AND game_id = ?",
            ("desktop-aaa1", "g1"),
        )
        store_a.database.conn.commit()
        res3 = svc_a.export_bundle(incremental=True)
        assert res3["ok"] is True
        assert res3["empty"] is False
        assert res3["counts"]["matches"] == 1
        assert res3["counts"]["capture_sessions"] == 0
        assert res3["counts"]["training_episodes"] == 0
    finally:
        store_a.close()


def test_import_strict_idempotency_default_local_filter_and_rolling_backups(tmp_path: Path) -> None:
    data_a, store_a, svc_a = _make_machine(tmp_path, "PC-Sub1")
    data_b, store_b, svc_b = _make_machine(tmp_path, "PC-Main")
    try:
        _record_sample_match(store_a, session_id="desktop-sub1", game_id="g1", won=True, my_bean_delta=15000)
        _record_sample_match(store_a, session_id="desktop-sub1", game_id="g2", won=False, my_bean_delta=-8000)
        _write_capture(data_a, "20261207-100000", '{"frame":1}\n{"frame":2}\n', closed=True)
        _write_training(data_a)
        exp = svc_a.export_bundle(incremental=False)
        bundle = Path(exp["archive_path"])

        # PC-Main already has 1 local match
        _record_sample_match(store_b, session_id="desktop-main1", game_id="m1", won=True, my_bean_delta=5000)

        # First import into PC-Main
        imp1 = svc_b.import_bundle(bundle)
        assert imp1["ok"] is True
        s1 = imp1["summary"]
        assert s1["matches_added"] == 2
        assert s1["matches_updated"] == 0
        assert s1["matches_skipped"] == 0
        assert s1["telemetry_added"] == 2
        assert s1["captures_added"] == 1
        assert s1["training_added"] == 2

        # Verify capture landed under debug/captures/imported/<A8>/20261207-100000
        expected_cap_dir = data_b / "debug" / "captures" / "imported" / svc_a.identity.short_id / "20261207-100000"
        assert (expected_cap_dir / "frames.jsonl").is_file()
        assert (data_b / "training_data" / "episodes" / "ep-001.jsonl").is_file()

        # Verify matches.capture_rel_path was rewritten cleanly
        row = store_b.database.conn.execute(
            "SELECT capture_rel_path, device_id, device_name, imported_from FROM matches WHERE session_id = ? AND game_id = ?",
            ("desktop-sub1", "g1"),
        ).fetchone()
        assert row["capture_rel_path"] == f"imported/{svc_a.identity.short_id}/20261207-100000/games/game-0001"
        assert row["device_id"] == svc_a.identity.device_id
        assert row["device_name"] == "PC-Sub1"
        assert row["imported_from"] == svc_a.identity.device_id

        # Default StatsPage snapshot stays LOCAL-ONLY!
        snap_local = store_b.snapshot()
        assert snap_local["active_device_filter"] == "local"
        assert snap_local["total_games"] == 1
        assert snap_local["imported_total_games"] == 2
        opt_keys = [opt["key"] for opt in snap_local["device_options"]]
        assert opt_keys[:2] == ["local", "all"]
        assert svc_a.identity.device_id in opt_keys

        # Explicit "all" shows combined 3 games; explicit device_id shows PC-Sub1's 2 games
        snap_all = store_b.snapshot(device_filter="all")
        assert snap_all["total_games"] == 3
        snap_sub = store_b.snapshot(device_filter=svc_a.identity.device_id)
        assert snap_sub["total_games"] == 2

        # Re-importing the exact same bundle 4 times -> strict idempotency + rolling backup cap (<= 3)
        for _ in range(4):
            imp_repeat = svc_b.import_bundle(bundle)
            sr = imp_repeat["summary"]
            assert sr["matches_added"] == 0
            assert sr["matches_updated"] == 0
            assert sr["matches_skipped"] == 2
            assert sr["telemetry_added"] == 0
            assert sr["telemetry_skipped"] == 2
            assert sr["captures_added"] == 0
            assert sr["captures_skipped"] == 1
            assert sr["training_added"] == 0
            assert sr["training_skipped"] == 2

        backups = list((data_b / "data" / "backups").glob("guance-pre-import-*.db"))
        assert len(backups) == MAX_ROLLING_BACKUPS
    finally:
        store_a.close()
        store_b.close()


def test_self_import_restores_locally_without_imported_subdir(tmp_path: Path) -> None:
    data_a, store_a, svc_a = _make_machine(tmp_path, "PC-Self")
    try:
        _record_sample_match(store_a, session_id="desktop-self1", game_id="g1")
        cap_dir = _write_capture(data_a, "20261207-100000", '{"self":1}\n', closed=True)
        exp = svc_a.export_bundle(incremental=False)
        bundle = Path(exp["archive_path"])

        # Re-import onto same machine while intact -> zero duplicates, no imported/ dir created
        imp_noop = svc_a.import_bundle(bundle)
        assert imp_noop["self_import"] is True
        assert imp_noop["summary"]["matches_added"] == 0
        assert imp_noop["summary"]["matches_skipped"] == 1
        assert imp_noop["summary"]["captures_skipped"] == 1
        assert not (data_a / "debug" / "captures" / "imported").exists()

        # Delete local capture and match row, then restore from own bundle -> restores as LOCAL!
        for p in sorted(cap_dir.rglob("*"), reverse=True):
            if p.is_file():
                p.unlink()
            else:
                p.rmdir()
        cap_dir.rmdir()
        store_a.database.conn.execute("DELETE FROM matches")
        store_a.database.conn.commit()

        imp_restore = svc_a.import_bundle(bundle)
        assert imp_restore["summary"]["matches_added"] == 1
        assert imp_restore["summary"]["captures_added"] == 1
        assert (cap_dir / "frames.jsonl").is_file()
        assert not (data_a / "debug" / "captures" / "imported").exists()
        assert store_a.snapshot()["total_games"] == 1
        assert store_a.snapshot()["imported_total_games"] == 0
    finally:
        store_a.close()


def test_monotonic_match_enrichment_and_capture_conflict_protection(tmp_path: Path) -> None:
    data_a, store_a, svc_a = _make_machine(tmp_path, "PC-Source")
    data_b, store_b, svc_b = _make_machine(tmp_path, "PC-Dest")
    try:
        # Step 1: A exports early (unsettled: no room_tag, no beans, no capture_rel_path, 2 plays)
        _record_sample_match(
            store_a,
            session_id="desktop-enrich",
            game_id="g1",
            phase="ended",
            room_tag="",
            my_bean_delta=None,
            room_ticket=None,
            capture_rel_path="",
            autoplay_used=False,
            autoplay_plays=2,
        )
        _write_capture(data_a, "20261207-120000", '{"f":1}\n', closed=False)
        exp_early = svc_a.export_bundle(incremental=False)
        bundle_early = Path(exp_early["archive_path"])

        imp1 = svc_b.import_bundle(bundle_early)
        assert imp1["summary"]["matches_added"] == 1
        assert imp1["summary"]["captures_added"] == 1

        # Step 2: A settles & enriches match + closes larger capture, then exports incrementally
        store_a.database.conn.execute(
            """
            UPDATE matches
            SET room_tag = 'classic_master',
                room_ticket = 3000,
                my_bean_delta = 18000,
                net_bean_delta = 15000,
                capture_rel_path = '20261207-120000/games/game-0001',
                autoplay_used = 1,
                play_mode = 'autoplay',
                autoplay_plays = 6
            WHERE session_id = 'desktop-enrich' AND game_id = 'g1'
            """
        )
        store_a.database.conn.commit()
        _write_capture(data_a, "20261207-120000", '{"f":1}\n{"f":2}\n{"f":3}\n', closed=True)
        exp_rich = svc_a.export_bundle(incremental=True)
        bundle_rich = Path(exp_rich["archive_path"])

        imp2 = svc_b.import_bundle(bundle_rich)
        assert imp2["summary"]["matches_added"] == 0
        assert imp2["summary"]["matches_updated"] == 1
        assert imp2["summary"]["captures_updated"] == 1

        row = store_b.database.conn.execute(
            "SELECT room_tag, net_bean_delta, autoplay_used, autoplay_plays, capture_rel_path FROM matches WHERE session_id = 'desktop-enrich'"
        ).fetchone()
        assert row["room_tag"] == "classic_master"
        assert row["net_bean_delta"] == 15000
        assert row["autoplay_used"] == 1
        assert row["autoplay_plays"] == 6
        assert row["capture_rel_path"] == f"imported/{svc_a.identity.short_id}/20261207-120000/games/game-0001"

        # Step 3: Re-importing the OLDER early bundle must NOT downgrade match or overwrite larger capture!
        imp_old = svc_b.import_bundle(bundle_early)
        assert imp_old["summary"]["matches_added"] == 0
        assert imp_old["summary"]["matches_updated"] == 0
        assert imp_old["summary"]["matches_skipped"] == 1
        assert imp_old["summary"]["captures_conflicts"] == 1
        assert len(imp_old["conflicts"]) == 1

        dest_frames = (
            data_b / "debug" / "captures" / "imported" / svc_a.identity.short_id / "20261207-120000" / "frames.jsonl"
        )
        assert '{"f":3}' in dest_frames.read_text(encoding="utf-8")
    finally:
        store_a.close()
        store_b.close()


def test_diamond_and_boomerang_idempotency_across_three_machines(tmp_path: Path) -> None:
    data_a, store_a, svc_a = _make_machine(tmp_path, "PC-A")
    data_b, store_b, svc_b = _make_machine(tmp_path, "PC-B")
    data_c, store_c, svc_c = _make_machine(tmp_path, "PC-C")
    try:
        # Include both modern desktop-* session and legacy static session
        _record_sample_match(store_a, session_id="desktop-a1", game_id="g1")
        _record_sample_match(store_a, session_id="legacy-session", game_id="g2")
        _write_capture(data_a, "20261207-130000", '{"a":1}\n', closed=True)
        bundle_a = Path(svc_a.export_bundle(incremental=False)["archive_path"])

        # A -> B
        svc_b.import_bundle(bundle_a)
        _record_sample_match(store_b, session_id="desktop-b1", game_id="g1")
        # B exports INCLUDING imported data (A + B)
        bundle_b_all = Path(svc_b.export_bundle(incremental=False, include_imported=True)["archive_path"])

        # B -> C (gets A + B)
        imp_bc = svc_c.import_bundle(bundle_b_all)
        assert imp_bc["summary"]["matches_added"] == 3
        assert imp_bc["summary"]["captures_added"] == 1

        # A -> C directly (diamond merge): MUST add 0 duplicates on DB and disk!
        imp_ac = svc_c.import_bundle(bundle_a)
        assert imp_ac["summary"]["matches_added"] == 0
        assert imp_ac["summary"]["matches_updated"] == 0
        assert imp_ac["summary"]["matches_skipped"] == 2
        assert imp_ac["summary"]["captures_added"] == 0
        assert imp_ac["summary"]["captures_skipped"] == 1
        assert store_c.snapshot(device_filter="all")["total_games"] == 3

        # B -> A boomerang: A only adds B's 1 match, zero duplicates of A's own desktop-* or legacy session!
        imp_ba = svc_a.import_bundle(bundle_b_all)
        assert imp_ba["summary"]["matches_added"] == 1
        assert imp_ba["summary"]["matches_skipped"] == 2
        assert imp_ba["summary"]["captures_added"] == 0
        assert imp_ba["summary"]["captures_skipped"] == 1
        assert store_a.snapshot(device_filter="all")["total_games"] == 3
        assert store_a.snapshot(device_filter="local")["total_games"] == 2
    finally:
        store_a.close()
        store_b.close()
        store_c.close()


@pytest.mark.parametrize(
    "case",
    [
        "zip_slip",
        "abs_path",
        "symlink",
        "forbidden_suffix",
        "forbidden_token",
        "tampered_sha",
        "missing_manifest",
        "secret_in_db",
        "secret_in_capture",
        "corrupt_jsonl",
    ],
)
def test_import_security_firewall_rejects_and_leaves_zero_side_effects(tmp_path: Path, case: str) -> None:
    data_b, store_b, svc_b = _make_machine(tmp_path, "PC-Target")
    try:
        bad_zip = tmp_path / f"bad-{case}.zip"
        src_dev = "abcdef1234567890abcdef1234567890"
        base_members = {
            "db/sessions.jsonl": b"",
            "db/matches.jsonl": b"",
            "db/turn_telemetry.jsonl": b"",
            "captures/abcdef12/cap1/frames.jsonl": b'{"ok":1}\n',
        }

        if case == "zip_slip":
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("../evil.txt", b"pwned")
        elif case == "abs_path":
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("/etc/passwd", b"root")
        elif case == "symlink":
            with zipfile.ZipFile(bad_zip, "w") as zf:
                info = zipfile.ZipInfo("captures/abcdef12/cap1/link.txt")
                info.create_system = 3
                info.external_attr = (stat.S_IFLNK | 0o777) << 16
                zf.writestr(info, b"/etc/hosts")
        elif case == "forbidden_suffix":
            base_members["captures/abcdef12/cap1/leak.pem"] = b"cert"
            _build_signed_zip(bad_zip, source_device_id=src_dev, source_device_name="Bad", members=base_members)
        elif case == "forbidden_token":
            base_members["captures/abcdef12/mitmproxy/ca.txt"] = b"nope"
            _build_signed_zip(bad_zip, source_device_id=src_dev, source_device_name="Bad", members=base_members)
        elif case == "tampered_sha":
            _build_signed_zip(
                bad_zip,
                source_device_id=src_dev,
                source_device_name="Bad",
                members=base_members,
                tamper_member="captures/abcdef12/cap1/frames.jsonl",
            )
        elif case == "missing_manifest":
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("db/matches.jsonl", b"")
        elif case == "secret_in_db":
            base_members["db/sessions.jsonl"] = b'{"note":"Authorization: Bearer topsecret"}\n'
            _build_signed_zip(bad_zip, source_device_id=src_dev, source_device_name="Bad", members=base_members)
        elif case == "secret_in_capture":
            base_members["captures/abcdef12/cap1/frames.jsonl"] = b"-----BEGIN PRIVATE KEY-----\nabc\n"
            _build_signed_zip(bad_zip, source_device_id=src_dev, source_device_name="Bad", members=base_members)
        elif case == "corrupt_jsonl":
            base_members["db/matches.jsonl"] = b"{not-valid-json\n"
            _build_signed_zip(bad_zip, source_device_id=src_dev, source_device_name="Bad", members=base_members)

        with pytest.raises(DataTransferError):
            svc_b.import_bundle(bad_zip)

        # Zero side effects on local captures, backups, or DB!
        assert not (data_b / "debug" / "captures" / "imported").exists()
        assert not (data_b / "data" / "backups").exists()
        assert store_b.snapshot(device_filter="all")["total_games"] == 0
    finally:
        store_b.close()


def test_cli_round_trip_and_directory_batch_import(tmp_path: Path) -> None:
    data_a, store_a, svc_a = _make_machine(tmp_path, "PC-CLI-1")
    data_b, store_b, svc_b = _make_machine(tmp_path, "PC-CLI-2")
    data_main = tmp_path / "PC-CLI-Main" / "local_data"
    try:
        _record_sample_match(store_a, session_id="desktop-cli1", game_id="g1")
        _record_sample_match(store_b, session_id="desktop-cli2", game_id="g1")
    finally:
        store_a.close()
        store_b.close()

    drop_dir = tmp_path / "usb_drop"
    drop_dir.mkdir()
    script = Path(__file__).resolve().parents[2] / "scripts" / "data_transfer.py"

    # Export from A and B into drop_dir via CLI
    for ddir, out_name in ((data_a, "a.zip"), (data_b, "b.zip")):
        proc = subprocess.run(
            [
                sys.executable, str(script),
                "--data-dir", str(ddir), "--json",
                "export", "--full", "--output", str(drop_dir / out_name),
            ],
            capture_output=True, text=True, check=True,
        )
        res = json.loads(proc.stdout)
        assert res["ok"] is True

    # Batch import entire directory into Main via CLI
    imp = subprocess.run(
        [
            sys.executable, str(script),
            "--data-dir", str(data_main), "--json",
            "import", str(drop_dir),
        ],
        capture_output=True, text=True, check=True,
    )
    imp_res = json.loads(imp.stdout)
    assert imp_res["ok"] is True
    assert imp_res["totals"]["bundles_ok"] == 2
    assert imp_res["totals"]["matches_added"] == 2

    # Check status via CLI
    st = subprocess.run(
        [sys.executable, str(script), "--data-dir", str(data_main), "--json", "status"],
        capture_output=True, text=True, check=True,
    )
    st_res = json.loads(st.stdout)
    assert st_res["local_matches"] == 0
    assert st_res["imported_matches"] == 2
    assert st_res["remote_devices"] == 2


def test_controller_async_export_import_and_device_filter_wiring(tmp_path: Path) -> None:
    import time
    from PySide6.QtGui import QGuiApplication
    from guance.application.controller import GuanceController
    from guance.presentation.viewmodel import GuanceViewModel

    app = QGuiApplication.instance()
    data_a, store_a, svc_a = _make_machine(tmp_path, "PC-Ctrl-A")
    data_b, store_b, svc_b = _make_machine(tmp_path, "PC-Ctrl-B")
    _record_sample_match(store_a, session_id="desktop-ca1", game_id="g1", won=True)
    _record_sample_match(store_b, session_id="desktop-cb1", game_id="g1", won=False)

    def _paths(base: Path) -> dict[str, Path]:
        return {
            "data_dir": base, "config_dir": base / "config", "logs_dir": base / "logs",
            "cert_dir": base / "config" / "mitmproxy", "runtime_dir": base / "runtime",
            "exports_dir": base / "exports", "models_dir": base / "models",
            "catalog_dir": base / "models" / "catalog", "active_model_file": base / "models" / "active_model.json",
            "qt_cache_dir": base / "qt_cache", "root_dir": base,
        }

    vm_a = GuanceViewModel()
    vm_b = GuanceViewModel()
    if app is None:
        # Without a live Qt event loop in headless non-Qt test runs, deliver worker dispatches directly.
        vm_a._dispatch = lambda name, rec: vm_a._receive(name, dict(rec))
        vm_b._dispatch = lambda name, rec: vm_b._receive(name, dict(rec))

    def _pump() -> None:
        if app is not None:
            app.processEvents()

    ctrl_a = GuanceController(vm_a, paths=_paths(data_a), win_stats_store=store_a, data_transfer_service=svc_a)
    ctrl_b = GuanceController(vm_b, paths=_paths(data_b), win_stats_store=store_b, data_transfer_service=svc_b)
    try:
        assert vm_a.dataTransfer["available"] is True
        assert vm_a.dataTransfer["local_matches"] == 1

        # Trigger async incremental export via ViewModel slot
        vm_a.request_data_export(True)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            _pump()
            if not vm_a.dataTransferBusy and "导出完成" in vm_a.dataTransferFeedback:
                break
            time.sleep(0.02)
        assert "导出完成" in vm_a.dataTransferFeedback
        zips = list((data_a / "exports").glob("guance-data-*.zip"))
        assert len(zips) == 1

        # Trigger async import on Machine B via ViewModel slot
        vm_b.request_data_import([str(zips[0])])
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            _pump()
            if not vm_b.dataTransferBusy and "导入完成" in vm_b.dataTransferFeedback:
                break
            time.sleep(0.02)
        assert "导入完成" in vm_b.dataTransferFeedback
        assert vm_b.dataTransfer["imported_matches"] == 1

        # StatsPage defaults to local-only (1 game), switches to all (2 games) on request
        assert vm_b.winStats["active_device_filter"] == "local"
        assert vm_b.winStats["total_games"] == 1
        assert vm_b.winStats["imported_total_games"] == 1

        vm_b.request_win_stats_device_filter("all")
        _pump()
        assert vm_b.winStats["active_device_filter"] == "all"
        assert vm_b.winStats["total_games"] == 2
    finally:
        ctrl_a.close()
        ctrl_b.close()


# ---------------------------------------------------------------------------
# Section A Upgrades: Replays (A1), Schema v5 Telemetry & v4 Compat (A2),
# Redacted Incidents (A3), Sanitized Hand Cases (A4), Model Metadata (A5)
# ---------------------------------------------------------------------------


def _make_valid_replay_doc(
    *,
    session_id: str,
    game_id: str,
    device_id: str,
    final_phase: str = "settled",
    bean_delta: int | None = 1500,
) -> dict[str, Any]:
    from guance.domain.cards import encode_card
    from guance.infrastructure.storage import PUBLIC_REPLAY_SCHEMA, PUBLIC_REPLAY_SCHEMA_VERSION

    c1 = encode_card(1, 2, 0)
    settlement: dict[str, Any] = {
        "won": True,
        "grade_delta": 2,
        "tier": "single_win",
        "my_rank": 1,
        "partner_rank": 3,
        "finish_ranks": [1, 2, 3, 4],
    }
    if bean_delta is not None:
        settlement["my_bean_delta"] = bean_delta
    return {
        "schema": PUBLIC_REPLAY_SCHEMA,
        "schema_version": PUBLIC_REPLAY_SCHEMA_VERSION,
        "source": "live",
        "device_id": device_id,
        "device_name": "测试机",
        "session_id": session_id,
        "game_id": game_id,
        "started_at": "2026-12-13T01:00:00+00:00",
        "ended_at": "2026-12-13T01:03:00+00:00",
        "final_phase": final_phase,
        "level": 5,
        "my_seat": 0,
        "first_seat": 0,
        "first_seat_rel": "self",
        "room": {"tag": "classic_entry", "ticket": 100, "base_score": 1000, "cap": 20000},
        "model": {"model_id": "danks-v5-v50-r4-iter03-a100-onnx", "model_version": "v50", "model_sha256": "a" * 64},
        "my_initial_hand": [c1],
        "my_initial_hand_labels": ["S2"],
        "actions": [{"idx": 0, "player": 0, "kind": "play", "cards": [c1], "labels": ["S2"]}],
        "double": {},
        "decisions": [],
        "settlement": settlement,
        "capture_rel_path": "",
        "episode_id": "",
    }


def _make_sample_jpeg(width: int = 1390, height: int = 825, fill: tuple[int, int, int] = (240, 220, 200)) -> bytes:
    import cv2
    import numpy as np

    img = np.full((height, width, 3), fill, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    assert ok
    return bytes(buf.tobytes())


def test_section_a1_a2_a5_replays_v5_telemetry_and_model_metadata_roundtrip_and_v4_compat(
    tmp_path: Path,
) -> None:
    data_a, store_a, svc_a = _make_machine(tmp_path, "PC-A1")
    data_b, store_b, svc_b = _make_machine(tmp_path, "PC-B1")
    try:
        # Seed a local catalog manifest for A5 (weights MUST NEVER be exported!)
        cat_dir = data_a / "models" / "catalog" / "danks-v5-v50-r4-iter03-a100-onnx"
        (cat_dir / "weights").mkdir(parents=True)
        (cat_dir / "weights" / "model.onnx").write_bytes(b"FAKE-ONNX-WEIGHTS-MUST-NOT-EXPORT")
        (cat_dir / "manifest.json").write_text(
            json.dumps({
                "model_id": "danks-v5-v50-r4-iter03-a100-onnx",
                "provider": "danks_v5",
                "backend": "onnx",
                "runtime": "onnx",
                "model_version": "danks_v5_schema_v3-v50-r4-iter03",
                "encoding_version": "danks_v5_schema_v3",
                "algorithm": "danks-v5-full-action-set",
                "architecture": "DanKSv5Net-v50",
                "artifact": {"path": "weights/model.onnx", "sha256": "b" * 64},
            }),
            encoding="utf-8",
        )

        # Record match + v5 telemetry + replay on Machine A
        _record_sample_match(store_a, session_id="desktop-a1", game_id="game-0001", won=True, model_id="danks-v5-v50-r4-iter03-a100-onnx")
        assert store_a.set_match_replay_rel_path("desktop-a1", "game-0001", "desktop-a1/game-0001.json")
        store_a.record_turn_telemetry(
            session_id="desktop-a1",
            game_id="game-0001",
            state_version=3,
            trick=1,
            is_free_lead=True,
            hand_size=27,
            model_id="danks-v5-v50-r4-iter03-a100-onnx",
            top1_kind="Single",
            top1_cards="18",
            top1_labels="S2",
            top1_score=3.1,
            top1_top2_gap=0.75,
            candidates_json='[{"rank":1,"kind":"Single","cards":[18],"labels":["S2"],"score":3.1}]',
            elapsed_ms=8.5,
        )
        rep_path = data_a / "replays" / "desktop-a1" / "game-0001.json"
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(
            json.dumps(_make_valid_replay_doc(session_id="desktop-a1", game_id="game-0001", device_id=svc_a.identity.device_id, final_phase="ended", bean_delta=None)),
            encoding="utf-8",
        )

        # Default export includes replays + models_meta + v5 telemetry, excludes weights/incidents/hand_cases
        exp1 = svc_a.export_bundle(incremental=True)
        assert exp1["empty"] is False
        assert exp1["counts"]["replays"] == 1
        assert exp1["counts"]["models_meta"] == 1
        assert exp1["counts"]["incidents"] == 0
        assert exp1["counts"]["hand_cases"] == 0
        with zipfile.ZipFile(exp1["archive_path"], "r") as zf:
            names = set(zf.namelist())
            assert "db/models_meta.jsonl" in names
            assert f"replays/{svc_a.identity.short_id}/desktop-a1/game-0001.json" in names
            assert not any(n.endswith(".onnx") for n in names)

        # Immediate second incremental export is empty
        exp_empty = svc_a.export_bundle(incremental=True)
        assert exp_empty["empty"] is True

        # Import into Machine B -> rewrites replay_rel_path & extracts under imported/<short_a>/
        imp1 = svc_b.import_bundle(exp1["archive_path"])
        assert imp1["ok"] is True
        assert imp1["summary"]["replays_added"] == 1
        assert imp1["summary"]["models_meta_upserted"] == 1
        imported_rep = data_b / "replays" / "imported" / svc_a.identity.short_id / "desktop-a1" / "game-0001.json"
        assert imported_rep.is_file()
        rel_b = store_b.database.conn.execute(
            "SELECT replay_rel_path FROM matches WHERE session_id = 'desktop-a1' AND game_id = 'game-0001'"
        ).fetchone()[0]
        assert rel_b == f"imported/{svc_a.identity.short_id}/desktop-a1/game-0001.json"
        trow_b = store_b.database.conn.execute(
            "SELECT top1_cards, top1_labels, top1_top2_gap, candidates_json FROM turn_telemetry WHERE session_id = 'desktop-a1' AND state_version = 3"
        ).fetchone()
        assert trow_b["top1_cards"] == "18"
        assert trow_b["top1_labels"] == "S2"
        assert abs(float(trow_b["top1_top2_gap"]) - 0.75) < 1e-6
        assert len(store_b.list_model_metadata()) == 1
        assert store_b.list_model_metadata()[0]["provider"] == "danks_v5"

        # Enrich replay on Machine A to settled -> incremental re-export -> monotonic upgrade on Machine B
        rep_path.write_text(
            json.dumps(_make_valid_replay_doc(session_id="desktop-a1", game_id="game-0001", device_id=svc_a.identity.device_id, final_phase="settled", bean_delta=1500)),
            encoding="utf-8",
        )
        exp2 = svc_a.export_bundle(incremental=True)
        assert exp2["empty"] is False
        assert exp2["counts"]["replays"] == 1
        imp2 = svc_b.import_bundle(exp2["archive_path"])
        assert imp2["summary"]["replays_updated"] == 1
        assert json.loads(imported_rep.read_text(encoding="utf-8"))["final_phase"] == "settled"

        # Backward-compat test: synthetic legacy v4 bundle without models_meta.jsonl or v5 columns imports cleanly
        legacy_zip = tmp_path / "legacy-v4-bundle.zip"
        legacy_match = {
            "session_id": "desktop-legacy-v4",
            "game_id": "game-0099",
            "ended_at": "2026-12-08T10:00:00+00:00",
            "model_id": "danks-v4-v45-phase3-100k-onnx",
            "level": 2,
            "won": 1,
            "grade_delta": 1,
            "tier": "single_win",
            "device_id": "cccc9999dddd8888eeee7777ffff6666",
            "device_name": "旧机V4",
        }
        legacy_tel = {
            "session_id": "desktop-legacy-v4",
            "game_id": "game-0099",
            "state_version": 2,
            "recorded_at": "2026-12-08T09:59:00+00:00",
            "trick": 1,
            "is_free_lead": 1,
            "hand_size": 27,
            "model_id": "danks-v4-v45-phase3-100k-onnx",
            "advice_status": "ready",
            "top1_kind": "Single",
            "top1_score": 1.2,
            "elapsed_ms": 9.0,
            "device_id": "cccc9999dddd8888eeee7777ffff6666",
        }
        _build_signed_zip(
            legacy_zip,
            source_device_id="cccc9999dddd8888eeee7777ffff6666",
            source_device_name="旧机V4",
            members={
                "db/sessions.jsonl": b"",
                "db/matches.jsonl": (json.dumps(legacy_match) + "\n").encode("utf-8"),
                "db/turn_telemetry.jsonl": (json.dumps(legacy_tel) + "\n").encode("utf-8"),
            },
            bundle_id="legacy-v4-bundle-001",
        )
        imp_legacy = svc_b.import_bundle(legacy_zip)
        assert imp_legacy["ok"] is True
        assert imp_legacy["summary"]["matches_added"] == 1
        assert imp_legacy["summary"]["telemetry_added"] == 1
    finally:
        store_a.close()
        store_b.close()


def test_section_a3_redacted_incidents_opt_in_pixel_masking_and_fail_closed(tmp_path: Path) -> None:
    import cv2
    import numpy as np
    from guance.infrastructure.storage.data_transfer import redact_incident_jpeg_bytes

    data_a, store_a, svc_a = _make_machine(tmp_path, "PC-IncA")
    data_b, store_b, svc_b = _make_machine(tmp_path, "PC-IncB")
    try:
        inc_dir = data_a / "diagnostics" / "autoplay_incidents"
        inc_dir.mkdir(parents=True, exist_ok=True)
        # Bright light-beige canvas (240, 220, 200) so dark redaction blocks (22, 26, 32) are unmistakable
        raw_settle = _make_sample_jpeg(1440, 659, fill=(240, 220, 200))
        (inc_dir / "20261213-100000-settlement_wait_stalled-g1.jpg").write_bytes(raw_settle)

        # Default export MUST NOT include incidents
        exp_default = svc_a.export_bundle(incremental=False)
        assert exp_default["counts"]["incidents"] == 0

        # Opt-in export includes deterministically redacted JPEG
        exp_inc = svc_a.export_bundle(incremental=False, include_incidents=True)
        assert exp_inc["counts"]["incidents"] == 1
        member = f"incidents/{svc_a.identity.short_id}/20261213-100000-settlement_wait_stalled-g1.jpg"
        with zipfile.ZipFile(exp_inc["archive_path"], "r") as zf:
            redacted_bytes = zf.read(member)

        # Verify titlebar, left WeChat sidebar, top/side avatars, AND settlement nickname column are dark-masked!
        arr = cv2.imdecode(np.frombuffer(redacted_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert arr is not None and arr.shape[:2] == (659, 1440)
        assert float(arr[10, 700].mean()) < 45.0   # titlebar masked
        assert float(arr[300, 100].mean()) < 45.0  # expanded WeChat left sidebar masked
        assert float(arr[320, 960].mean()) < 45.0  # settlement avatar+nickname column masked
        # Meanwhile bottom rematch/switch button area remains visible (bright)!
        assert float(arr[590, 900].mean()) > 180.0

        # Import into Machine B -> stored under diagnostics/autoplay_incidents/imported/<short_a>/
        imp = svc_b.import_bundle(exp_inc["archive_path"])
        assert imp["summary"]["incidents_added"] == 1
        assert (data_b / "diagnostics" / "autoplay_incidents" / "imported" / svc_a.identity.short_id / "20261213-100000-settlement_wait_stalled-g1.jpg").is_file()
        # Repeat import skips cleanly
        imp2 = svc_b.import_bundle(exp_inc["archive_path"])
        assert imp2["summary"]["incidents_added"] == 0
        assert imp2["summary"]["incidents_skipped"] == 1

        # Fail-closed: corrupt/non-JPEG bytes in incident export MUST raise DataTransferError
        with pytest.raises(DataTransferError):
            redact_incident_jpeg_bytes(b"NOT-A-JPEG", filename="bad.jpg")
    finally:
        store_a.close()
        store_b.close()


def test_section_a4_sanitized_hand_cases_opt_in_and_nested_zip_firewall(tmp_path: Path) -> None:
    import io
    from guance.infrastructure.hand_cases import HandCaseStore

    data_a, store_a, svc_a = _make_machine(tmp_path, "PC-HCA")
    data_b, store_b, svc_b = _make_machine(tmp_path, "PC-HCB")
    try:
        # Create one real local encrypted .case + .hand-case-key via HandCaseStore
        hc_dir = data_a / "hand-cases"
        hc_store = HandCaseStore(hc_dir)
        try:
            hc_store.observe({
                "kind": "turn",
                "session_id": "desktop-hc",
                "game_id": "game-0001",
                "state_version": 3,
                "request_id": "",
            })
            case_id = hc_store.mark()
            assert case_id is not None
        finally:
            hc_store.close()
        assert (hc_dir / ".hand-case-key").is_file()
        assert (hc_dir / f"{case_id}.case").is_file()

        # Default export excludes hand cases
        exp_default = svc_a.export_bundle(incremental=False)
        assert exp_default["counts"]["hand_cases"] == 0

        # Opt-in export emits portable sanitized .zip ONLY — NEVER .hand-case-key or raw .case!
        exp_hc = svc_a.export_bundle(incremental=False, include_hand_cases=True)
        assert exp_hc["counts"]["hand_cases"] == 1
        member = f"hand_cases/{svc_a.identity.short_id}/{case_id}.zip"
        with zipfile.ZipFile(exp_hc["archive_path"], "r") as zf:
            names = set(zf.namelist())
            assert member in names
            assert not any(".hand-case-key" in n or n.endswith(".case") for n in names)

        # Import into Machine B -> lands in hand-cases/imported/<short_a>/<case_id>.zip
        imp = svc_b.import_bundle(exp_hc["archive_path"])
        assert imp["summary"]["hand_cases_added"] == 1
        imported_zip = data_b / "hand-cases" / "imported" / svc_a.identity.short_id / f"{case_id}.zip"
        assert imported_zip.is_file()

        # Security firewall: nested Zip-Slip or raw .case inside bundle MUST be rejected in Phase 1
        evil_nested = io.BytesIO()
        with zipfile.ZipFile(evil_nested, "w") as nzf:
            nzf.writestr("../escape.txt", b"boom")
            nzf.writestr("manifest.json", b'{"schema":"guance.hand-case.v2","schema_version":2}')
            nzf.writestr("source.json", b"{}")
            nzf.writestr("events.jsonl", b"")
        evil_bundle = tmp_path / "evil-hand-case-zipslip.zip"
        _build_signed_zip(
            evil_bundle,
            source_device_id=svc_a.identity.device_id,
            source_device_name="PC-HCA",
            members={
                "db/sessions.jsonl": b"",
                "db/matches.jsonl": b"",
                "db/turn_telemetry.jsonl": b"",
                f"hand_cases/{svc_a.identity.short_id}/hc-evil.zip": evil_nested.getvalue(),
            },
            bundle_id="evil-hc-001",
        )
        with pytest.raises(DataTransferError, match="路径穿越"):
            svc_b.import_bundle(evil_bundle)

        # Security firewall: replay with forbidden remaining_hands MUST be rejected in Phase 1
        evil_replay = _make_valid_replay_doc(session_id="s1", game_id="g1", device_id=svc_a.identity.device_id)
        evil_replay["settlement"]["remaining_hands"] = [[17, 18]]
        evil_rep_bundle = tmp_path / "evil-replay-private.zip"
        _build_signed_zip(
            evil_rep_bundle,
            source_device_id=svc_a.identity.device_id,
            source_device_name="PC-HCA",
            members={
                "db/sessions.jsonl": b"",
                "db/matches.jsonl": b"",
                "db/turn_telemetry.jsonl": b"",
                f"replays/{svc_a.identity.short_id}/s1/g1.json": json.dumps(evil_replay).encode("utf-8"),
            },
            bundle_id="evil-replay-001",
        )
        with pytest.raises(DataTransferError, match="牌谱文件校验失败"):
            svc_b.import_bundle(evil_rep_bundle)
    finally:
        store_a.close()
        store_b.close()


def test_schema_v6_economics_pause_detail_round_trip_and_v5_bundle_compat(tmp_path: Path) -> None:
    """Export/import preserves v6 economics + pause_detail and backfills older v5 bundles."""
    data_a, store_a, svc_a = _make_machine(tmp_path, "PC-V6A")
    data_b, store_b, svc_b = _make_machine(tmp_path, "PC-V6B")
    try:
        store_a.record_from_table(
            {
                "session_id": "desktop-v6",
                "game_id": "game-0001",
                "phase": "settled",
                "my_seat": 2,
                "level": 6,
                "finish_ranks_by_seat": [3, 2, 1, 4],
                "room_ticket": 600,
                "room_base_score": 4000,
                "room_cap": 70_000,
                "settlement_metrics": {
                    "seat_double_multipliers": [2, 2, 2, 4],
                    "seat_bean_deltas": [48_000, -48_000, 48_000, -48_000],
                    "seat_settlement_flags": [1, 1, 1, 1],
                },
            },
            model_id="danks-v5-v50-r4-iter03-a100-onnx",
            model_version="v50-r4-iter03",
        )
        store_a.record_turn_telemetry(
            session_id="desktop-v6",
            game_id="game-0001",
            state_version=12,
            autoplay_pause_reason="window_not_foreground",
            pause_detail="fg=WeChat.exe|cls=WeChatMainWndForPC|overlap",
        )

        exp = svc_a.export_bundle(incremental=False)
        imp = svc_b.import_bundle(exp["archive_path"])
        assert imp["ok"] is True
        assert imp["summary"]["matches_added"] == 1
        assert imp["summary"]["telemetry_added"] == 1

        mrow = store_b.database.conn.execute(
            """
            SELECT partner_double_mult, opp_left_double_mult, opp_right_double_mult,
                   my_effective_mult, max_risk_beans
            FROM matches WHERE session_id = 'desktop-v6' AND game_id = 'game-0001'
            """
        ).fetchone()
        assert mrow["partner_double_mult"] == 2
        assert mrow["opp_left_double_mult"] == 4
        assert mrow["opp_right_double_mult"] == 2
        assert mrow["my_effective_mult"] == pytest.approx(6.0)
        assert mrow["max_risk_beans"] == 70_000

        trow = store_b.database.conn.execute(
            "SELECT autoplay_pause_reason, pause_detail FROM turn_telemetry WHERE session_id = 'desktop-v6' AND state_version = 12"
        ).fetchone()
        assert trow["autoplay_pause_reason"] == "window_not_foreground"
        assert trow["pause_detail"] == "fg=WeChat.exe|cls=WeChatMainWndForPC|overlap"

        # Legacy v5 bundle lacking the 5 v6 columns still auto-derives them on import!
        v5_match = {
            "session_id": "desktop-v5-legacy",
            "game_id": "game-0001",
            "ended_at": "2026-12-12T12:00:00+00:00",
            "model_id": "danks-v5-v50-r4-iter03-a100-onnx",
            "level": 3,
            "room_ticket": 100,
            "room_base_score": 1000,
            "room_cap": 20000,
            "won": 0,
            "grade_delta": -1,
            "tier": "single_loss",
            "my_seat": 0,
            "my_double_mult": 1,
            "table_double_mults": "1,4,2,1",
            "device_id": svc_a.identity.device_id,
            "device_name": "PC-V6A",
        }
        v5_zip = tmp_path / "legacy-v5.zip"
        _build_signed_zip(
            v5_zip,
            source_device_id=svc_a.identity.device_id,
            source_device_name="PC-V6A",
            members={
                "db/sessions.jsonl": b"",
                "db/matches.jsonl": (json.dumps(v5_match) + "\n").encode("utf-8"),
                "db/turn_telemetry.jsonl": b"",
            },
            bundle_id="legacy-v5-001",
        )
        imp_v5 = svc_b.import_bundle(v5_zip)
        assert imp_v5["summary"]["matches_added"] == 1
        lrow = store_b.database.conn.execute(
            """
            SELECT partner_double_mult, opp_left_double_mult, opp_right_double_mult,
                   my_effective_mult, max_risk_beans
            FROM matches WHERE session_id = 'desktop-v5-legacy' AND game_id = 'game-0001'
            """
        ).fetchone()
        assert lrow["partner_double_mult"] == 2
        assert lrow["opp_left_double_mult"] == 4
        assert lrow["opp_right_double_mult"] == 1
        assert lrow["my_effective_mult"] == pytest.approx(2.5)
        assert lrow["max_risk_beans"] == 10_000

        # Schema v2 catalog manifest with top-level artifact_bytes + string artifact path
        cat_dir = data_a / "models" / "catalog" / "danks-v5-v50-r4-iter03-a100-onnx"
        cat_dir.mkdir(parents=True, exist_ok=True)
        (cat_dir / "manifest.json").write_text(
            json.dumps({
                "schema_version": 2,
                "model_id": "danks-v5-v50-r4-iter03-a100-onnx",
                "provider": "danks_v5",
                "backend": "onnx",
                "runtime": "onnx",
                "artifact": "weights/v50_r4_iter03_a100_deploy.onnx",
                "artifact_sha256": "566091a9" + "0" * 56,
                "artifact_bytes": 82446153,
                "model_version": "danks_v5_schema_v3-v50-r4-iter03-a100",
                "encoding_version": "danks_v5_schema_v3",
                "architecture": "DanKSv5Net-v50",
            }),
            encoding="utf-8",
        )
        exp_meta = svc_a.export_bundle(incremental=False)
        with zipfile.ZipFile(exp_meta["archive_path"], "r") as zf:
            meta_rows = [
                json.loads(line)
                for line in zf.read("db/models_meta.jsonl").decode("utf-8").splitlines()
                if line.strip()
            ]
        assert len(meta_rows) == 1
        assert meta_rows[0]["artifact_bytes"] == 82446153
        assert meta_rows[0]["artifact_sha256"] == "566091a9" + "0" * 56
    finally:
        store_a.close()
        store_b.close()
