"""Model B fast stratified cross-validation: Stage B1 anonymized candidate ranking + Stage B2 targeted reveal.

Core guarantees:
1. Strict zero-leakage firewall on Stage B1 packs (verified by `audit_b1_pack_for_leaks` before disk write).
2. Same-game step isolation across B1 shards so later turns never leak earlier turns.
3. Immutable blind locking: once locked in `b_blind_locked.jsonl`, blind picks cannot be overwritten.
4. Fail-closed Lock-Before-Reveal: Stage B2 reveal refuses any unlocked case.
5. Single-pass auto-consensus eliminates Stage B2 overhead on clear non-tuning agreements.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
import random
from typing import Any

from .models import (
    MATERIAL_VERSION,
    atomic_write_json,
    atomic_write_jsonl,
    atomic_write_text,
    read_json,
    read_jsonl,
    sha256_obj,
    utc_now_iso,
)
from .verifier import parse_llm_jsonl_text, verify_action_suggestion

_B1_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "post_hoc",
    "risk_score",
    "selection_reason",
    "tuning_candidate",
    "top1_top2_gap",
    "top1_score",
    "model_a",
    "claim_id",
    "actual_play",
    "a_alternative",
    "remaining_hands",
    "opponent_hands",
    "partner_hand",
    "partner_cards",
    "eval_obs",
    "cookie",
    "authorization",
)


def audit_b1_pack_for_leaks(pack_text: str, *, secret_identifiers: Sequence[str] = ()) -> list[str]:
    """Fail-closed leak scanner for Stage B1 blind packs. Returns list of detected violations."""
    violations: list[str] = []
    lower = pack_text.lower()
    for token in _B1_FORBIDDEN_SUBSTRINGS:
        if token in lower:
            violations.append(f"forbidden_keyword:{token}")
    for ident in secret_identifiers:
        s = str(ident or "").strip()
        if len(s) >= 4 and s in pack_text:
            violations.append(f"leaked_identifier:{s}")
    return violations


def _anonymize_history_before(
    timeline: Sequence[Mapping[str, Any]],
    step: int,
    *,
    max_recent: int = 24,
) -> list[str]:
    """Build strictly pre-decision anonymized history up to `step - 1` (relative seats only)."""
    pre = [t for t in timeline if int(t["step"]) < step]
    omitted = max(0, len(pre) - max_recent)
    window = pre[-max_recent:]
    lines: list[str] = []
    if omitted > 0:
        lines.append(f"  ... (更早 {omitted} 步已折叠，当前四家余牌以状态栏为准)")
    for t in window:
        rel = str(t.get("rel") or "unknown").upper()
        combo = str(t.get("combo") or "PASS")
        cards = " ".join(t.get("cards") or ()) if t.get("kind") == "play" else "-"
        fl = " [LEAD]" if t.get("free_lead") else ""
        lines.append(f"  T{t.get('trick')} {rel:8s} {combo:13s} {cards}{fl}")
    return lines


def select_b_cases(
    *,
    batch_id: str,
    games: Sequence[Mapping[str, Any]],
    decisions: Sequence[Mapping[str, Any]],
    a_diagnoses: Sequence[Mapping[str, Any]],
    a_claims: Sequence[Mapping[str, Any]],
    win_sample_ratio: float = 0.20,
    random_audit_rate: float = 0.015,
    seed: int = 20261218,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stratified selection of Model B review cases with fixed-seed random audit tracking."""
    rng = random.Random(int(seed))
    dec_by_key = {(d["game_uid"], int(d["step"])): d for d in decisions}
    decs_by_game: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for d in decisions:
        decs_by_game[d["game_uid"]].append(d)

    diag_by_game = {r["game_uid"]: r for r in a_diagnoses}
    valid_claims = [c for c in a_claims if c.get("verification_status") in ("VALID_LEGAL", "VALID_NO_ALT")]
    claims_by_key: dict[tuple[str, int], list[Mapping[str, Any]]] = defaultdict(list)
    claims_by_game: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for c in valid_claims:
        k = (c["game_uid"], int(c["step"]))
        claims_by_key[k].append(c)
        claims_by_game[c["game_uid"]].append(c)

    selected: dict[tuple[str, int], dict[str, Any]] = {}

    def _add_case(key: tuple[str, int], reason: str, stratum: str, *, sampling_prob: float = 1.0) -> None:
        dec = dec_by_key.get(key)
        if dec is None or dec["is_forced"]:
            return
        entry = selected.get(key)
        if entry is None:
            case_id = "C-" + sha256_obj({"batch": batch_id, "seed": seed, "uid": key[0], "step": key[1]})[:8]
            selected[key] = {
                "case_id": case_id,
                "game_uid": key[0],
                "step": key[1],
                "strata": [stratum],
                "selection_reasons": [reason],
                "sampling_prob": sampling_prob,
            }
        else:
            if stratum not in entry["strata"]:
                entry["strata"].append(stratum)
            if reason not in entry["selection_reasons"]:
                entry["selection_reasons"].append(reason)
            entry["sampling_prob"] = max(float(entry["sampling_prob"]), float(sampling_prob))

    loss_games_no_controllable: list[str] = []

    # 1. Mandatory loss turning points (every loss game gets at least 1 controllable spot)
    for g in games:
        if g.get("won") is not False:
            continue
        guid = g["game_uid"]
        controllable = [d for d in decs_by_game.get(guid, ()) if not d["is_forced"]]
        if not controllable:
            loss_games_no_controllable.append(guid)
            continue

        # Prefer A's earliest_turning_step or highest-severity valid mistake claim
        diag = diag_by_game.get(guid)
        picked_key: tuple[str, int] | None = None
        if diag and isinstance(diag.get("earliest_turning_step"), int):
            cand_key = (guid, int(diag["earliest_turning_step"]))
            if cand_key in dec_by_key and not dec_by_key[cand_key]["is_forced"]:
                picked_key = cand_key

        if picked_key is None:
            g_claims = [c for c in claims_by_game.get(guid, ()) if c.get("verdict") in ("mistake", "suboptimal")]
            if g_claims:
                sev_ord = {"high": 0, "medium": 1, "low": 2, "positive": 3}
                best_c = min(g_claims, key=lambda c: (sev_ord.get(c.get("severity", "medium"), 2), int(c["step"])))
                picked_key = (guid, int(best_c["step"]))

        if picked_key is None:
            # Independent program pick when A reported no mistake (prevents A blind spots!)
            best_d = max(controllable, key=lambda d: (int(d["risk_score"]), int(d["step"])))
            picked_key = (guid, int(best_d["step"]))
            _add_case(picked_key, "loss_turning_program_fallback", "loss_mandatory")
        else:
            _add_case(picked_key, "loss_turning_a_primary", "loss_mandatory")

    # 2. All high-impact / tuning_candidate valid A claims
    for c in valid_claims:
        if c.get("tuning_candidate") is True or c.get("severity") == "high":
            _add_case(
                (c["game_uid"], int(c["step"])),
                f"high_impact_claim:{c['claim_id']}",
                "high_impact_claim",
            )

    # 3. Stratified win controls (~20% of win games: lucky risks + positive plays)
    win_games = [g for g in games if g.get("won") is True]
    win_target = max(1, round(len(win_games) * max(0.0, min(1.0, win_sample_ratio)))) if win_games else 0
    win_candidates_sorted = sorted(
        win_games,
        key=lambda g: (-int(g.get("risky_steps_count") or 0), g["game_uid"]),
    )
    win_picked = 0
    for g in win_candidates_sorted:
        if win_picked >= win_target:
            break
        guid = g["game_uid"]
        controllable = [d for d in decs_by_game.get(guid, ()) if not d["is_forced"]]
        if not controllable:
            continue
        pos_or_risk_claims = claims_by_game.get(guid, ())
        if pos_or_risk_claims:
            chosen_step = int(pos_or_risk_claims[0]["step"])
            _add_case((guid, chosen_step), "win_control_a_noted", "win_control", sampling_prob=win_sample_ratio)
        else:
            best_d = max(controllable, key=lambda d: (int(d["risk_score"]), int(d["step"])))
            _add_case((guid, int(best_d["step"])), "win_control_high_risk", "win_control", sampling_prob=win_sample_ratio)
        win_picked += 1

    # 4. Fixed-seed independent blind random audit of A's "normal / unclaimed" controllable turns
    claimed_keys = set(claims_by_key.keys())
    already_keys = set(selected.keys())
    random_pool = sorted(
        [
            (d["game_uid"], int(d["step"]))
            for d in decisions
            if not d["is_forced"]
            and (d["game_uid"], int(d["step"])) not in claimed_keys
            and (d["game_uid"], int(d["step"])) not in already_keys
        ]
    )
    if random_pool and random_audit_rate > 0:
        k_rand = max(1, round(len(random_pool) * random_audit_rate))
        k_rand = min(k_rand, len(random_pool))
        actual_prob = round(k_rand / len(random_pool), 6)
        chosen_rand = rng.sample(random_pool, k_rand)
        for key in chosen_rand:
            _add_case(key, "random_blind_audit_normal", "random_audit", sampling_prob=actual_prob)
    else:
        actual_prob = 0.0
        k_rand = 0

    cases = sorted(selected.values(), key=lambda c: c["case_id"])
    meta = {
        "seed": seed,
        "total_selected": len(cases),
        "loss_mandatory_count": sum(1 for c in cases if "loss_mandatory" in c["strata"]),
        "high_impact_count": sum(1 for c in cases if "high_impact_claim" in c["strata"]),
        "win_control_count": sum(1 for c in cases if "win_control" in c["strata"]),
        "random_audit_pool_size": len(random_pool),
        "random_audit_count": k_rand,
        "random_audit_sampling_prob": actual_prob,
        "loss_games_without_controllable_turns": loss_games_no_controllable,
    }
    return cases, meta


def _build_anonymized_options(
    *,
    case_id: str,
    dec: Mapping[str, Any],
    claims_for_step: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Build shuffled anonymized legal options X1..Xk + private local decode map."""
    pool: list[dict[str, Any]] = []
    seen_sigs: set[tuple[str, tuple[str, ...]]] = set()

    def _add_opt(kind: str, cards: Sequence[str], display: str, origin: str, extra: dict[str, Any] | None = None) -> None:
        sig = (kind, tuple(sorted(cards)))
        if sig in seen_sigs:
            for item in pool:
                if (item["kind"], tuple(sorted(item["cards"]))) == sig:
                    if origin not in item["origins"]:
                        item["origins"].append(origin)
            return
        seen_sigs.add(sig)
        pool.append({
            "kind": kind,
            "cards": list(cards),
            "display": display,
            "origins": [origin],
            **(extra or {}),
        })

    # 1. Actual play (origin strictly kept local!)
    _add_opt(
        dec["actual_kind"],
        dec["actual_cards"],
        dec["actual_display"],
        "actual",
        {"post_hand_size": len(dec["hand_before"]) - (0 if dec["actual_kind"] == "PASS" else len(dec["actual_cards"])),
         "post_min_turns": dec["min_turns_after"]},
    )

    # 2. Model A verified legal alternative(s)
    for c in claims_for_step:
        va = c.get("verified_alternative")
        if isinstance(va, Mapping) and c.get("verification_status") == "VALID_LEGAL":
            _add_opt(
                va["kind"],
                va["cards"],
                va["display"],
                f"a_claim:{c['claim_id']}",
                {"post_hand_size": va["post_hand_size"], "post_min_turns": va["post_min_turns"]},
            )

    # 3. Local representative legal alternatives (up to 5 total options)
    for rep in dec.get("representatives") or ():
        if len(pool) >= 5:
            break
        role_tag = "local_rep:" + ",".join(rep.get("roles") or ())
        _add_opt(
            rep["kind"],
            rep["cards"],
            rep["display"],
            role_tag,
            {"post_hand_size": rep.get("post_hand_size"), "post_min_turns": rep.get("post_min_turns")},
        )

    # Deterministic shuffle seeded by opaque case_id (never leaks actual/A position!)
    rng = random.Random(f"opt_shuffle:{case_id}")
    rng.shuffle(pool)

    public_options: list[dict[str, Any]] = []
    decode_map: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(pool, start=1):
        opt_id = f"X{idx}"
        public_options.append({
            "option_id": opt_id,
            "kind": item["kind"],
            "cards": item["cards"],
            "display": item["display"],
        })
        decode_map[opt_id] = {
            "kind": item["kind"],
            "cards": item["cards"],
            "display": item["display"],
            "origins": item["origins"],
            "is_actual": "actual" in item["origins"],
            "a_claim_ids": [o.split(":", 1)[1] for o in item["origins"] if o.startswith("a_claim:")],
        }
    return public_options, decode_map


def _partition_cases_with_same_game_isolation(
    cases: Sequence[Mapping[str, Any]],
    *,
    cases_per_pack: int = 20,
) -> list[list[Mapping[str, Any]]]:
    """Pack cases into B1 shards while guaranteeing NO two cases from the same game share a shard."""
    cap = max(1, int(cases_per_pack))
    shards: list[list[Mapping[str, Any]]] = []
    shard_games: list[set[str]] = []

    for case in cases:
        guid = str(case["game_uid"])
        placed = False
        for idx, sh in enumerate(shards):
            if len(sh) < cap and guid not in shard_games[idx]:
                sh.append(case)
                shard_games[idx].add(guid)
                placed = True
                break
        if not placed:
            shards.append([case])
            shard_games.append({guid})
    return shards


def build_model_b_blind_packs(
    *,
    batch_dir: Path,
    batch_id: str,
    games: Sequence[Mapping[str, Any]],
    decisions: Sequence[Mapping[str, Any]],
    timelines_by_game: Mapping[str, Sequence[Mapping[str, Any]]],
    a_diagnoses: Sequence[Mapping[str, Any]],
    a_claims: Sequence[Mapping[str, Any]],
    win_sample_ratio: float = 0.20,
    random_audit_rate: float = 0.015,
    seed: int = 20261218,
    cases_per_pack: int = 20,
) -> dict[str, Any]:
    """Generate zero-leakage Stage B1 anonymized candidate-ranking packs and private local map."""
    b_dir = batch_dir / "04_model_B"
    packs_dir = b_dir / "blind_packs"
    packs_dir.mkdir(parents=True, exist_ok=True)

    cases, sample_meta = select_b_cases(
        batch_id=batch_id,
        games=games,
        decisions=decisions,
        a_diagnoses=a_diagnoses,
        a_claims=a_claims,
        win_sample_ratio=win_sample_ratio,
        random_audit_rate=random_audit_rate,
        seed=seed,
    )

    dec_by_key = {(d["game_uid"], int(d["step"])): d for d in decisions}
    claims_by_key: dict[tuple[str, int], list[Mapping[str, Any]]] = defaultdict(list)
    for c in a_claims:
        if c.get("verification_status") in ("VALID_LEGAL", "VALID_NO_ALT"):
            claims_by_key[(c["game_uid"], int(c["step"]))].append(c)

    # Collect secret identifiers that MUST NEVER appear in any B1 upload pack
    secret_ids: list[str] = []
    for g in games:
        for k in ("session_id", "game_id", "game_uid", "match_group_id"):
            v = str(g.get(k) or "").strip()
            if len(v) >= 5:
                secret_ids.append(v)

    local_case_map: dict[str, dict[str, Any]] = {}
    public_cards_by_id: dict[str, dict[str, Any]] = {}

    for case in cases:
        key = (case["game_uid"], int(case["step"]))
        dec = dec_by_key[key]
        cid = case["case_id"]
        c_claims = claims_by_key.get(key, ())
        pub_opts, opt_decode = _build_anonymized_options(
            case_id=cid,
            dec=dec,
            claims_for_step=c_claims,
        )
        hist_lines = _anonymize_history_before(timelines_by_game.get(case["game_uid"], ()), int(case["step"]))

        # Strictly decision-pre-state public card (zero leakage!)
        public_cards_by_id[cid] = {
            "case_id": cid,
            "level": dec["level_label"],
            "quadrant": dec["quadrant"],
            "remaining_rel": dec["remaining_rel_before"],
            "lead_rel": dec["lead_rel_seat"] or "FREE_LEAD",
            "lead_kind": dec["lead_kind"] or "FREE_LEAD",
            "lead_cards": dec["lead_cards"],
            "my_hand": dec["hand_before"],
            "history_lines": hist_lines,
            "options": pub_opts,
        }
        local_case_map[cid] = {
            "case_id": cid,
            "game_uid": case["game_uid"],
            "session_id": dec["session_id"],
            "game_id": dec["game_id"],
            "match_group_id": dec["match_group_id"],
            "step": int(case["step"]),
            "strata": case["strata"],
            "selection_reasons": case["selection_reasons"],
            "sampling_prob": case["sampling_prob"],
            "options_decode": opt_decode,
            "a_claim_ids": [c["claim_id"] for c in c_claims],
            "partner_obs_mode": dec["partner_obs_mode"],
            "execution_status": dec["execution_status"],
        }

    shards = _partition_cases_with_same_game_isolation(cases, cases_per_pack=cases_per_pack)
    pack_manifest: list[dict[str, Any]] = []
    opaque_pack_salt = sha256_obj({"batch": batch_id, "seed": seed, "stage": "B1"})[:10]

    for idx, sh in enumerate(shards, start=1):
        pack_id = f"B1_{opaque_pack_salt}_{idx:03d}"
        out_path = packs_dir / f"B_blind_{idx:03d}.md"
        lines = [
            f"# 独立盲评卡片包 `{pack_id}`（第 {idx}/{len(shards)} 批）",
            "",
            f"- 材料版本：`{MATERIAL_VERSION}`｜评审轮次：`B1_BLIND_RANKING`｜本批题数：`{len(sh)}`",
            "",
            "## 评审规则（请在**全新隔离对话**中作答）",
            "1. 你是**大掼蛋独立盲评裁判（模型 B）**。每张卡片都是完全匿名、去除了输赢和来源的独立决策瞬间。",
            "2. 所有候选 `X1..Xk` 均经本地规则引擎验证合法并**随机打乱顺序**，不代表任何模型排序。你也可以选择 `OTHER` 并给出明确合法牌面。",
            "3. 请仅基于**当前可见公开信息与本家手牌**给出排序、首选、可接受集合、简短理由、关键未知假设与反例条件（注意：除非特别说明，你看不到队友和对手暗牌）。",
            "",
            "## 输出格式（严格 JSONL，每题一行，包在一个 `jsonl` 代码块内）",
            "```jsonl",
            f'{{"record_type":"b_blind","pack_id":"{pack_id}","model_version":"<填写你的模型名>","case_id":"C-xxxxxxxx","preferred_option":"X2","acceptable_options":["X2","X1"],"ranking":["X2","X1","X3"],"confidence":"high|medium|low","other_action":null,"reason":"2句话核心战术依据","key_assumptions":"依赖哪些对手/队友牌面假设","counter_example":"什么情况下应改选次选"}}',
            "```",
            "> 若选 `OTHER`，请将 `other_action` 写为 `{\"kind\":\"Bomb\",\"cards\":[\"S9\",\"H9\",\"C9\",\"D9\"]}`。",
            "",
            "---",
            "",
        ]
        for c in sh:
            card = public_cards_by_id[c["case_id"]]
            rem = card["remaining_rel"]
            lead_desc = "自由领出 (FREE_LEAD)" if card["lead_rel"] == "FREE_LEAD" else f"{card['lead_rel']} 出 {card['lead_kind']} {' '.join(card['lead_cards'])}"
            lines.extend([
                f"### 卡片 `{card['case_id']}`",
                f"- 级牌：`{card['level']}`｜阶段：`{card['quadrant']}`｜四家余牌：`SELF={rem['self']}, NEXT_OPP={rem['next_opp']}, PARTNER={rem['partner']}, PREV_OPP={rem['prev_opp']}`",
                f"- 当前桌面：`{lead_desc}`",
                f"- 本家手牌({len(card['my_hand'])}张)：`{' '.join(card['my_hand'])}`",
                "- 截止本手前的公开出牌记录：",
                "```text",
                *(card["history_lines"] or ["  (开局首手，尚无历史出牌)"]),
                "```",
                "- 匿名合法候选（已随机打乱）：",
            ])
            for opt in card["options"]:
                lines.append(f"  - **`{opt['option_id']}`**：`{opt['display']}`")
            lines.append("  - **`OTHER`**：以上均不佳，自拟合法动作（填 `other_action`）")
            lines.append("")

        pack_text = "\n".join(lines)
        leaks = audit_b1_pack_for_leaks(pack_text, secret_identifiers=secret_ids)
        if leaks:
            raise RuntimeError(f"B1 blind pack leak audit FAILED for {out_path.name}: {leaks[:5]}")
        atomic_write_text(out_path, pack_text)

        pack_manifest.append({
            "pack_id": pack_id,
            "file": str(out_path.relative_to(batch_dir).as_posix()),
            "case_ids": [c["case_id"] for c in sh],
            "case_count": len(sh),
            "bytes": len(pack_text.encode("utf-8")),
        })

    # Local-only mapping (NEVER upload!)
    atomic_write_json(b_dir / ".local_case_map.json", {
        "batch_id": batch_id,
        "material_version": MATERIAL_VERSION,
        "created_at": utc_now_iso(),
        "sample_meta": sample_meta,
        "pack_manifest": pack_manifest,
        "cases": local_case_map,
    })
    return {
        "batch_id": batch_id,
        "sample_meta": sample_meta,
        "packs": pack_manifest,
    }


def import_model_b_blind(
    *,
    batch_dir: Path,
    input_paths: Sequence[Path],
    decisions: Sequence[Mapping[str, Any]],
    timelines_by_game: Mapping[str, Sequence[Mapping[str, Any]]],
    a_claims: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Import and immutably lock Stage B1 blind picks; compute 1-pass auto-consensus vs reveal queue."""
    b_dir = batch_dir / "04_model_B"
    map_path = b_dir / ".local_case_map.json"
    if not map_path.is_file():
        raise FileNotFoundError("Missing .local_case_map.json; run `build-b` before `import-b-blind`.")
    case_map_doc = read_json(map_path)
    cases_map: dict[str, dict[str, Any]] = case_map_doc["cases"]
    valid_pack_ids = {p["pack_id"] for p in case_map_doc["pack_manifest"]}

    locked_path = b_dir / "b_blind_locked.jsonl"
    existing_locked = {r["case_id"]: r for r in read_jsonl(locked_path)}

    dec_by_key = {(d["game_uid"], int(d["step"])): d for d in decisions}
    claims_by_id = {c["claim_id"]: c for c in a_claims}

    stats = {
        "files_processed": 0,
        "newly_locked": 0,
        "already_locked_preserved": 0,
        "rejected": 0,
        "blind_other_illegal": 0,
        "auto_consensus_support": 0,
        "auto_consensus_normal": 0,
        "needs_reveal": 0,
        "rejected_details": [],
    }

    for path in input_paths:
        p = Path(path)
        records = parse_llm_jsonl_text(p.read_text(encoding="utf-8"), source_name=p.name)
        stats["files_processed"] += 1

        for rec in records:
            rtype = str(rec.get("record_type") or "b_blind").strip().lower()
            if rtype != "b_blind":
                stats["rejected"] += 1
                stats["rejected_details"].append({"file": p.name, "reason": f"wrong_record_type:{rtype}"})
                continue
            pack_id = str(rec.get("pack_id") or "").strip()
            if pack_id and pack_id not in valid_pack_ids:
                stats["rejected"] += 1
                stats["rejected_details"].append({"file": p.name, "reason": f"unknown_pack_id:{pack_id}"})
                continue
            cid = str(rec.get("case_id") or "").strip()
            if cid not in cases_map:
                stats["rejected"] += 1
                stats["rejected_details"].append({"file": p.name, "case_id": cid, "reason": "unknown_case_id"})
                continue
            if cid in existing_locked:
                # Immutable lock: NEVER overwrite already-locked blind judgment!
                stats["already_locked_preserved"] += 1
                continue

            cmeta = cases_map[cid]
            opt_decode = cmeta["options_decode"]
            pref = str(rec.get("preferred_option") or "").strip().upper()
            conf = str(rec.get("confidence") or "medium").strip().lower()
            if conf not in ("high", "medium", "low"):
                conf = "medium"

            acceptable = [str(x).strip().upper() for x in (rec.get("acceptable_options") or ()) if str(x).strip()]
            if pref and pref not in acceptable:
                acceptable = [pref] + acceptable

            blind_other_illegal = False
            other_verified: dict[str, Any] | None = None
            decoded_pref: dict[str, Any] | None = None

            if pref == "OTHER":
                dec_row = dec_by_key[(cmeta["game_uid"], int(cmeta["step"]))]
                check = verify_action_suggestion(
                    decision_row=dec_row,
                    timeline=timelines_by_game.get(cmeta["game_uid"], ()),
                    raw_action=rec.get("other_action"),
                )
                if check["status"] != "VALID_LEGAL":
                    blind_other_illegal = True
                    stats["blind_other_illegal"] += 1
                else:
                    other_verified = check["canonical_action"]
            elif pref in opt_decode:
                decoded_pref = opt_decode[pref]
            else:
                stats["rejected"] += 1
                stats["rejected_details"].append({"file": p.name, "case_id": cid, "reason": f"invalid_option:{pref}"})
                continue

            # Determine 1-pass auto-consensus vs targeted reveal
            linked_claims = [claims_by_id[x] for x in cmeta.get("a_claim_ids", ()) if x in claims_by_id]
            mistake_claims = [c for c in linked_claims if c.get("verdict") in ("mistake", "suboptimal")]
            has_tuning_flag = any(c.get("tuning_candidate") is True for c in linked_claims)

            chose_actual = bool(decoded_pref and decoded_pref.get("is_actual"))
            chose_a_alt = bool(decoded_pref and decoded_pref.get("a_claim_ids"))
            actual_opt_id = next((oid for oid, info in opt_decode.items() if info.get("is_actual")), None)
            actual_acceptable = bool(actual_opt_id and actual_opt_id in acceptable)

            if blind_other_illegal:
                resolution = "NEEDS_REVEAL"
                alignment_tag = "blind_other_illegal"
            elif mistake_claims:
                if chose_a_alt and not chose_actual and conf in ("high", "medium") and not has_tuning_flag:
                    resolution = "AUTO_CONSENSUS_SUPPORT"
                    alignment_tag = "independent_agreement_with_a"
                elif chose_a_alt and not chose_actual and has_tuning_flag:
                    resolution = "NEEDS_REVEAL"
                    alignment_tag = "high_impact_consensus_formal_audit"
                elif chose_actual:
                    resolution = "NEEDS_REVEAL"
                    alignment_tag = "disagree_b_prefers_actual"
                else:
                    resolution = "NEEDS_REVEAL"
                    alignment_tag = "disagree_b_prefers_third_option"
            else:
                # Control or random-audit spot where A had no mistake claim
                if (chose_actual or actual_acceptable) and conf in ("high", "medium"):
                    resolution = "AUTO_CONSENSUS_NORMAL"
                    alignment_tag = "normal_confirmed_by_b"
                else:
                    resolution = "NEEDS_REVEAL"
                    alignment_tag = "potential_a_miss_detected_by_b"

            locked_row = {
                "case_id": cid,
                "pack_id": pack_id,
                "model_version": str(rec.get("model_version") or "unknown"),
                "locked_at": utc_now_iso(),
                "preferred_option": pref,
                "acceptable_options": acceptable,
                "ranking": list(rec.get("ranking") or ()),
                "confidence": conf,
                "other_action_raw": rec.get("other_action"),
                "other_action_verified": other_verified,
                "blind_other_illegal": blind_other_illegal,
                "reason": str(rec.get("reason") or ""),
                "key_assumptions": str(rec.get("key_assumptions") or ""),
                "counter_example": str(rec.get("counter_example") or ""),
                "decoded_preferred": decoded_pref,
                "chose_actual": chose_actual,
                "chose_a_alt": chose_a_alt,
                "alignment_tag": alignment_tag,
                "resolution": resolution,
            }
            existing_locked[cid] = locked_row
            stats["newly_locked"] += 1

    all_locked = [existing_locked[k] for k in sorted(existing_locked)]
    atomic_write_jsonl(locked_path, all_locked)

    stats["auto_consensus_support"] = sum(1 for r in all_locked if r["resolution"] == "AUTO_CONSENSUS_SUPPORT")
    stats["auto_consensus_normal"] = sum(1 for r in all_locked if r["resolution"] == "AUTO_CONSENSUS_NORMAL")
    stats["needs_reveal"] = sum(1 for r in all_locked if r["resolution"] == "NEEDS_REVEAL")
    stats["total_cases"] = len(cases_map)
    stats["locked_cases"] = len(all_locked)
    stats["unlocked_cases"] = sorted(set(cases_map.keys()) - set(existing_locked.keys()))

    atomic_write_json(b_dir / "b_blind_state.json", {
        "updated_at": utc_now_iso(),
        **stats,
    })
    return stats


def build_model_b_reveal_packs(
    *,
    batch_dir: Path,
    batch_id: str,
    decisions: Sequence[Mapping[str, Any]],
    timelines_by_game: Mapping[str, Sequence[Mapping[str, Any]]],
    a_claims: Sequence[Mapping[str, Any]],
    l1_summary: Mapping[str, Any],
    require_all_locked: bool = True,
    cases_per_pack: int = 15,
) -> dict[str, Any]:
    """Fail-closed Stage B2 Targeted Reveal builder: ONLY for locked NEEDS_REVEAL cases."""
    b_dir = batch_dir / "04_model_B"
    map_path = b_dir / ".local_case_map.json"
    locked_path = b_dir / "b_blind_locked.jsonl"
    if not map_path.is_file() or not locked_path.is_file():
        raise ValueError("Cannot reveal before locking Stage B1 blind selections (`import-b-blind`).")

    case_map_doc = read_json(map_path)
    cases_map: dict[str, dict[str, Any]] = case_map_doc["cases"]
    locked_by_id = {r["case_id"]: r for r in read_jsonl(locked_path)}

    unlocked = sorted(set(cases_map.keys()) - set(locked_by_id.keys()))
    if require_all_locked and unlocked:
        raise ValueError(
            f"Lock-before-reveal guard blocked reveal: {len(unlocked)} blind cases are not yet locked "
            f"(first few: {unlocked[:5]}). Import all B1 replies first or pass --allow-partial."
        )

    reveal_queue = sorted(
        [r for r in locked_by_id.values() if r["resolution"] == "NEEDS_REVEAL"],
        key=lambda r: r["case_id"],
    )
    dec_by_key = {(d["game_uid"], int(d["step"])): d for d in decisions}
    claims_by_id = {c["claim_id"]: c for c in a_claims}

    reveal_dir = b_dir / "reveal_packs"
    reveal_dir.mkdir(parents=True, exist_ok=True)
    packs: list[dict[str, Any]] = []

    if not reveal_queue:
        atomic_write_json(b_dir / "reveal_manifest.json", {
            "batch_id": batch_id,
            "created_at": utc_now_iso(),
            "reveal_cases": 0,
            "auto_resolved_cases": len(locked_by_id),
            "packs": [],
        })
        return {"reveal_cases": 0, "auto_resolved_cases": len(locked_by_id), "packs": []}

    cap = max(1, int(cases_per_pack))
    for p_idx in range(0, len(reveal_queue), cap):
        chunk = reveal_queue[p_idx : p_idx + cap]
        num = p_idx // cap + 1
        out_path = reveal_dir / f"B_reveal_{num:03d}.md"
        lines = [
            f"# 模型 B 第二轮聚焦对照与对抗审查包 `B_reveal_{num:03d}`（批次 `{batch_id}`）",
            "",
            f"- 评审轮次：`B2_TARGETED_REVEAL`｜本包聚焦争议/高影响题数：`{len(chunk)}`（其余 `{len(locked_by_id) - len(reveal_queue)}` 题已在一轮盲评直接达成共识，无需重复审阅）",
            "",
            "## 对照规则",
            "1. 以下仅补充**实打动作、局部后续（最多 6 步）与模型 A 的具体主张**，你的第 1 轮盲评首选已永久锁定，无需重选。",
            "2. 请重点检查：A 的主张是否犯了事后诸葛亮偏差？是否误把 D12 执行异常或双开明队友配合当成失误？是否存在明显反例？",
            "3. 最后可附加一条 `batch_audit` 检查整体指标分母与选择偏差。",
            "",
            "## 输出格式（严格 JSONL，包在 `jsonl` 代码块内）",
            "```jsonl",
            f'{{"record_type":"b_reveal","batch_id":"{batch_id}","model_version":"<填写你的模型名>","case_id":"C-xxxxxxxx","claim_id":"<对应A主张ID或null>","verdict":"support|partial|oppose|insufficient_info","changed_mind":false,"key_evidence":"核心裁决依据","falsification_condition":"什么新证据会推翻你的裁决","tuning_recommendation":"accept_for_simulation|needs_more_data|reject_false_positive|execution_bug_only"}}',
            f'{{"record_type":"batch_audit","batch_id":"{batch_id}","denominator_issues":[],"selection_bias_notes":"对本批次汇总口径的补充审查"}}',
            "```",
            "",
            "---",
            "",
        ]
        for locked in chunk:
            cid = locked["case_id"]
            cmeta = cases_map[cid]
            dec = dec_by_key[(cmeta["game_uid"], int(cmeta["step"]))]
            tl = timelines_by_game.get(cmeta["game_uid"], ())
            step = int(cmeta["step"])
            followup = [t for t in tl if step <= int(t["step"]) <= step + 6]
            linked_claims = [claims_by_id[x] for x in cmeta.get("a_claim_ids", ()) if x in claims_by_id]

            lines.extend([
                f"### 对照题 `{cid}`（分歧标签：`{locked['alignment_tag']}`）",
                f"- 执行与观测：`exec={cmeta['execution_status']}`｜`partner_obs={cmeta['partner_obs_mode']}`｜L1标记：`{','.join(dec['l1_flags']) or 'none'}`",
                f"- **模型 B 已锁定的第 1 轮盲选**：`{locked['preferred_option']}` (`{(locked.get('decoded_preferred') or {}).get('display') or locked.get('other_action_raw')}`)｜信心：`{locked['confidence']}`｜盲评理由：{locked['reason']}",
                f"- **实战实际出牌**：`{dec['actual_display']}`（最少手数 `{dec['min_turns_before']}->{dec['min_turns_after']}`）",
                "- **局部后续（从本步起最多 6 步）**：",
                "```text",
                *[
                    f"  #{t['step']:03d} {str(t['rel']).upper():8s} {t['combo']:13s} {' '.join(t.get('cards') or ()) if t.get('kind') == 'play' else '-'} rem={t.get('rem_after')}"
                    for t in followup
                ],
                "```",
            ])
            if linked_claims:
                lines.append("- **模型 A 的主张**：")
                for cl in linked_claims:
                    va = cl.get("verified_alternative")
                    alt_str = va["display"] if isinstance(va, Mapping) else "无替代动作"
                    lines.append(
                        f"  - `claim_id={cl['claim_id']}` [`{cl['dimension']}`/{cl['severity']}/{cl['verdict']}] "
                        f"建议：`{alt_str}`｜实打评价：{cl.get('actual_eval')}｜支持：{cl.get('support_reason')}｜反方：{cl.get('counter_argument')}"
                    )
            else:
                lines.append("- **模型 A 的主张**：（模型 A 未将该手标为失误，此题来自盲抽/胜局对照或程序兜底）")
            lines.append("")

        if num == 1:
            ov = l1_summary.get("overview") or {}
            lines.extend([
                "---",
                "### 批次汇总快照（供 `batch_audit` 审查分母与口径）",
                f"- 局数：`{ov.get('games')}`（独立组 `{ov.get('independent_match_groups')}`）｜胜/负：`{ov.get('wins')}/{ov.get('losses')}`｜非强制决策：`{ov.get('own_non_forced_decisions')}`",
                f"- B 选样摘要：`{case_map_doc.get('sample_meta')}`",
                "",
            ])

        text = "\n".join(lines)
        atomic_write_text(out_path, text)
        packs.append({
            "file": str(out_path.relative_to(batch_dir).as_posix()),
            "case_ids": [r["case_id"] for r in chunk],
            "case_count": len(chunk),
            "bytes": len(text.encode("utf-8")),
        })

    manifest = {
        "batch_id": batch_id,
        "created_at": utc_now_iso(),
        "reveal_cases": len(reveal_queue),
        "auto_resolved_cases": len(locked_by_id) - len(reveal_queue),
        "unlocked_remaining": len(unlocked),
        "packs": packs,
    }
    atomic_write_json(b_dir / "reveal_manifest.json", manifest)
    return manifest


def import_model_b_reveal(
    *,
    batch_dir: Path,
    batch_id: str,
    input_paths: Sequence[Path],
) -> dict[str, Any]:
    """Import Stage B2 adversarial verdicts while preserving Stage B1 locked choices intact."""
    b_dir = batch_dir / "04_model_B"
    locked_by_id = {r["case_id"]: r for r in read_jsonl(b_dir / "b_blind_locked.jsonl")}
    if not locked_by_id:
        raise ValueError("No locked Stage B1 records found; run `import-b-blind` first.")

    reveal_path = b_dir / "b_reveal_results.jsonl"
    audit_path = b_dir / "b_batch_audit.json"
    existing_rev = {r["case_id"]: r for r in read_jsonl(reveal_path)}
    audits: list[dict[str, Any]] = read_json(audit_path) if audit_path.is_file() else []

    stats = {
        "files_processed": 0,
        "verdicts_added": 0,
        "verdicts_duplicate": 0,
        "verdicts_rejected": 0,
        "batch_audits_added": 0,
        "rejected_details": [],
    }
    valid_verdicts = {"support", "partial", "oppose", "insufficient_info"}

    for path in input_paths:
        p = Path(path)
        records = parse_llm_jsonl_text(p.read_text(encoding="utf-8"), source_name=p.name)
        stats["files_processed"] += 1
        for rec in records:
            rtype = str(rec.get("record_type") or "b_reveal").strip().lower()
            if str(rec.get("batch_id") or "").strip() != batch_id:
                stats["verdicts_rejected"] += 1
                stats["rejected_details"].append({"file": p.name, "reason": "wrong_batch"})
                continue
            if rtype == "batch_audit":
                audits.append({**rec, "imported_at": utc_now_iso()})
                stats["batch_audits_added"] += 1
                continue
            if rtype != "b_reveal":
                stats["verdicts_rejected"] += 1
                stats["rejected_details"].append({"file": p.name, "reason": f"unknown_type:{rtype}"})
                continue

            cid = str(rec.get("case_id") or "").strip()
            verdict = str(rec.get("verdict") or "").strip().lower()
            if cid not in locked_by_id:
                stats["verdicts_rejected"] += 1
                stats["rejected_details"].append({"file": p.name, "case_id": cid, "reason": "case_not_locked_in_b1"})
                continue
            if verdict not in valid_verdicts:
                stats["verdicts_rejected"] += 1
                stats["rejected_details"].append({"file": p.name, "case_id": cid, "reason": f"invalid_verdict:{verdict}"})
                continue

            digest = sha256_obj(rec)[:16]
            prev = existing_rev.get(cid)
            if prev is not None and prev.get("content_sha256") == digest:
                stats["verdicts_duplicate"] += 1
                continue
            existing_rev[cid] = {
                **rec,
                "verdict": verdict,
                "content_sha256": digest,
                "imported_at": utc_now_iso(),
            }
            stats["verdicts_added"] += 1

    atomic_write_jsonl(reveal_path, [existing_rev[k] for k in sorted(existing_rev)])
    if audits:
        atomic_write_json(audit_path, audits)
    return stats
