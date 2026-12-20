"""Model A manual-upload shard builder (full-arc per-game packs) & incremental verified importer."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .models import (
    DIMENSIONS,
    MATERIAL_VERSION,
    QUADRANTS,
    atomic_write_json,
    atomic_write_jsonl,
    atomic_write_text,
    read_json,
    read_jsonl,
    sha256_obj,
    utc_now_iso,
)
from .verifier import parse_llm_jsonl_text, verify_a_claim


def _compact_timeline_lines(
    timeline: Sequence[Mapping[str, Any]],
    own_by_step: Mapping[int, Mapping[str, Any]],
) -> list[str]:
    lines: list[str] = []
    for item in timeline:
        step = int(item["step"])
        rel = item["rel"]
        combo = item["combo"]
        cards = " ".join(item.get("cards") or ()) if item.get("kind") == "play" else "-"
        rem = item.get("rem_after") or []
        fl = " [LEAD]" if item.get("free_lead") else ""
        host = " [HOSTED]" if item.get("hosted") else ""
        tag = ""
        dec = own_by_step.get(step)
        if dec is not None:
            if dec["is_forced"]:
                tag = "  <-- SELF [FORCED]"
            else:
                flags_str = ",".join(dec["l1_flags"]) if dec["l1_flags"] else "none"
                tag = f"  <-- SELF [{dec['quadrant']}|n_legal={dec['n_legal']}|mt:{dec['min_turns_before']}->{dec['min_turns_after']}|flags:{flags_str}]"
        lines.append(f"  #{step:03d} T{item.get('trick')} {rel:8s} {combo:13s} {cards:22s} rem={rem}{fl}{host}{tag}")
    return lines


def _format_game_block_for_a(
    game: Mapping[str, Any],
    timeline: Sequence[Mapping[str, Any]],
    game_decisions: Sequence[Mapping[str, Any]],
) -> str:
    own_by_step = {int(d["step"]): d for d in game_decisions}
    won_tag = "WIN" if game.get("won") is True else ("LOSS" if game.get("won") is False else "UNSETTLED")
    lines = [
        f"### 对局 `{game['game_uid']}` ({won_tag})",
        f"- 标识：`{game['session_id']}/{game['game_id']}`｜独立组：`{game['match_group_id']}`｜级牌：`{game['level_label']}`｜房间：`{game['room_tag']}`｜模型：`{game['model_id']}`",
        f"- 赛果：名次 己=`{game['my_rank']}` / 友=`{game['partner_rank']}` / 全桌=`{game['finish_ranks']}`｜4:2:1=`{game['danks_421_utility']}`｜级差=`{game['grade_delta']}`｜净豆=`{game['net_bean_delta']}`｜加倍=`{game['my_double_mult']}x` ({game['double_decision'] or 'none'})",
        f"- 起手：`tier={game['opening_tier']}`｜初始最少手数=`{game['init_min_turns']}`｜天然炸/同花顺=`{game['init_bombs']}`｜逢人配=`{game['init_wilds']}`｜控张=`{game['init_controls']}`｜败局残留炸/配=`{game['unspent_bombs_at_end']}/{game['stranded_wilds_at_end']}`",
        f"- 执行与观测：托管=`{game['my_hosted_actions']}`｜缺失建议=`{game['advice_missing_turns']}`｜偏离Top1=`{game['advice_deviated_turns']}`｜Blade触发/覆写/熔断=`{game['blade_triggered_turns']}/{game['blade_overridden_turns']}/{game['blade_fuse_tripped_turns']}`｜队友观测模式=`{','.join(game['partner_obs_modes'])}`",
        "",
        "**完整牌局时间线（平凡强制手已标 `[FORCED]`，无需逐条赘述）**：",
        "```text",
        *_compact_timeline_lines(timeline, own_by_step),
        "```",
        "",
        "**重点/可控决策手详情（含合法候选对照）**：",
    ]

    focus_decisions = [
        d for d in game_decisions
        if not d["is_forced"] and (d["risk_score"] > 0 or d["l1_flags"] or d["own_turn_idx"] == 0)
    ]
    if not focus_decisions:
        focus_decisions = [d for d in game_decisions if not d["is_forced"]][:6]

    for d in focus_decisions:
        meta = d.get("decision_meta") or {}
        meta_bits = []
        if meta:
            meta_bits.append(f"route={meta.get('route')}")
            if meta.get("blade_triggered"):
                meta_bits.append(f"blade={meta.get('blade_name')}(ovr={meta.get('blade_overridden')},fuse={meta.get('fuse_tripped')})")
            if meta.get("use_shared_model"):
                meta_bits.append(f"shared_partner(reconciled={meta.get('partner_reconciled')})")
        elif d.get("suspected_blade_override_neg_gap"):
            meta_bits.append("suspected_blade_override(neg_gap)")
        else:
            meta_bits.append("runtime_meta=unknown")

        lines.append(
            f"- **step={d['step']}** (T{d['trick']}, `{d['quadrant']}`, `exec={d['execution_status']}`, "
            f"`partner_obs={d['partner_obs_mode']}`, `{', '.join(meta_bits)}`)"
        )
        lines.append(
            f"  - 余牌：`self={d['remaining_rel_before']['self']} next_opp={d['remaining_rel_before']['next_opp']} "
            f"partner={d['remaining_rel_before']['partner']} prev_opp={d['remaining_rel_before']['prev_opp']}`｜"
            f"当前压桌：`{d['lead_rel_seat'] or 'FREE_LEAD'}` `{d['lead_kind'] or ''} {' '.join(d['lead_cards'])}`"
        )
        lines.append(f"  - 本家手牌({d['hand_size_before']}张)：`{' '.join(d['hand_before'])}`")
        lines.append(
            f"  - 实际出牌：`{d['actual_display']}`（最少手数 `{d['min_turns_before']}->{d['min_turns_after']}`，"
            f"L1标记：`{','.join(d['l1_flags']) or 'none'}`）"
        )
        if d["representatives"]:
            lines.append("  - 合法代表候选：")
            for rep in d["representatives"]:
                roles = "/".join(rep["roles"])
                brk = " [拆炸]" if rep["breaks_natural_bomb"] else (" [拆同花顺]" if rep["breaks_natural_sflush"] else "")
                lines.append(
                    f"    - `[{roles}]` `{rep['display']}` -> 余{rep['post_hand_size']}张, 最少手数={rep['post_min_turns']}{brk}"
                )
    lines.append("")
    return "\n".join(lines)


def build_model_a_packs(
    *,
    batch_dir: Path,
    batch_id: str,
    games: Sequence[Mapping[str, Any]],
    decisions: Sequence[Mapping[str, Any]],
    timelines_by_game: Mapping[str, Sequence[Mapping[str, Any]]],
    games_per_shard: int = 6,
) -> list[dict[str, Any]]:
    """Export self-contained drag-and-drop Markdown shards for Model A full-arc review."""
    packs_dir = batch_dir / "03_model_A" / "upload_packs"
    packs_dir.mkdir(parents=True, exist_ok=True)

    decs_by_game: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for d in decisions:
        decs_by_game[d["game_uid"]].append(d)

    # Prioritize losses (highest risk first), then wins
    ordered_games = sorted(
        games,
        key=lambda g: (
            0 if g.get("won") is False else 1,
            -int(g.get("risky_steps_count") or 0),
            g["game_uid"],
        ),
    )

    per_shard = max(1, int(games_per_shard))
    shard_manifest: list[dict[str, Any]] = []

    dim_summary_lines = [f"- `{d.code}` {d.name}：{d.l2_llm_focus}" for d in DIMENSIONS.values()]
    quad_lines = [f"- `{k}`：{v}" for k, v in QUADRANTS.items()]

    for shard_idx in range(0, len(ordered_games), per_shard):
        chunk = ordered_games[shard_idx : shard_idx + per_shard]
        shard_num = shard_idx // per_shard + 1
        shard_id = f"A_shard_{shard_num:03d}"
        out_path = packs_dir / f"{shard_id}.md"

        header = [
            f"# 大模型 A 全盘复盘上传包 `{shard_id}`（批次 `{batch_id}`）",
            "",
            f"- 材料版本：`{MATERIAL_VERSION}`｜本分片对局数：`{len(chunk)}`（败局 `{sum(1 for g in chunk if g.get('won') is False)}` / 胜局 `{sum(1 for g in chunk if g.get('won') is True)}`）",
            "",
            "## 你的角色与硬约束（请严格遵守）",
            "1. 你是**大掼蛋全盘战术归因分析师（模型 A）**。请逐局阅读完整时间线，**败局必须从败因倒推最早可疑转折点与最后可补救点**（若确实牌差无解，请如实写 `unavoidable_cards`）；**胜局也必须记录有效配合与侥幸未受惩罚的风险手**。",
            "2. **严禁编造牌面或步号**：`alternative_action.cards` 必须全部来自该步本家手牌且合法压桌（支持 `SA/H2/CT/BJ/RJ` 格式；过牌写 `{\"kind\":\"PASS\",\"cards\":[]}`）。所有建议都会被本地 DanKS 规则引擎 100% 自动机检，非法动作会被直接拦截。",
            "3. **严禁把 D12 执行异常（托管/偏离Top1/缺失建议/熔断）当成策略失误**；若 `partner_obs=shared_active` 说明实战模型当时看到了队友手牌，而本材料不含队友手牌，切勿在缺乏依据时苛责团队配合。",
            "4. 允许发现程序 L1 未触发的隐蔽战略失误；同一条因果链不要把后果重复算成多次丢头游。",
            "",
            "### 局势象限与固定维度目录（D01–D15）",
            *quad_lines,
            *dim_summary_lines,
            "",
            "## 输出格式要求（严格 JSONL，每行一个 JSON 对象，包在一个 `jsonl` 代码块内）",
            "每局必须输出 **1 条 `game_diagnosis`**，以及针对所有你认为值得记录的失误/次优/好棋/侥幸手的 **`claim`**（平凡 `[FORCED]` 手无需输出）：",
            "```jsonl",
            f'{{"record_type":"game_diagnosis","batch_id":"{batch_id}","shard_id":"{shard_id}","model_version":"<填写你的模型名>","game_uid":"<原样复制>","outcome_attribution":"strategy_mistake|unavoidable_cards|execution_issue|good_win|lucky_win|insufficient_info","earliest_turning_step":53,"last_recoverable_step":61,"loss_chain_summary":"一句话概括胜负因果链","effective_tactics":["正例简述"],"lucky_risks":["侥幸风险简述"],"unknown_factors":["缺少对手暗牌/队友牌等不确定项"]}}',
            f'{{"record_type":"claim","batch_id":"{batch_id}","shard_id":"{shard_id}","model_version":"<填写你的模型名>","claim_id":"{shard_id}_001","game_uid":"<原样复制>","step":53,"dimension":"D08","severity":"high|medium|low|positive","verdict":"mistake|suboptimal|good_play|lucky_escape|normal","actual_eval":"实打问题或亮点","alternative_action":{{"kind":"Bomb","cards":["S9","H9","C9","D9"]}},"two_step_plan":"替代打法两手内计划","best_opp_response":"对手最强合理应对","support_reason":"支持该判断的关键证据","counter_argument":"最强反方理由","depends_on_unknown":"依赖哪些未知牌面假设","tuning_candidate":true}}',
            "```",
            "",
            "---",
            "",
        ]

        body_blocks = [
            _format_game_block_for_a(g, timelines_by_game.get(g["game_uid"], ()), decs_by_game.get(g["game_uid"], ()))
            for g in chunk
        ]
        full_text = "\n".join(header + body_blocks)
        atomic_write_text(out_path, full_text)

        shard_manifest.append({
            "shard_id": shard_id,
            "file": str(out_path.relative_to(batch_dir).as_posix()),
            "games": [g["game_uid"] for g in chunk],
            "game_count": len(chunk),
            "loss_count": sum(1 for g in chunk if g.get("won") is False),
            "bytes": len(full_text.encode("utf-8")),
        })

    atomic_write_json(batch_dir / "03_model_A" / "shards_manifest.json", {
        "batch_id": batch_id,
        "material_version": MATERIAL_VERSION,
        "created_at": utc_now_iso(),
        "shards": shard_manifest,
    })
    return shard_manifest


def import_model_a_results(
    *,
    batch_dir: Path,
    batch_id: str,
    input_paths: Sequence[Path],
    games: Sequence[Mapping[str, Any]],
    decisions: Sequence[Mapping[str, Any]],
    timelines_by_game: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Incrementally import, deduplicate, and deterministically verify Model A replies."""
    a_dir = batch_dir / "03_model_A"
    diag_path = a_dir / "a_diagnoses.jsonl"
    claims_path = a_dir / "a_claims_verified.jsonl"
    state_path = a_dir / "import_state.json"

    existing_diags = {r["game_uid"]: r for r in read_jsonl(diag_path)}
    existing_claims = {r["claim_id"]: r for r in read_jsonl(claims_path)}
    valid_game_uids = {g["game_uid"] for g in games}
    decision_index = {(d["game_uid"], int(d["step"])): d for d in decisions}

    stats = {
        "files_processed": 0,
        "diagnoses_added": 0,
        "diagnoses_duplicate": 0,
        "diagnoses_rejected": 0,
        "claims_valid_legal": 0,
        "claims_valid_no_alt": 0,
        "claims_invalid_quarantined": 0,
        "claims_duplicate": 0,
        "rejected_records": [],
    }

    for path in input_paths:
        p = Path(path)
        raw_text = p.read_text(encoding="utf-8")
        records = parse_llm_jsonl_text(raw_text, source_name=p.name)
        stats["files_processed"] += 1

        for rec in records:
            rtype = str(rec.get("record_type") or "").strip().lower()
            rec_batch = str(rec.get("batch_id") or "").strip()
            if rec_batch != batch_id:
                stats["rejected_records"].append({"file": p.name, "reason": f"wrong_batch:{rec_batch!r}"})
                if rtype == "game_diagnosis":
                    stats["diagnoses_rejected"] += 1
                continue

            if rtype == "game_diagnosis":
                guid = str(rec.get("game_uid") or "").strip()
                if guid not in valid_game_uids:
                    stats["diagnoses_rejected"] += 1
                    stats["rejected_records"].append({"file": p.name, "game_uid": guid, "reason": "unknown_game_uid"})
                    continue
                rec_clean = {**rec, "imported_at": utc_now_iso(), "content_sha256": sha256_obj(rec)[:16]}
                prev = existing_diags.get(guid)
                if prev is not None and prev.get("content_sha256") == rec_clean["content_sha256"]:
                    stats["diagnoses_duplicate"] += 1
                    continue
                existing_diags[guid] = rec_clean
                stats["diagnoses_added"] += 1
            elif rtype == "claim":
                verified = verify_a_claim(
                    rec,
                    expected_batch_id=batch_id,
                    decision_index=decision_index,
                    timelines_by_game=timelines_by_game,
                )
                cid = verified["claim_id"]
                verified["content_sha256"] = sha256_obj(rec)[:16]
                verified["imported_at"] = utc_now_iso()
                prev = existing_claims.get(cid)
                if prev is not None and prev.get("content_sha256") == verified["content_sha256"]:
                    stats["claims_duplicate"] += 1
                    continue
                existing_claims[cid] = verified
                vst = verified["verification_status"]
                if vst == "VALID_LEGAL":
                    stats["claims_valid_legal"] += 1
                elif vst == "VALID_NO_ALT":
                    stats["claims_valid_no_alt"] += 1
                else:
                    stats["claims_invalid_quarantined"] += 1
            else:
                stats["rejected_records"].append({"file": p.name, "reason": f"unknown_record_type:{rtype!r}"})

    atomic_write_jsonl(diag_path, [existing_diags[k] for k in sorted(existing_diags)])
    atomic_write_jsonl(claims_path, [existing_claims[k] for k in sorted(existing_claims)])

    covered_games = sorted(existing_diags.keys())
    missing_games = sorted(valid_game_uids - set(covered_games))
    all_claims = list(existing_claims.values())
    state_doc = {
        "batch_id": batch_id,
        "updated_at": utc_now_iso(),
        "total_games": len(valid_game_uids),
        "diagnosed_games": len(covered_games),
        "missing_games": missing_games,
        "coverage_ratio": round(len(covered_games) / len(valid_game_uids), 4) if valid_game_uids else 0.0,
        "total_claims": len(all_claims),
        "valid_legal_claims": sum(1 for c in all_claims if c["verification_status"] == "VALID_LEGAL"),
        "valid_no_alt_claims": sum(1 for c in all_claims if c["verification_status"] == "VALID_NO_ALT"),
        "invalid_quarantined_claims": sum(1 for c in all_claims if c["verification_status"] == "A_INVALID"),
        "last_import_stats": stats,
    }
    atomic_write_json(state_path, state_doc)
    return state_doc
