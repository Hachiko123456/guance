"""Final consensus report, DanKS v5 L0-L3 tuning backlog, and stratified cross-version comparator."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .analyzer import classify_partner_obs_mode
from .models import (
    DIMENSIONS,
    RULES_VERSION,
    TAXONOMY_VERSION,
    atomic_write_json,
    atomic_write_jsonl,
    atomic_write_text,
    read_json,
    read_jsonl,
    utc_now_iso,
    wilson_ci,
)


def _infer_layer_attribution(dec: Mapping[str, Any], dim: str) -> tuple[str, str]:
    """Attribute a verified recurring tactical issue to L0 Execution / L1 Blade Cands / L2 Search / L3 Base Policy."""
    exec_st = str(dec.get("execution_status") or "matched_top1")
    meta = dec.get("decision_meta") or {}
    obs_mode = str(dec.get("partner_obs_mode") or "")
    _, meta_sync_fail = classify_partner_obs_mode(
        meta,
        game_is_paired=(obs_mode == "shared_unreconciled"),
    )
    if dim == "D12" or exec_st != "matched_top1" or obs_mode == "shared_unreconciled" or meta_sync_fail:
        return ("L0_EXECUTION_OR_SYNC", "先修复采集/执行/同步/托管隔离问题，严禁归咎策略网络")
    if meta.get("fuse_tripped"):
        return ("L2_BLADE_FUSE_TIMEOUT", "Blade 搜索触发超时熔断回退，需核查 CPU/GPU 预算与剪枝")
    if meta.get("blade_triggered"):
        if meta.get("blade_overridden"):
            return ("L2_BLADE_SEARCH_OVERRIDE", "Blade 触发并覆写了基础模型首选：核查世界采样约束、替换门槛与 max_cands=5 覆盖")
        return ("L1_OR_L2_BLADE_TRIGGERED", "Blade 已触发但未改选：检查替代好牌是否进入 select_p3_0_self_candidates(max_cands=5) 或采样方差")
    if dim == "D08" and dec.get("l1_detail", {}).get("opp_lead_rem") in (6, 7):
        return ("L1_BLADE_TRIGGER_BOUNDARY", "对手 6-7 张未触发 opp_urgent_le5：可零训练先做触发边界 A/B 配对评测")
    if not meta:
        return ("L_UNKNOWN_LEGACY_META", "历史局缺少推理元数据（M0 之前）：先用本地 ONNX 重跑定位基础策略 vs Blade，再定实验层")
    return ("L3_BASE_POLICY_CANDIDATE", "候选/搜索未介入或非搜索阶段反复出错：构建 Scenario Miner 扩样 + CRN 配对展开真值 + 冻结主干侧塔/Logit 残差微调")


def finalize_batch(batch_dir: Path) -> dict[str, Any]:
    """Synthesize L1 facts, Model A verified claims, and Model B locked blind/reveal results into final deliverables."""
    manifest = read_json(batch_dir / "manifest.json")
    batch_id = manifest["batch_id"]
    games = read_jsonl(batch_dir / "01_data" / "games.jsonl")
    decisions = read_jsonl(batch_dir / "01_data" / "decisions.jsonl")
    l1_summary = read_json(batch_dir / "02_metrics" / "l1_summary.json")

    a_dir = batch_dir / "03_model_A"
    b_dir = batch_dir / "04_model_B"
    a_diags = read_jsonl(a_dir / "a_diagnoses.jsonl")
    a_claims = read_jsonl(a_dir / "a_claims_verified.jsonl")
    b_map_doc = read_json(b_dir / ".local_case_map.json") if (b_dir / ".local_case_map.json").is_file() else {}
    b_cases_map: dict[str, dict[str, Any]] = b_map_doc.get("cases") or {}
    b_locked = read_jsonl(b_dir / "b_blind_locked.jsonl")
    b_reveal = read_jsonl(b_dir / "b_reveal_results.jsonl")
    b_audits = read_json(b_dir / "b_batch_audit.json") if (b_dir / "b_batch_audit.json").is_file() else []

    locked_by_id = {r["case_id"]: r for r in b_locked}
    reveal_by_id = {r["case_id"]: r for r in b_reveal}
    dec_by_key = {(d["game_uid"], int(d["step"])): d for d in decisions}
    game_by_uid = {g["game_uid"]: g for g in games}
    claims_by_id = {c["claim_id"]: c for c in a_claims}

    # Combine per-case validation rows
    validation_rows: list[dict[str, Any]] = []
    b_supported_claim_ids: set[str] = set()
    b_opposed_claim_ids: set[str] = set()
    b_partial_claim_ids: set[str] = set()
    b_insufficient_claim_ids: set[str] = set()
    random_audit_total = 0
    random_audit_misses = 0

    for cid, cmeta in sorted(b_cases_map.items()):
        locked = locked_by_id.get(cid)
        rev = reveal_by_id.get(cid)
        is_rand = "random_audit" in (cmeta.get("strata") or ())

        if locked is None:
            final_status = "UNREVIEWED_B1_PENDING"
        elif locked["resolution"] == "AUTO_CONSENSUS_SUPPORT":
            final_status = "CONSENSUS_SUPPORT_1PASS"
            for aid in cmeta.get("a_claim_ids", ()):
                b_supported_claim_ids.add(aid)
        elif locked["resolution"] == "AUTO_CONSENSUS_NORMAL":
            final_status = "CONSENSUS_NORMAL_1PASS"
            if is_rand:
                random_audit_total += 1
        elif rev is None:
            final_status = "UNREVIEWED_B2_REVEAL_PENDING"
        else:
            v = rev["verdict"]
            final_status = f"B2_{v.upper()}"
            if is_rand:
                random_audit_total += 1
                if v in ("oppose", "support") and locked.get("alignment_tag") == "potential_a_miss_detected_by_b":
                    if not locked.get("chose_actual") and v != "oppose":
                        random_audit_misses += 1
            for aid in cmeta.get("a_claim_ids", ()):
                if v == "support":
                    b_supported_claim_ids.add(aid)
                elif v == "partial":
                    b_partial_claim_ids.add(aid)
                elif v == "oppose":
                    b_opposed_claim_ids.add(aid)
                else:
                    b_insufficient_claim_ids.add(aid)

        dec = dec_by_key.get((cmeta["game_uid"], int(cmeta["step"])))
        validation_rows.append({
            "case_id": cid,
            "game_uid": cmeta["game_uid"],
            "match_group_id": cmeta["match_group_id"],
            "step": cmeta["step"],
            "strata": cmeta["strata"],
            "a_claim_ids": cmeta.get("a_claim_ids", []),
            "b1_locked": locked is not None,
            "b1_preferred_option": locked["preferred_option"] if locked else None,
            "b1_chose_actual": locked["chose_actual"] if locked else None,
            "b1_chose_a_alt": locked["chose_a_alt"] if locked else None,
            "b1_alignment_tag": locked["alignment_tag"] if locked else None,
            "b1_blind_other_illegal": locked["blind_other_illegal"] if locked else False,
            "b2_verdict": rev["verdict"] if rev else None,
            "b2_changed_mind": rev.get("changed_mind") if rev else None,
            "b2_tuning_recommendation": rev.get("tuning_recommendation") if rev else None,
            "final_status": final_status,
            "execution_status": dec["execution_status"] if dec else "unknown",
            "partner_obs_mode": dec["partner_obs_mode"] if dec else "unknown",
        })

    val_dir = batch_dir / "05_validation"
    opt_dir = batch_dir / "06_optimization"
    val_dir.mkdir(parents=True, exist_ok=True)
    opt_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_jsonl(val_dir / "consensus_and_disputes.jsonl", validation_rows)

    # Aggregate verified A mistake/suboptimal claims by (dimension, layer) with causal-chain dedup (1/match_group)
    valid_mistake_claims = [
        c for c in a_claims
        if c.get("verification_status") in ("VALID_LEGAL", "VALID_NO_ALT")
        and c.get("verdict") in ("mistake", "suboptimal")
    ]
    backlog_buckets: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    layer_notes: dict[str, str] = {}
    for c in valid_mistake_claims:
        dec = dec_by_key.get((c["game_uid"], int(c["step"])))
        if dec is None:
            continue
        layer, note = _infer_layer_attribution(dec, c["dimension"])
        layer_notes[layer] = note
        backlog_buckets[(c["dimension"], layer)].append(c)

    backlog_items: list[dict[str, Any]] = []
    for (dim, layer), rows in backlog_buckets.items():
        ind_groups = sorted({game_by_uid[r["game_uid"]]["match_group_id"] for r in rows if r["game_uid"] in game_by_uid})
        loss_groups = sorted({
            game_by_uid[r["game_uid"]]["match_group_id"]
            for r in rows
            if r["game_uid"] in game_by_uid and game_by_uid[r["game_uid"]].get("won") is False
        })
        b_sup = sum(1 for r in rows if r["claim_id"] in b_supported_claim_ids)
        b_part = sum(1 for r in rows if r["claim_id"] in b_partial_claim_ids)
        b_opp = sum(1 for r in rows if r["claim_id"] in b_opposed_claim_ids)
        b_unrev = len(rows) - (b_sup + b_part + b_opp + sum(1 for r in rows if r["claim_id"] in b_insufficient_claim_ids))
        priority_score = len(loss_groups) * 10 + b_sup * 8 + b_part * 3 - b_opp * 5 + (5 if layer.startswith("L0") else 0)
        backlog_items.append({
            "backlog_id": f"OPT-{dim}-{layer[:2]}",
            "dimension": dim,
            "dimension_name": DIMENSIONS[dim].name if dim in DIMENSIONS else dim,
            "attribution_layer": layer,
            "layer_action_guide": layer_notes.get(layer, ""),
            "claim_count": len(rows),
            "independent_games": len(ind_groups),
            "loss_independent_games": len(loss_groups),
            "b_supported": b_sup,
            "b_partial": b_part,
            "b_opposed": b_opp,
            "b_unreviewed": b_unrev,
            "priority_score": priority_score,
            "sample_refs": [f"{r['game_uid']}#step={r['step']}({r['claim_id']})" for r in rows[:5]],
            "simulation_status": "NOT_RUN",
            "training_status": "NOT_RUN",
            "release_status": "NOT_RUN",
        })

    backlog_items.sort(key=lambda x: (-x["priority_score"], x["backlog_id"]))
    atomic_write_json(opt_dir / "tuning_backlog.json", {
        "batch_id": batch_id,
        "generated_at": utc_now_iso(),
        "items": backlog_items,
        "simulation_status": "NOT_RUN",
        "training_status": "NOT_RUN",
        "release_status": "NOT_RUN",
    })

    # Write tuning_backlog.md with strict DanKS v5 anti-forgetting & preflight guardrails
    tb_lines = [
        f"# 调优实验候选清单（批次 `{batch_id}`）",
        "",
        "> **状态声明**：当前仅完成 **V1.0 实战复盘与双模型交叉验证**；离线配对模拟（V2.0）：`NOT_RUN`｜模型训练（V3.0）：`NOT_RUN`｜发布决策：`NOT_RUN`。**严禁将语言模型 A/B 的意见直接当作训练标签或硬编码启发式规则上线。**",
        "",
        "## 1. 按独立局数、B 复核强度与归因层排序的候选实验",
        "",
    ]
    if not backlog_items:
        tb_lines.append("（尚未导入经核验的模型 A 失误主张，请先完成 `import-a` 与 `import-b-blind` / `import-b-reveal`；亦可直接参考 `02_metrics/l1_report.md` 中的 L1 确定性触发项。）")
    else:
        tb_lines.extend([
            "| 编号 | 维度 | 归因层 | 独立局(败局) | B支持/部分/反对/未复核 | 建议最小实验 | 证据索引 |",
            "|---|---|---|---|---|---|---|",
        ])
        for item in backlog_items:
            tb_lines.append(
                f"| `{item['backlog_id']}` | `{item['dimension']}` {item['dimension_name']} | `{item['attribution_layer']}` | "
                f"{item['independent_games']} ({item['loss_independent_games']}) | "
                f"{item['b_supported']}/{item['b_partial']}/{item['b_opposed']}/{item['b_unreviewed']} | "
                f"{item['layer_action_guide']} | {', '.join(item['sample_refs'][:3])} |"
            )

    tb_lines.extend([
        "",
        "## 2. DanKS v5 安全调优闭环铁律（进入 V2.0/V3.0 前必查）",
        "",
        "1. **归因顺序**：先清 `L0`（执行/托管/同步），再试 `L1/L2`（零训练调整 `blade_math.py` 候选覆盖与触发阈值），最后才动 `L3` 基础网络。",
        "2. **反事实真值来源**：将高频问题写成确定性 **Scenario Miner**，从自博弈/实战库批量挖掘 5,000–20,000 同类合法状态（含反例），用 **Common Random Numbers (CRN) 真实完局配对展开**（初筛 32 世界，入库 64+ 世界；3P 残局精确搜索）计算真实 $\\Delta \\hat{G}(s,a)$；**严禁用 on-policy `V(s')` 给 off-policy 动作打分**。",
        "3. **防灾难性遗忘**：锁定基线完整 SHA-256，优先 **冻结成熟 `20.55M` 主干（`torch.no_grad()`）+ 侧塔/下游零初始化 Logit 残差 (`final_logits = l_0 + delta`)**，并混入 70%–80% 普通/正例 Anchor Replay Buffer 防止见少牌乱炸。",
        "4. **发布门禁（Fail-Closed）**：4 段零重叠种子隔离（`dev_select` / `dev_val` / `shared_final_locked` / `smoke`）、FP32 确定性评测（`allow_tf32=False`）、主指标 4:2:1 配对差 95% CI 下界 > 0、第三方基线护栏（`V4.6`/`HCO-Avg`/`FableDan`）全绿、且保留一键回退旧权重。",
    ])
    atomic_write_text(opt_dir / "tuning_backlog.md", "\n".join(tb_lines) + "\n")

    # Summary statistics for FINAL_REPORT.md
    ov = l1_summary["overview"]
    a_valid_legal = sum(1 for c in a_claims if c.get("verification_status") == "VALID_LEGAL")
    a_valid_no_alt = sum(1 for c in a_claims if c.get("verification_status") == "VALID_NO_ALT")
    a_invalid = sum(1 for c in a_claims if c.get("verification_status") == "A_INVALID")
    b1_locked_n = len(b_locked)
    b1_total_n = len(b_cases_map)
    b1_other_illegal = sum(1 for r in b_locked if r.get("blind_other_illegal"))
    b_agree_1pass = sum(1 for r in b_locked if r["resolution"] in ("AUTO_CONSENSUS_SUPPORT", "AUTO_CONSENSUS_NORMAL"))
    b2_done = len(b_reveal)
    b2_needed = sum(1 for r in b_locked if r["resolution"] == "NEEDS_REVEAL")
    rand_ci = wilson_ci(random_audit_misses, random_audit_total)

    a_models = sorted({str(r.get("model_version") or "unknown") for r in a_diags + a_claims} - {""})
    b_models = sorted({str(r.get("model_version") or "unknown") for r in b_locked + b_reveal} - {""})
    same_model_warning = bool(a_models and b_models and set(a_models) == set(b_models))

    rep_lines = [
        f"# Guance / DanKS 实战复盘与双模型交叉验证终报（批次 `{batch_id}`）",
        "",
        f"- 生成时间：`{utc_now_iso()}`｜规则版本：`{RULES_VERSION}`｜维度版本：`{TAXONOMY_VERSION}`",
        f"- 模型 A：`{', '.join(a_models) or '未导入'}`｜模型 B：`{', '.join(b_models) or '未导入'}`"
        + ("（⚠️ **同模型隔离对话复核**，非跨家族模型复核）" if same_model_warning else ""),
        "- 阶段状态：L1 确定性体检 `DONE`｜模型 A 评审 `"
        + ("DONE" if len(a_diags) == ov["games"] and ov["games"] > 0 else f"PARTIAL ({len(a_diags)}/{ov['games']})")
        + "`｜模型 B 交叉验证 `"
        + ("DONE" if b1_total_n > 0 and b1_locked_n == b1_total_n and b2_done >= b2_needed else f"PARTIAL (B1:{b1_locked_n}/{b1_total_n}, B2:{b2_done}/{b2_needed})")
        + "`｜离线模拟 `NOT_RUN`｜训练 `NOT_RUN`｜发布 `NOT_RUN`",
        "",
        "## 1. 样本覆盖与三口径收益（事实层）",
        "",
        f"- 对局：`{ov['games']}` 局（独立牌局组 `{ov['independent_match_groups']}`）｜胜 `{ov['wins']}` / 负 `{ov['losses']}`｜胜率 `{ov['win_rate']}`",
        f"- 全桌动作：`{ov['total_table_actions']}` 步｜本家行动：`{ov['own_decisions']}` 手（非强制 `{ov['own_non_forced_decisions']}`，强制无解过牌 `{ov['own_pass_only_decisions']}`）",
        f"- DanKS 4:2:1 效用：`{ov['danks_421_sum']:+.1f}`（局均 `{ov['danks_421_mean']}`）｜房间级差：`{ov['grade_delta_sum']}`｜净豆：`{ov['net_bean_delta_sum']}`",
        "",
        "## 2. 评审覆盖率、Stage 2 规则拦截与 B 交叉验证统计",
        "",
        f"- **模型 A 覆盖**：已诊断 `{len(a_diags)}/{ov['games']}` 局；主张总计 `{len(a_claims)}` 条 → **合法可执行 `{a_valid_legal}`** / 无替代合法 `{a_valid_no_alt}` / **本地规则拦截 `A_INVALID` `{a_invalid}`**",
        f"- **模型 B 分级复核**：选样 `{b1_total_n}` 题 → B1 已锁定 `{b1_locked_n}` 题（**1 轮直达共识省去复审 `{b_agree_1pass}` 题**，进入 B2 对照 `{b2_needed}` 题，B2 已完成 `{b2_done}` 题，盲选 `OTHER` 非法 `{b1_other_illegal}` 题）",
        f"- **B 裁决汇总（针对 A 主张）**：支持 `{len(b_supported_claim_ids)}`｜部分支持 `{len(b_partial_claim_ids)}`｜**推翻反对 `{len(b_opposed_claim_ids)}`**｜信息不足 `{len(b_insufficient_claim_ids)}`",
        f"- **随机盲抽漏判估计（仅在随机子样本内）**：已检 `{random_audit_total}` 题，疑似 A 漏判 `{random_audit_misses}` 题"
        + (f"（漏判率 `{random_audit_misses / random_audit_total * 100:.1f}%`，Wilson 95% CI `[{rand_ci[0] * 100:.1f}%, {rand_ci[1] * 100:.1f}%]`）" if rand_ci else "（尚无已完成随机盲抽样本）"),
        f"- **未复核项显式提示**：A 未覆盖局数 `{max(0, ov['games'] - len(a_diags))}`；B1 未锁定 `{max(0, b1_total_n - b1_locked_n)}`；B2 未完成 `{max(0, b2_needed - b2_done)}`（绝不以抽样代替全量认证）。",
        "",
        "## 3. 证据文件索引",
        "",
        "- L1 本地体检表：`02_metrics/l1_report.md`、`02_metrics/l1_metrics.csv`、`02_metrics/l1_summary.json`",
        "- 模型 A 核验主张：`03_model_A/a_diagnoses.jsonl`、`03_model_A/a_claims_verified.jsonl`",
        "- 模型 B 盲选锁定与对照：`04_model_B/b_blind_locked.jsonl`、`04_model_B/b_reveal_results.jsonl`",
        "- 共识与分歧全表：`05_validation/consensus_and_disputes.jsonl`",
        "- 调优实验清单：`06_optimization/tuning_backlog.md`、`06_optimization/tuning_backlog.json`",
        "",
    ]

    if b_audits:
        rep_lines.extend(["## 4. 模型 B 批次口径审查附注", ""])
        for aud in b_audits:
            rep_lines.append(f"- 分母问题：`{aud.get('denominator_issues')}`｜偏差提示：{aud.get('selection_bias_notes')}")
        rep_lines.append("")

    atomic_write_text(batch_dir / "FINAL_REPORT.md", "\n".join(rep_lines) + "\n")

    # Update manifest status
    manifest["finalized_at"] = utc_now_iso()
    manifest["stage"] = "finalized"
    manifest["summary_counts"] = {
        "a_diagnosed_games": len(a_diags),
        "a_valid_claims": a_valid_legal + a_valid_no_alt,
        "a_invalid_claims": a_invalid,
        "b1_locked": b1_locked_n,
        "b1_total": b1_total_n,
        "b2_done": b2_done,
        "b2_needed": b2_needed,
        "backlog_items": len(backlog_items),
    }
    atomic_write_json(batch_dir / "manifest.json", manifest)
    return manifest["summary_counts"]


def compare_batches(batch_dir_a: Path, batch_dir_b: Path, *, allow_mixed_scope: bool = False) -> dict[str, Any]:
    """Stratified cross-version comparison with comparability gates and zero-denominator protection."""
    ma = read_json(batch_dir_a / "manifest.json")
    mb = read_json(batch_dir_b / "manifest.json")
    sa = read_json(batch_dir_a / "02_metrics" / "l1_summary.json")
    sb = read_json(batch_dir_b / "02_metrics" / "l1_summary.json")

    warnings: list[str] = []
    blockers: list[str] = []

    if ma.get("rules_version") != mb.get("rules_version"):
        blockers.append(f"rules_version_mismatch:{ma.get('rules_version')}!={mb.get('rules_version')}")
    if ma.get("taxonomy_version") != mb.get("taxonomy_version"):
        blockers.append(f"taxonomy_version_mismatch:{ma.get('taxonomy_version')}!={mb.get('taxonomy_version')}")

    rooms_a = set((sa.get("by_room") or {}).keys())
    rooms_b = set((sb.get("by_room") or {}).keys())
    if rooms_a != rooms_b:
        warnings.append(f"room_distribution_differs:{sorted(rooms_a)} vs {sorted(rooms_b)}")
    obs_a = set((sa.get("by_partner_obs_mode") or {}).keys())
    obs_b = set((sb.get("by_partner_obs_mode") or {}).keys())
    if obs_a != obs_b:
        warnings.append(f"partner_obs_mode_differs:{sorted(obs_a)} vs {sorted(obs_b)}")

    if blockers and not allow_mixed_scope:
        raise ValueError("Incompatible batch comparison blocked: " + "; ".join(blockers))

    metrics_a = {m["metric_id"]: m for m in sa.get("metrics") or ()}
    metrics_b = {m["metric_id"]: m for m in sb.get("metrics") or ()}
    all_ids = sorted(set(metrics_a.keys()) | set(metrics_b.keys()))

    diffs: list[dict[str, Any]] = []
    for mid in all_ids:
        xa = metrics_a.get(mid)
        xb = metrics_b.get(mid)
        if not xa or not xb or xa.get("rate") is None or xb.get("rate") is None:
            diffs.append({
                "metric_id": mid,
                "name": (xb or xa or {}).get("name", mid),
                "rate_a": xa.get("rate") if xa else None,
                "denom_a": xa.get("denominator") if xa else 0,
                "rate_b": xb.get("rate") if xb else None,
                "denom_b": xb.get("denominator") if xb else 0,
                "delta": None,
                "status": "not_evaluable_zero_or_missing_denom",
            })
            continue
        diffs.append({
            "metric_id": mid,
            "name": xb["name"],
            "rate_a": xa["rate"],
            "denom_a": xa["denominator"],
            "ci_a": xa["ci95"],
            "rate_b": xb["rate"],
            "denom_b": xb["denominator"],
            "ci_b": xb["ci95"],
            "delta": round(float(xb["rate"]) - float(xa["rate"]), 4),
            "status": "ok",
        })

    return {
        "batch_a": ma["batch_id"],
        "batch_b": mb["batch_id"],
        "observational_only_disclaimer": "非同发牌配对实验，仅报告观察变化，不得宣称因果提升。",
        "warnings": warnings,
        "blockers": blockers,
        "overview_a": sa["overview"],
        "overview_b": sb["overview"],
        "metric_diffs": diffs,
    }
