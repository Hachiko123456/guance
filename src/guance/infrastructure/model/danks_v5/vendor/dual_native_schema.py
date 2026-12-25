"""Single source of truth for DanKS-DualNative-9M (`danks_v5_dual_native_v2`) C++20 physical features.

Strictly additive and 100% physically isolated from legacy `schema.py` (`danks_v5_schema_v3` &
`danks_v5_dual_shared_v1`):
  - Does NOT modify `SCHEMA_SHA256` or `SHARED_SCHEMA_SHA256`.
  - Defines exact column layout and SHA-256 lock for:
      * `dual_phys_state  [184]`  (public + partner physical features, strictly zero-peeking)
      * `dual_phys_action [N, 52]` (per-action pool bounds, partner response cost, team comp, exact 3P resp)
"""
from __future__ import annotations

import hashlib
import json

from guance.infrastructure.model.danks_v5.vendor.schema import (
    SCHEMA_SHA256,
    SHARED_SCHEMA_SHA256,
)

DUAL_NATIVE_SCHEMA_VERSION: str = "danks_v5_dual_native_v2"

# ---------------------------------------------------------------------------
# dual_phys_state [184] exact layout (strictly zero-peeking, 2-Enemy Swap == 0.0)
# ---------------------------------------------------------------------------

# [0:28] TeamComplementarity.state_comp (28d)
DN_STATE_OFFSET_TEAM_COMP: int = 0
DN_STATE_DIM_TEAM_COMP: int = 28
DN_STATE_OFFSET_PT_DOM_7: int = 0        # [0..6]
DN_STATE_OFFSET_LANE_MATCH_7: int = 7    # [7..13]
DN_STATE_OFFSET_PT_VULN_7: int = 14      # [14..20]
DN_STATE_COL_ROLE_DIFF: int = 21
DN_STATE_COL_IS_SUPPORTER: int = 22
DN_STATE_COL_IS_ATTACKER: int = 23
DN_STATE_COL_BOMB_ASYM: int = 24
DN_STATE_COL_CTRL_ASYM: int = 25
DN_STATE_COL_RACE_ADV: int = 26
DN_STATE_COL_COMP_PT_ACTIVE: int = 27

# [28:44] Merged 2-enemy unseen pool feasibility (DualBeliefNetV2._compute_unseen_feasibility, 16d)
DN_STATE_OFFSET_ENEMY_FEAS: int = 28
DN_STATE_DIM_ENEMY_FEAS: int = 16

# [44:96] Self per-rank coverage: str_cov[13] + sf_cov[13] + tube_cov[13] + plate_cov[13] (52d)
DN_STATE_OFFSET_SELF_COV: int = 44
DN_STATE_DIM_HAND_COV: int = 52
# [96:108] Self 12 combo scalars:
#   [singles, pairs, triples, bombs, low_weak_s, low_weak_p, high_ctrl_s, high_ctrl_p,
#    tube_feas, plate_feas, str_cnt, sf_cnt]
DN_STATE_OFFSET_SELF_COMBO: int = 96
DN_STATE_DIM_HAND_COMBO: int = 12

# [108:160] Partner per-rank coverage (52d; strictly 0.0 when partner_cards == 0)
DN_STATE_OFFSET_PARTNER_COV: int = 108
# [160:172] Partner 12 combo scalars (12d; strictly 0.0 when partner_cards == 0)
DN_STATE_OFFSET_PARTNER_COMBO: int = 160

# [172:176] Regime flags (4d)
DN_STATE_OFFSET_FLAGS: int = 172
DN_STATE_COL_FLAG_ONE_ENEMY: int = 172
DN_STATE_COL_FLAG_ONLY_NEXT: int = 173
DN_STATE_COL_FLAG_ONLY_PREV: int = 174
DN_STATE_COL_FLAG_PARTNER_ACTIVE: int = 175

# [176:184] Exact 3P sole-enemy 7 threats + est_turns/15 (8d; strictly 0.0 when one_enemy_flag == 0)
#   [can_finish_1t, can_finish_2t, has_bomb, has_sf, has_big_bomb, has_high_ctrl, has_5card_combo, est_turns/15]
DN_STATE_OFFSET_EXACT_3P_THREATS: int = 176
DN_STATE_DIM_EXACT_3P_THREATS: int = 8
DN_STATE_COL_EXACT_3P_EST_TURNS: int = 183

DUAL_NATIVE_STATE_DIM: int = 184

# ---------------------------------------------------------------------------
# dual_phys_action [N, 52] exact layout (strictly zero-peeking, 2-Enemy Swap == 0.0)
# ---------------------------------------------------------------------------

# [0:16] ActionPoolBoundsExtractorP24 (16d)
DN_ACT_OFFSET_POOL_BOUNDS: int = 0
DN_ACT_DIM_POOL_BOUNDS: int = 16

# [16:32] PartnerResponseCostExtractor (16d)
DN_ACT_OFFSET_PARTNER_COST: int = 16
DN_ACT_DIM_PARTNER_COST: int = 16

# [32:44] TeamComplementarity.act_comp (12d)
DN_ACT_OFFSET_TEAM_COMP: int = 32
DN_ACT_DIM_TEAM_COMP: int = 12

# [44:52] ExactSingleEnemyResponse [2, 4] flattened:
#   [next_same_kind_nb, next_by_bomb, next_can_beat_any, next_finish_1t_over,
#    prev_same_kind_nb, prev_by_bomb, prev_can_beat_any, prev_finish_1t_over]
#   (strictly 0.0 when one_enemy_flag == 0)
DN_ACT_OFFSET_EXACT_3P_RESP: int = 44
DN_ACT_DIM_EXACT_3P_RESP: int = 8

DUAL_NATIVE_ACTION_DIM: int = 52

assert DN_STATE_OFFSET_EXACT_3P_THREATS + DN_STATE_DIM_EXACT_3P_THREATS == DUAL_NATIVE_STATE_DIM
assert DN_ACT_OFFSET_EXACT_3P_RESP + DN_ACT_DIM_EXACT_3P_RESP == DUAL_NATIVE_ACTION_DIM


def _compute_dual_native_schema_sha256() -> str:
    payload = {
        "version": DUAL_NATIVE_SCHEMA_VERSION,
        "base_schema_sha256": SCHEMA_SHA256,
        "shared_schema_sha256": SHARED_SCHEMA_SHA256,
        "dual_native_state_dim": DUAL_NATIVE_STATE_DIM,
        "dual_native_action_dim": DUAL_NATIVE_ACTION_DIM,
        "state_offsets": {
            "team_comp": [DN_STATE_OFFSET_TEAM_COMP, DN_STATE_DIM_TEAM_COMP],
            "enemy_feas": [DN_STATE_OFFSET_ENEMY_FEAS, DN_STATE_DIM_ENEMY_FEAS],
            "self_cov": [DN_STATE_OFFSET_SELF_COV, DN_STATE_DIM_HAND_COV],
            "self_combo": [DN_STATE_OFFSET_SELF_COMBO, DN_STATE_DIM_HAND_COMBO],
            "partner_cov": [DN_STATE_OFFSET_PARTNER_COV, DN_STATE_DIM_HAND_COV],
            "partner_combo": [DN_STATE_OFFSET_PARTNER_COMBO, DN_STATE_DIM_HAND_COMBO],
            "flags": [DN_STATE_OFFSET_FLAGS, 4],
            "exact_3p_threats": [DN_STATE_OFFSET_EXACT_3P_THREATS, DN_STATE_DIM_EXACT_3P_THREATS],
        },
        "action_offsets": {
            "pool_bounds": [DN_ACT_OFFSET_POOL_BOUNDS, DN_ACT_DIM_POOL_BOUNDS],
            "partner_cost": [DN_ACT_OFFSET_PARTNER_COST, DN_ACT_DIM_PARTNER_COST],
            "team_comp": [DN_ACT_OFFSET_TEAM_COMP, DN_ACT_DIM_TEAM_COMP],
            "exact_3p_resp": [DN_ACT_OFFSET_EXACT_3P_RESP, DN_ACT_DIM_EXACT_3P_RESP],
        },
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


DUAL_NATIVE_SCHEMA_SHA256: str = _compute_dual_native_schema_sha256()

__all__ = [
    "DN_ACT_DIM_EXACT_3P_RESP",
    "DN_ACT_DIM_PARTNER_COST",
    "DN_ACT_DIM_POOL_BOUNDS",
    "DN_ACT_DIM_TEAM_COMP",
    "DN_ACT_OFFSET_EXACT_3P_RESP",
    "DN_ACT_OFFSET_PARTNER_COST",
    "DN_ACT_OFFSET_POOL_BOUNDS",
    "DN_ACT_OFFSET_TEAM_COMP",
    "DN_STATE_COL_BOMB_ASYM",
    "DN_STATE_COL_COMP_PT_ACTIVE",
    "DN_STATE_COL_CTRL_ASYM",
    "DN_STATE_COL_EXACT_3P_EST_TURNS",
    "DN_STATE_COL_FLAG_ONE_ENEMY",
    "DN_STATE_COL_FLAG_ONLY_NEXT",
    "DN_STATE_COL_FLAG_ONLY_PREV",
    "DN_STATE_COL_FLAG_PARTNER_ACTIVE",
    "DN_STATE_COL_IS_ATTACKER",
    "DN_STATE_COL_IS_SUPPORTER",
    "DN_STATE_COL_RACE_ADV",
    "DN_STATE_COL_ROLE_DIFF",
    "DN_STATE_DIM_ENEMY_FEAS",
    "DN_STATE_DIM_EXACT_3P_THREATS",
    "DN_STATE_DIM_HAND_COMBO",
    "DN_STATE_DIM_HAND_COV",
    "DN_STATE_DIM_TEAM_COMP",
    "DN_STATE_OFFSET_ENEMY_FEAS",
    "DN_STATE_OFFSET_EXACT_3P_THREATS",
    "DN_STATE_OFFSET_FLAGS",
    "DN_STATE_OFFSET_LANE_MATCH_7",
    "DN_STATE_OFFSET_PARTNER_COMBO",
    "DN_STATE_OFFSET_PARTNER_COV",
    "DN_STATE_OFFSET_PT_DOM_7",
    "DN_STATE_OFFSET_PT_VULN_7",
    "DN_STATE_OFFSET_SELF_COMBO",
    "DN_STATE_OFFSET_SELF_COV",
    "DN_STATE_OFFSET_TEAM_COMP",
    "DUAL_NATIVE_ACTION_DIM",
    "DUAL_NATIVE_SCHEMA_SHA256",
    "DUAL_NATIVE_SCHEMA_VERSION",
    "DUAL_NATIVE_STATE_DIM",
]
