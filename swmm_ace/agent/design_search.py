"""Original bounded retrofit search. No model editing, constraint checks or solver here."""

from __future__ import annotations

import math
from typing import Any

KEEP_CURRENT = "KEEP_CURRENT"
REVERT_BASE = "REVERT_BASE"

DESIGN_DN_TABLE: dict[str, float] = {
    "DN300": 0.30,
    "DN400": 0.40,
    "DN500": 0.50,
    "DN600": 0.60,
    "DN800": 0.80,
    "DN1000": 1.00,
    "DN1200": 1.20,
    "DN1500": 1.50,
    "DN1800": 1.80,
    "DN2000": 2.00,
}

DESIGN_STORAGE_VOLS: list[float] = [0.0, 250.0, 500.0, 800.0, 1100.0, 1500.0, 2000.0, 2600.0, 3200.0]


def _pipe_moves(current: float, base: float) -> list[str]:
    """Preserve the incumbent exactly. Only deliberate upgrades use nominal sizes."""
    moves = [KEEP_CURRENT]
    if not math.isclose(current, base, abs_tol=1e-9):
        moves.append(REVERT_BASE)
    # Retain the original five-size forward window. A nominal incumbent occupies
    # one slot, whereas a non-nominal incumbent is separate from all five DNs.
    window = [dn for dn, size in DESIGN_DN_TABLE.items() if size >= current - 1e-9][:5]
    moves.extend(dn for dn in window if DESIGN_DN_TABLE[dn] > max(current, base) + 1e-9)
    return moves


def _run_design_coordinate_search(
    conduit_ids: list[str],
    storage_ids: list[str],
    init_conduit_dn: dict[str, float | str],
    init_storage_vol: dict[str, float],
    eval_fn: Any,
    max_evals: int = 60,
    *,
    base_diameters: dict[str, float] | None = None,
    ledger: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, str], dict[str, float], dict[str, Any] | None, dict[str, Any]]:
    """Two coordinate sweeps, followed by the archived local volume refinement."""
    limit = max(0, min(int(max_evals), 60))
    choices = {}
    for cid in conduit_ids:
        raw = init_conduit_dn[cid]
        current = DESIGN_DN_TABLE[raw] if isinstance(raw, str) and raw in DESIGN_DN_TABLE else float(raw)
        choices[cid] = _pipe_moves(current, current if base_diameters is None else base_diameters[cid])
    best_c = {cid: KEEP_CURRENT for cid in conduit_ids}
    best_s = dict(init_storage_vol)
    best_score = math.inf
    best_res = None
    selected = None
    rows = [] if ledger is None else ledger

    def attempt(pipes, volumes):
        nonlocal best_score, best_res, best_c, best_s, selected
        if len(rows) >= limit:
            return
        result = eval_fn(pipes, volumes)
        score = float(result.get("score", math.inf))
        valid = bool(result.get("valid")) and math.isfinite(score)
        # Explicit allow-list keeps INP bytes, private branch state and reports out of the log.
        row = {key: result[key] for key in ("candidate_sha256", "cost_cny", "errors") if key in result}
        row.update(attempt=len(rows) + 1, conduits=dict(pipes), storages=dict(volumes),
                   valid=valid, score=score if valid else None, solver_runs=result.get("solver_runs", 0))
        rows.append(row)
        if valid and score < best_score:
            best_score, best_res, selected = score, result, len(rows)
            best_c, best_s = dict(pipes), dict(volumes)

    attempt(best_c, best_s)
    for _ in range(2):
        before = best_score
        for cid in conduit_ids:
            for move in choices[cid]:
                if len(rows) >= limit:
                    break
                if move != best_c[cid]:
                    attempt({**best_c, cid: move}, best_s)
        for nid in storage_ids:
            for vol in DESIGN_STORAGE_VOLS:
                if len(rows) >= limit:
                    break
                if abs(vol - best_s[nid]) >= 1e-3:
                    attempt(best_c, {**best_s, nid: vol})
        if best_score >= before or len(rows) >= limit:
            break

    for nid in storage_ids:
        if len(rows) >= limit or best_s[nid] <= 0.0:
            break
        center = best_s[nid]
        for delta in (-250.0, -100.0, 100.0, 250.0):
            vol = round(center + delta, 1)
            if vol >= 100.0:
                attempt(best_c, {**best_s, nid: vol})
    return best_c, best_s, best_res, {
        "evals_used": len(rows), "selected_attempt": selected,
        "best_score": None if best_res is None else round(best_score, 4),
        "solver_runs": sum(row["solver_runs"] for row in rows),
    }
