"""Shared hydrologic calibration using the public observation time grid."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any

from swmm_api import read_inp_file

from .cold_judge import _eval_calib_bundle


HYDRO_OPT_DEFAULT_BOUNDS: dict[str, tuple[float, float]] = {
    "imperviousness": (20.0, 95.0),
    "width_scale": (0.25, 2.0),
    "slope_scale": (0.4, 2.0),
    "n_imperv": (0.006, 0.035),
    "n_perv": (0.08, 0.40),
    "storage_imperv": (0.0, 5.0),
    "storage_perv": (0.5, 14.0),
    "rate_max": (5.0, 110.0),
    "rate_min": (1.0, 25.0),
    "decay": (1.0, 10.0),
}

HYDRO_FIELD_ALIASES = {
    "imperv": "imperviousness",
    "s_imperv": "storage_imperv",
    "s_perv": "storage_perv",
    "max_rate": "rate_max",
    "min_rate": "rate_min",
}
HYDRO_OPT_ALIASES = {**HYDRO_FIELD_ALIASES, "width": "width_scale", "slope": "slope_scale"}


def _apply_hydro_opt_vector(
    inp_obj: Any,
    base_widths: dict[str, float],
    base_slopes: dict[str, float],
    target_scs: list[str],
    keys: list[str],
    vals: dict[str, float],
) -> None:
    """将优化器单组参数向量写入指定子汇水区集合（内部使用）."""
    import numpy as np

    for sc in target_scs:
        if sc not in inp_obj.SUBCATCHMENTS:
            continue
        if "imperviousness" in vals:
            inp_obj.SUBCATCHMENTS[sc].imperviousness = round(vals["imperviousness"], 2)
        if "width_scale" in vals:
            w = float(np.clip(base_widths[sc] * vals["width_scale"], 50.0, 5000.0))
            inp_obj.SUBCATCHMENTS[sc].width = round(w, 1)
        if "slope_scale" in vals:
            sl = float(np.clip(base_slopes[sc] * vals["slope_scale"], 0.1, 10.0))
            inp_obj.SUBCATCHMENTS[sc].slope = round(sl, 3)
        if "n_imperv" in vals:
            inp_obj.SUBAREAS[sc].n_imperv = round(vals["n_imperv"], 4)
        if "n_perv" in vals:
            inp_obj.SUBAREAS[sc].n_perv = round(vals["n_perv"], 3)
        if "storage_imperv" in vals:
            inp_obj.SUBAREAS[sc].storage_imperv = round(vals["storage_imperv"], 2)
        if "storage_perv" in vals:
            inp_obj.SUBAREAS[sc].storage_perv = round(vals["storage_perv"], 2)
        if "rate_max" in vals:
            inp_obj.INFILTRATION[sc].rate_max = round(vals["rate_max"], 2)
        if "rate_min" in vals:
            inp_obj.INFILTRATION[sc].rate_min = round(min(vals["rate_min"], float(inp_obj.INFILTRATION[sc].rate_max)), 2)
        if "decay" in vals:
            inp_obj.INFILTRATION[sc].decay = round(vals["decay"], 2)


def hydro_parameters(inp, sc):
    """Values returned by the optimizer and by the native network inspector."""
    return {
        "imperviousness": float(inp.SUBCATCHMENTS[sc].imperviousness),
        "width": float(inp.SUBCATCHMENTS[sc].width),
        "slope": float(inp.SUBCATCHMENTS[sc].slope),
        "n_imperv": float(inp.SUBAREAS[sc].n_imperv),
        "n_perv": float(inp.SUBAREAS[sc].n_perv),
        "storage_imperv": float(inp.SUBAREAS[sc].storage_imperv),
        "storage_perv": float(inp.SUBAREAS[sc].storage_perv),
        "rate_max": float(inp.INFILTRATION[sc].rate_max),
        "rate_min": float(inp.INFILTRATION[sc].rate_min),
        "decay": float(inp.INFILTRATION[sc].decay),
    }


def _run_scipy_hydro_optimizer(
    start_inp_path: Path,
    base_inp_path: Path,
    obs_bundle: dict[str, Any],
    work_dir: Path,
    cli: Path,
    params: list[str] | None = None,
    subcatchments: list[str] | None = None,
    bounds_override: dict[str, tuple[float, float]] | None = None,
    max_evals: int = 100,
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    """对称有界 scipy.optimize Powell 水文率定器（仅使用公开暴雨，严格限评估次数）."""
    import numpy as np
    from scipy.optimize import minimize

    work_dir.mkdir(parents=True, exist_ok=True)
    bounds_map = dict(HYDRO_OPT_DEFAULT_BOUNDS)
    if bounds_override:
        bounds_map.update(bounds_override)

    default_keys = [
        "imperviousness",
        "width_scale",
        "slope_scale",
        "n_imperv",
        "n_perv",
        "storage_imperv",
        "storage_perv",
        "rate_max",
        "rate_min",
    ]
    raw_keys = params if params else default_keys
    keys: list[str] = []
    for rk in raw_keys:
        k = HYDRO_OPT_ALIASES.get(str(rk).strip().lower(), str(rk).strip().lower())
        if k in bounds_map and k not in keys:
            keys.append(k)
    if not keys:
        keys = default_keys

    base_inp = read_inp_file(str(base_inp_path))
    start_inp = read_inp_file(str(start_inp_path))
    all_scs = list(base_inp.SUBCATCHMENTS.keys())
    target_scs = [sc for sc in (subcatchments or all_scs) if sc in base_inp.SUBCATCHMENTS]
    if not target_scs:
        target_scs = all_scs

    base_widths = {k: float(v.width) for k, v in base_inp.SUBCATCHMENTS.items()}
    base_slopes = {k: float(v.slope) for k, v in base_inp.SUBCATCHMENTS.items()}
    max_evals = max(20, min(int(max_evals), 120))

    # 从当前模型均值热启动归一化向量 u0；若处于边界角落（未率定初始值），自动切到区间内部防退化
    u0_list: list[float] = []
    for k in keys:
        lo, hi = bounds_map[k]
        if k == "imperviousness":
            cur = float(np.mean([start_inp.SUBCATCHMENTS[sc].imperviousness for sc in target_scs]))
        elif k == "width_scale":
            cur = float(np.mean([float(start_inp.SUBCATCHMENTS[sc].width) / max(base_widths[sc], 1e-6) for sc in target_scs]))
        elif k == "slope_scale":
            cur = float(np.mean([float(start_inp.SUBCATCHMENTS[sc].slope) / max(base_slopes[sc], 1e-6) for sc in target_scs]))
        elif k in ("n_imperv", "n_perv", "storage_imperv", "storage_perv"):
            cur = float(np.mean([getattr(start_inp.SUBAREAS[sc], k) for sc in target_scs]))
        else:
            cur = float(np.mean([getattr(start_inp.INFILTRATION[sc], k) for sc in target_scs]))
        u_norm = float((cur - lo) / max(hi - lo, 1e-9))
        u0_list.append(u_norm if 0.12 < u_norm < 0.88 else 0.45)
    u0 = np.asarray(u0_list, dtype=float)

    eval_count, best_score, best_vals = 0, 1e9, None

    def _loss(u_vec: Any) -> float:
        nonlocal eval_count, best_score, best_vals
        eval_count += 1
        uc = np.clip(u_vec, 0.0, 1.0)
        vals = {k: float(bounds_map[k][0] + uc[i] * (bounds_map[k][1] - bounds_map[k][0])) for i, k in enumerate(keys)}
        inp_c = read_inp_file(str(start_inp_path))
        _apply_hydro_opt_vector(inp_c, base_widths, base_slopes, target_scs, keys, vals)
        try:
            # toolkit 与官方 CLI 的最后一条报告时间可能不同。以契约中的 CLI
            # 计算观测时刻的损失，整个候选仿真目录在本次调用结束时释放。
            with tempfile.TemporaryDirectory(dir=work_dir) as temp:
                path = Path(temp) / "candidate.inp"
                inp_c.write_file(str(path))
                cal = _eval_calib_bundle(path, obs_bundle, Path(temp), cli)
        except (ValueError, subprocess.SubprocessError):
            return 1e6
        score = float((1.0 - cal["min_nse"]) + (1.0 - cal["mean_nse"]) + 0.05 * cal["mean_abs_pbias_pct"])
        if not math.isfinite(score):
            return 1e6
        if score < best_score:
            best_score = score
            best_vals = vals
        return score

    t0 = time.perf_counter()
    minimize(_loss, u0, method="Powell", options={"maxfev": max_evals, "ftol": 1e-4})
    dt = round(time.perf_counter() - t0, 2)
    if best_vals is None:
        raise ValueError("水文优化未获得可对齐的求解序列，请检查模拟时钟与观测数据。")

    # 提取对各子汇水区的实际标定参数字典
    final_inp = read_inp_file(str(start_inp_path))
    _apply_hydro_opt_vector(final_inp, base_widths, base_slopes, target_scs, keys, best_vals)
    per_sc = {sc: hydro_parameters(final_inp, sc) for sc in target_scs}
    meta = {
        "evals_used": eval_count,
        "elapsed_sec": dt,
        "optimized_keys": keys,
        "target_subcatchments": target_scs,
        "best_global_vals": {k: round(v, 4) for k, v in best_vals.items()},
    }
    return per_sc, meta
