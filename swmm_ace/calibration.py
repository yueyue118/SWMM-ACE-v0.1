"""Time-aligned public flow scoring. This module does not read observation files."""

from __future__ import annotations

from typing import Any

import numpy as np


def _paired(obs, sim):
    o, s = np.asarray(obs, dtype=float), np.asarray(sim, dtype=float)
    if o.ndim != 1 or len(o) < 2 or o.shape != s.shape or not (np.isfinite(o).all() and np.isfinite(s).all()):
        raise ValueError("观测和仿真须是等长、有限且至少含两个样本的一维序列")
    return o, s


def _compute_nse(obs, sim) -> float:
    o, s = _paired(obs, sim)
    denom = float(np.sum((o - o.mean()) ** 2))
    if denom <= 1e-12:
        raise ValueError("常量观测的 NSE 未定义")
    return float(1.0 - np.sum((o - s) ** 2) / denom)


def _compute_pbias(obs, sim) -> float:
    o, s = _paired(obs, sim)
    if abs(float(o.sum())) <= 1e-12:
        raise ValueError("零总量观测的 PBIAS 未定义")
    return float(100.0 * np.sum(s - o) / o.sum())


def _flow_times(df) -> np.ndarray:
    """Astlingen 的首条 OUT 记录位于第一个报告间隔结束时，报告与模拟同时开始。"""
    if len(df.index) < 2:
        raise ValueError("OUT 缺少连续的报告时刻")
    t = np.asarray((df.index - df.index[0]).total_seconds(), dtype=float)
    if not np.isfinite(t).all() or t[1] <= 0 or not np.allclose(np.diff(t), t[1], rtol=0, atol=1e-4):
        raise ValueError("OUT 时间戳重复、倒序或缺失")
    return t + t[1]


def _score_flow_frame(df, obs_bundle: dict[str, Any]) -> dict[str, Any]:
    """在完整观测时间轴上对 OUT 流量做线性插值，拒绝缺样、越界与非有限值。"""
    t_obs = np.asarray(obs_bundle["t_sec"], dtype=float)
    t_out = _flow_times(df)
    if (t_obs.ndim != 1 or len(t_obs) < 2 or not np.isfinite(t_obs).all()
            or np.any(np.diff(t_obs) <= 0) or t_obs[0] < 0 or t_obs[-1] > t_out[-1]):
        raise ValueError("观测时间戳须严格递增且位于本次仿真时域内")
    monitors = obs_bundle["monitor_links"]
    if not monitors or len(set(monitors)) != len(monitors) or set(monitors) != set(obs_bundle["links"]):
        raise ValueError("监测断面清单为空、重复或与观测不一致")
    # 旧观测含 t=0。该基准的锁定 CONDUITS 中五个监测管段初始流量均为零。
    t = np.r_[0.0, t_out]
    per_link = {}
    for lid in monitors:
        key = ("link", lid, "flow")
        if key not in df:
            raise ValueError(f"OUT 缺少监测断面 {lid}")
        values = np.asarray(df[key], dtype=float)
        if values.shape != t_out.shape or not np.isfinite(values).all():
            raise ValueError(f"断面 {lid} 流量缺失或无效")
        sim = np.interp(t_obs, t, np.r_[0.0, values])
        obs = obs_bundle["links"][lid]
        per_link[lid] = {"nse": _compute_nse(obs, sim), "pbias_pct": _compute_pbias(obs, sim)}
    return {
        "per_link": per_link,
        "n_steps": int(len(t_obs)),
        "report_step_sec": float(t_out[0]),
        "alignment": "OUT_linear_at_observation_times",
        "mean_nse": float(np.mean([v["nse"] for v in per_link.values()])),
        "min_nse": min(v["nse"] for v in per_link.values()),
        "mean_abs_pbias_pct": float(np.mean([abs(v["pbias_pct"]) for v in per_link.values()])),
    }


def _check_calibration(cal: dict, acc: dict) -> dict[str, bool]:
    tests = {
        "min_public_mean_nse": cal["mean_nse"] >= acc["min_public_mean_nse"],
        "max_public_mean_abs_pbias_pct": cal["mean_abs_pbias_pct"] <= acc["max_public_mean_abs_pbias_pct"],
    }
    if "min_public_link_nse" in acc:
        tests["min_public_link_nse"] = cal["min_nse"] >= acc["min_public_link_nse"]
    return tests
