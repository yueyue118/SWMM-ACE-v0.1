"""Checked EPA command-line runs and mandatory hydraulic report fields."""
from __future__ import annotations

import math
from pathlib import Path
import subprocess

from .engine import parse_rpt_summary


def _validate_rpt(metrics: dict) -> None:
    if metrics.get("has_error"):
        raise ValueError(f"求解器错误 {metrics.get('error_lines', [])[:2]}")
    for field in ("routing_continuity_err_pct", "runoff_continuity_err_pct", "total_flood_10e6_ltr"):
        val = metrics.get(field)
        if val is None or not math.isfinite(val):
            raise ValueError(f"RPT 指标缺失或无效 {field}")
    loss = metrics["total_flood_10e6_ltr"]
    if loss < 0 or (loss > 0 and not metrics.get("node_floods")):
        raise ValueError("无有效溢流记录")
    for node in metrics["node_floods"].values():
        for key in ("vol_10e6_ltr", "max_rate_cms"):
            if not math.isfinite(node[key]) or node[key] < 0:
                raise ValueError(f"节点指标无效 {key}")


def _official_metrics(cli: Path, inp: Path, work: Path) -> dict:
    """Use official RPT values for benchmark decisions, the recorder for step peaks and replay."""
    work.mkdir(parents=True, exist_ok=False)
    rpt, out = work / "official.rpt", work / "official.out"
    subprocess.run([str(cli), str(inp.resolve()), str(rpt), str(out)], cwd=work,
                   check=True, timeout=60, capture_output=True)
    if not out.is_file() or not out.stat().st_size or "Node Flooding Summary" not in rpt.read_text("utf8", errors="replace"):
        raise ValueError("缺少官方求解器输出")
    metrics = parse_rpt_summary(rpt)
    _validate_rpt(metrics)
    return metrics
