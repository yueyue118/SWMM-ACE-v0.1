"""Compare two measured branch snapshots without workspace access or solver calls."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any


@dataclass
class NodeHydraulicDiff:
    node: str
    vol_a_10e6_ltr: float
    vol_b_10e6_ltr: float
    vol_delta_10e6_ltr: float
    true_peak_a_cms: float
    true_peak_b_cms: float
    true_peak_delta_cms: float
    onset_a_sec: float | None
    onset_b_sec: float | None
    onset_shift_sec: float | None

    def _onset_text(self) -> str:
        if self.onset_shift_sec is not None:
            return f"{self.onset_shift_sec:+.0f}s"
        if self.onset_a_sec is not None and self.onset_b_sec is None:
            return "消除溢流"
        if self.onset_a_sec is None and self.onset_b_sec is not None:
            return "新增溢流"
        return "-"


@dataclass
class DiffReport:
    """两分支间的工程动作、造价与物理结果（溢流量/真峰值/首发时刻）全面对比."""

    branch_a: str
    branch_b: str
    patches_only_in_a: list[str]
    patches_only_in_b: list[str]
    patches_shared: list[str]
    cost_a_cny: float
    cost_b_cny: float
    cost_delta_cny: float
    total_flood_a_10e6_ltr: float
    total_flood_b_10e6_ltr: float
    total_flood_delta_10e6_ltr: float
    routing_err_a_pct: float
    routing_err_b_pct: float
    node_diffs: list[NodeHydraulicDiff] = field(default_factory=list)

    def summary_text(self) -> str:
        lines = [
            f"=== Diff: {self.branch_a} -> {self.branch_b} ===",
            f"动作差异: -仅{self.branch_a}={len(self.patches_only_in_a)} | "
            f"+仅{self.branch_b}={len(self.patches_only_in_b)} | 相同={len(self.patches_shared)}",
            f"造价变化: {self.cost_a_cny:,.0f} -> {self.cost_b_cny:,.0f} 元 "
            f"(差值 {self.cost_delta_cny:+,.0f} 元)",
            f"全网溢流: {self.total_flood_a_10e6_ltr:.3f} -> {self.total_flood_b_10e6_ltr:.3f} "
            f"×10^6 L (差值 {self.total_flood_delta_10e6_ltr:+.3f} ×10^6 L)",
            "主要节点变化 (按体积变化幅度排序):",
        ]
        for nd in self.node_diffs[:8]:
            lines.append(
                f"  - {nd.node:<6}: 溢流 {nd.vol_a_10e6_ltr:.3f}->{nd.vol_b_10e6_ltr:.3f} "
                f"({nd.vol_delta_10e6_ltr:+.3f}×10^6L), "
                f"真峰值 {nd.true_peak_a_cms:.3f}->{nd.true_peak_b_cms:.3f} "
                f"({nd.true_peak_delta_cms:+.3f} CMS), 首发时刻: {nd._onset_text()}"
            )
        return "\n".join(lines)


def _patch_difference(patches: list[str], other: list[str]) -> tuple[list[str], list[str]]:
    """Match patches one-to-one, preserving their order and multiplicity."""
    remaining = Counter(other)
    unmatched, shared = [], []
    for raw in patches:
        if remaining[raw]:
            shared.append(raw)
            remaining[raw] -= 1
        else:
            unmatched.append(raw)
    return unmatched, shared


def _node_diffs(ms_a: dict[str, Any], ms_b: dict[str, Any]) -> list[NodeHydraulicDiff]:
    """Use report volumes and routing-step event peaks and onset times."""
    rpt_a, rpt_b = ms_a["rpt_metrics"], ms_b["rpt_metrics"]
    nf_a = rpt_a.get("node_floods", {})
    nf_b = rpt_b.get("node_floods", {})
    pk_a = {e["obj_id"]: float(e["val"]) for e in ms_a.get("events_peak_flood", [])}
    pk_b = {e["obj_id"]: float(e["val"]) for e in ms_b.get("events_peak_flood", [])}
    on_a = {e["obj_id"]: float(e["t_sec"]) for e in ms_a.get("events_flood_onset", [])}
    on_b = {e["obj_id"]: float(e["t_sec"]) for e in ms_b.get("events_flood_onset", [])}

    all_nodes = sorted(set(nf_a) | set(nf_b) | set(pk_a) | set(pk_b))
    node_diffs: list[NodeHydraulicDiff] = []
    for nid in all_nodes:
        va = float(nf_a.get(nid, {}).get("vol_10e6_ltr", 0.0))
        vb = float(nf_b.get(nid, {}).get("vol_10e6_ltr", 0.0))
        ta = pk_a.get(nid, 0.0)
        tb = pk_b.get(nid, 0.0)
        oa = on_a.get(nid)
        ob = on_b.get(nid)
        oshift = (ob - oa) if (oa is not None and ob is not None) else None
        node_diffs.append(
            NodeHydraulicDiff(
                node=nid,
                vol_a_10e6_ltr=round(va, 3),
                vol_b_10e6_ltr=round(vb, 3),
                vol_delta_10e6_ltr=round(vb - va, 3),
                true_peak_a_cms=round(ta, 4),
                true_peak_b_cms=round(tb, 4),
                true_peak_delta_cms=round(tb - ta, 4),
                onset_a_sec=oa,
                onset_b_sec=ob,
                onset_shift_sec=round(oshift, 1) if oshift is not None else None,
            )
        )
    node_diffs.sort(key=lambda x: abs(x.vol_delta_10e6_ltr), reverse=True)
    return node_diffs


def compare_branches(
    a_name: str, b_name: str, meta_a: dict[str, Any], meta_b: dict[str, Any]
) -> DiffReport:
    """Calculate signed changes from branch A to branch B."""
    pa, pb = meta_a["patches"], meta_b["patches"]
    only_a, shared = _patch_difference(pa, pb)
    only_b, _ = _patch_difference(pb, pa)
    ms_a, ms_b = meta_a["metrics_summary"], meta_b["metrics_summary"]
    rpt_a, rpt_b = ms_a["rpt_metrics"], ms_b["rpt_metrics"]
    cost_a = float(meta_a.get("estimated_cost_cny", 0.0))
    cost_b = float(meta_b.get("estimated_cost_cny", 0.0))
    fl_a = float(rpt_a.get("total_flood_10e6_ltr", 0.0))
    fl_b = float(rpt_b.get("total_flood_10e6_ltr", 0.0))

    return DiffReport(
        branch_a=a_name,
        branch_b=b_name,
        patches_only_in_a=only_a,
        patches_only_in_b=only_b,
        patches_shared=shared,
        cost_a_cny=cost_a,
        cost_b_cny=cost_b,
        cost_delta_cny=round(cost_b - cost_a, 2),
        total_flood_a_10e6_ltr=fl_a,
        total_flood_b_10e6_ltr=fl_b,
        total_flood_delta_10e6_ltr=round(fl_b - fl_a, 3),
        routing_err_a_pct=float(rpt_a.get("routing_continuity_err_pct", 0.0)),
        routing_err_b_pct=float(rpt_b.get("routing_continuity_err_pct", 0.0)),
        node_diffs=_node_diffs(ms_a, ms_b),
    )
