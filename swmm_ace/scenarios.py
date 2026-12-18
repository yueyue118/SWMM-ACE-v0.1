"""Astlingen stress input transformations and execution of a single isolated scenario."""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import re
from typing import Any

from .official import _official_metrics, _validate_rpt
from .rules import FLOOD_TOLERANCE
from .runner import SimulationRunner


def _build_chicago_timeseries(
    total_mm: float = 64.8,
    duration_min: int = 240,
    step_min: int = 5,
    peaks: tuple[float, ...] = (0.25,),
) -> str:
    """生成等总雨量单峰/双峰芝加哥雨型 [TIMESERIES] 段."""
    n = duration_min // step_min
    weights = [0.0] * n
    for r_peak in peaks:
        t_peak = r_peak * duration_min
        for idx in range(n):
            t_mid = (idx + 0.5) * step_min
            dist = abs(t_mid - t_peak)
            weights[idx] += 1.0 / ((dist + 8.0) ** 0.78)
    scale = total_mm / sum(weights)
    vols = [round(w * scale, 3) for w in weights]

    base_dt = datetime(2008, 9, 9, 6, 0, 0)
    ts_blocks = []
    for g in range(1, 5):
        rows = [f"rain{g:<12} 09/09/2008 00:00:00   0.000"]
        for idx, v in enumerate(vols):
            dt = base_dt + timedelta(minutes=idx * step_min)
            rows.append(f"rain{g:<12} {dt.strftime('%m/%d/%Y %H:%M:%S')}   {v:.3f}")
        rows.append(f"rain{g:<12} 09/09/2008 23:55:00   0.000")
        ts_blocks.append("\n".join(rows))
    return "[TIMESERIES]\n" + "\n;\n".join(ts_blocks) + "\n\n"


def _replace_timeseries_section(inp_text: str, new_ts_block: str) -> str:
    m = re.search(r"^\s*\[TIMESERIES\].*?(?=^\s*\[|\Z)", inp_text, flags=re.IGNORECASE | re.MULTILINE | re.DOTALL)
    if not m:
        return inp_text
    return inp_text[: m.start()] + new_ts_block + inp_text[m.end() :]


def _scale_rain_timeseries(inp_text: str, factor: float) -> str:
    """按比例放大降雨 [TIMESERIES] 数值（注：SWMM [RAINGAGES] SCF 仅作用于降雪，真降雨放大须改 TIMESERIES）."""
    m = re.search(r"(^\s*\[TIMESERIES\])(.*?)(?=^\s*\[|\Z)", inp_text, flags=re.IGNORECASE | re.MULTILINE | re.DOTALL)
    if not m:
        return inp_text
    body = m.group(2)
    out_lines = []
    for ln in body.splitlines():
        s = ln.strip()
        if not s or s.startswith(";"):
            out_lines.append(ln)
            continue
        p = s.split()
        if len(p) >= 4:
            try:
                p[3] = f"{float(p[3]) * factor:.4f}"
                out_lines.append(f"{p[0]:<15} {p[1]} {p[2]}   {p[3]}")
                continue
            except ValueError:
                pass
        out_lines.append(ln)
    return inp_text[: m.start()] + m.group(1) + "\n" + "\n".join(out_lines) + "\n\n" + inp_text[m.end() :]


def _inject_control_rule(inp_text: str, rule_block: str) -> str:
    """将故障/压力控制规则准确插入 [CONTROLS] 段内（禁止附在文件尾的 [BACKDROP] 后）."""
    m = re.search(r"^\s*\[CONTROLS\]", inp_text, flags=re.IGNORECASE | re.MULTILINE)
    if m:
        idx = m.end()
        return inp_text[:idx] + "\n" + rule_block.strip() + "\n" + inp_text[idx:]
    return inp_text + "\n[CONTROLS]\n" + rule_block.strip() + "\n"


def _mutate_scenario_inp(base_inp_text: str, scenario_id: str) -> tuple[str, str]:
    """根据压力情景 ID 构造对应的物理测试 .inp 文本与描述."""
    txt = base_inp_text
    if scenario_id == "S01_chicago_front_r025":
        return _replace_timeseries_section(txt, _build_chicago_timeseries(64.8, 240, 5, (0.25,))), "等雨量芝加哥前峰暴雨 (r=0.25)"
    if scenario_id == "S02_chicago_mid_r050":
        return _replace_timeseries_section(txt, _build_chicago_timeseries(64.8, 240, 5, (0.50,))), "等雨量芝加哥中峰暴雨 (r=0.50)"
    if scenario_id == "S03_chicago_back_r075":
        return _replace_timeseries_section(txt, _build_chicago_timeseries(64.8, 240, 5, (0.75,))), "等雨量芝加哥后峰暴雨 (r=0.75)"
    if scenario_id == "S04_chicago_double_peak":
        return _replace_timeseries_section(txt, _build_chicago_timeseries(64.8, 240, 5, (0.25, 0.75))), "等雨量双峰暴雨 (r1=0.25, r2=0.75)"
    if scenario_id == "S05_rain_intensity_plus15pct":
        return _scale_rain_timeseries(txt, 1.15), "设计暴雨强度整体上浮 +15%"
    if scenario_id == "S06_tidal_outfall_rise_11m":
        txt2 = re.sub(
            r"(Out_to_WWTP\s+\S+\s+)FREE\s+NO",
            r"\g<1>FIXED      11.5            NO",
            txt, flags=re.IGNORECASE,
        )
        return txt2, "下游排口受高潮位/河道洪水位顶托 (Out_to_WWTP FIXED 11.5m)"
    if scenario_id == "S07_orifice_V3_jam_020":
        txt2 = _inject_control_rule(txt, "RULE STRESS_JAM_V3\nIF SIMULATION TIME >= 00:00:00\nTHEN ORIFICE V3 SETTING = 0.20\nPRIORITY 99")
        return txt2, "T3 调蓄池放空孔口 V3 机械卡死故障 (SETTING=0.20)"
    if scenario_id == "S08_orifice_V1_jam_030":
        txt2 = _inject_control_rule(txt, "RULE STRESS_JAM_V1\nIF SIMULATION TIME >= 00:00:00\nTHEN ORIFICE V1 SETTING = 0.30\nPRIORITY 99")
        return txt2, "主调蓄池 T1 放空孔口 V1 机械卡死故障 (SETTING=0.30)"
    if scenario_id == "S09_siltation_rough_plus25pct":
        lines = []
        in_cond = False
        for ln in txt.splitlines():
            s = ln.strip()
            if s.startswith("["):
                in_cond = s.upper() == "[CONDUITS]"
                lines.append(ln)
                continue
            if in_cond and s and not s.startswith(";"):
                p = s.split()
                if len(p) >= 5:
                    try:
                        p[4] = f"{float(p[4]) * 1.25:.4f}"
                        lines.append("  ".join(p))
                        continue
                    except ValueError:
                        pass
            lines.append(ln)
        return "\n".join(lines), "局部管道淤堵粗糙度上浮 +25%"
    if scenario_id == "S10_compound_front_plus_V3_jam":
        txt2 = _replace_timeseries_section(txt, _build_chicago_timeseries(64.8, 240, 5, (0.25,)))
        txt2 = _inject_control_rule(txt2, "RULE STRESS_JAM_V3\nIF SIMULATION TIME >= 00:00:00\nTHEN ORIFICE V3 SETTING = 0.20\nPRIORITY 99")
        return txt2, "复合极端工况：前峰暴雨 (r=0.25) + V3 闸门卡死 (0.20)"
    raise ValueError(f"未知压力情景 {scenario_id}")


def _stress_worker(args: tuple) -> dict:
    try:
        return _run_scenario(args)
    except Exception as exc:
        return {"scenario_id": args[0], "passed": False, "fail_reasons": [str(exc)]}


def _run_scenario(args: tuple) -> dict[str, Any]:
    """独立子进程执行单个压力情景仿真并持久化其录像 run.db（供 worst_case 事后重放）."""
    sc_id, cand_inp_text, sc_dir_s, cache_dir_s, criteria, cli = args
    sc_dir = Path(sc_dir_s)
    sc_dir.mkdir(parents=True, exist_ok=True)
    mut_text, desc = _mutate_scenario_inp(cand_inp_text, sc_id)
    if mut_text == cand_inp_text:
        raise ValueError(f"未能施加压力情景 {sc_id}")
    inp_file = sc_dir / "stress.inp"
    db_file = sc_dir / "run.db"
    inp_file.write_text(mut_text, encoding="utf-8")

    runner = SimulationRunner(cache_dir=Path(cache_dir_s))
    rec = runner.run(inp_file, work_dir=sc_dir, db_path=db_file, sample_every_sec=60.0, reuse_runoff=False, run_id=f"stress_{sc_id}")

    metrics = _official_metrics(cli, inp_file, sc_dir / "cli") if cli else rec.rpt_metrics
    _validate_rpt(metrics)
    nf = metrics.get("node_floods", {})
    total_flood = float(metrics.get("total_flood_10e6_ltr", 0.0))
    cso_flood = sum(float(nf.get(k, {}).get("vol_10e6_ltr", 0.0)) for k in ("CSO7", "CSO8", "CSO9", "CSO10"))
    top_nodes = rec.top_flooding_nodes(limit=1)
    worst_node = top_nodes[0]["node"] if top_nodes else None
    worst_node_rate = float(top_nodes[0]["true_peak_flood_cms"]) if top_nodes else 0.0
    worst_node_vol = float(top_nodes[0]["total_flood_10e6_ltr"]) if top_nodes else 0.0

    # 提取该最坏节点的首次溢流 / 真峰值书签
    bm_onset = rec.events(type="first_flooding", node=worst_node).first() if worst_node else None
    bm_peak = rec.events(type="true_peak_flood", node=worst_node).first() if worst_node else None
    chosen_bm = bm_onset or bm_peak

    fail_reasons: list[str] = []
    if metrics.get("has_error"):
        fail_reasons.append(f"求解器报错: {metrics.get('error_lines', [])[:1]}")
    if criteria.get("max_total_flood_10e6_ltr") is not None:
        lim = float(criteria["max_total_flood_10e6_ltr"])
        if total_flood > lim + FLOOD_TOLERANCE:
            fail_reasons.append(f"全网溢流 {total_flood:.3f} > 压力上限 {lim:.3f} ×10^6 L")
    if criteria.get("max_cso_flood_10e6_ltr") is not None:
        lim = float(criteria["max_cso_flood_10e6_ltr"])
        if cso_flood > lim + FLOOD_TOLERANCE:
            fail_reasons.append(f"CSO 溢流和 {cso_flood:.3f} > 压力上限 {lim:.3f} ×10^6 L")
    if criteria.get("max_node_flood_rate_cms") is not None:
        for nid, max_r in criteria["max_node_flood_rate_cms"].items():
            pk = rec.events(type="true_peak_flood", node=nid).first()
            val = pk.val if pk else 0.0
            if val > float(max_r) + FLOOD_TOLERANCE:
                fail_reasons.append(f"节点 {nid} 演算步真峰值 {val:.3f} > 压力上限 {max_r:.3f} CMS")

    return {
        "scenario_id": sc_id,
        "description": desc,
        "passed": len(fail_reasons) == 0,
        "fail_reasons": fail_reasons,
        "total_flood_10e6_ltr": round(total_flood, 3),
        "cso_flood_10e6_ltr": round(cso_flood, 3),
        "routing_err_pct": float(metrics.get("routing_continuity_err_pct", 0.0)),
        "worst_node": worst_node,
        "worst_node_vol_10e6_ltr": round(worst_node_vol, 3),
        "worst_node_true_peak_cms": round(worst_node_rate, 4),
        "bookmark": chosen_bm.to_dict() if chosen_bm else None,
        "db_path": str(db_file),
        "inp_path": str(inp_file),
        "elapsed_ms": rec.elapsed_ms,
    }
