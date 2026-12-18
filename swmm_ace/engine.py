"""底层仿真运行器抽象层 (engine.py).

架构解耦原则：
上层的契约、编译器、水力 Git、防作弊 CI、压力测试和 PR 流程全部依赖本模块接口。
两周落地版默认使用 PySWMMEngine（遵循 ADR-001/002/003）；未来升级大管网求解器或 C 扩展时，
只需替换 SimulationEngine 实现，上层业务代码零修改。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
import os
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any, Iterator

from pyswmm import Links, Nodes, Simulation
from swmm.toolkit import solver as swmm_solver

# 全进程唯一的 SWMM C 动态库可重入互斥锁（统领 PySWMM 与 swmm_solver.swmm_run）
_SWMM_ENGINE_LOCK = threading.RLock()


def _reset_pyswmm_singleton() -> None:
    """确保上次异常退出不会把 PySWMM 单例锁与 C 库句柄锁死在已打开状态."""
    try:
        from pyswmm.simulation import _sim_state_instance
        _sim_state_instance.sim_is_instantiated = False
    except Exception:
        pass
    try:
        swmm_solver.swmm_close()
    except Exception:
        pass


@contextmanager
def _open_guarded_sim(inp_path: Path, rpt_path: Path, out_path: Path) -> Iterator[Simulation]:
    """统一加锁并在退出/异常时确保 PySWMM 单例状态与 C 句柄彻底释放."""
    from pyswmm.simulation import _sim_state_instance
    with _SWMM_ENGINE_LOCK:
        if getattr(_sim_state_instance, "sim_is_instantiated", False):
            _reset_pyswmm_singleton()
        try:
            with Simulation(str(inp_path), reportfile=str(rpt_path), outputfile=str(out_path)) as sim:
                yield sim
        finally:
            if getattr(_sim_state_instance, "sim_is_instantiated", False):
                _reset_pyswmm_singleton()


@dataclass
class EngineRunResult:
    """单次底层仿真原始观测与报告结果."""

    steps: int
    duration_sec: float
    node_rows: list[tuple[float, str, float, float, float, float]]
    link_rows: list[tuple[float, str, float, float, float]]
    events: list[tuple[str, str, str, float, float, str]]
    rpt_metrics: dict[str, Any]
    elapsed_ms: float
    sim_obs_ms: float
    used_runoff_cache: bool = False
    saved_runoff_cache: bool = False
    start_datetime_iso: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReplayWindowResult:
    """指定时间窗与对象集合的演算步长高清重放结果（与连续运行逐位一致）."""

    start_sec: float
    end_sec: float
    steps_in_window: int
    node_records: list[dict[str, Any]]
    link_records: list[dict[str, Any]]
    elapsed_ms: float

    def peak_flood(self, node_id: str | None = None) -> dict[str, Any] | None:
        rows = [r for r in self.node_records if node_id is None or r["node"] == node_id]
        if not rows:
            return None
        return max(rows, key=lambda r: r["flood_rate"])

    def peak_flow(self, link_id: str | None = None) -> dict[str, Any] | None:
        rows = [r for r in self.link_records if link_id is None or r["link"] == link_id]
        if not rows:
            return None
        return max(rows, key=lambda r: abs(r["flow"]))


def parse_rpt_summary(rpt_path: Path) -> dict[str, Any]:
    """解析 SWMM .rpt 中的连续性误差、水量平衡、节点溢流汇总与管段峰值流量."""
    if not rpt_path.exists():
        return {"has_error": True, "error_lines": ["RPT missing"]}

    text = rpt_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    errors = [ln.strip() for ln in lines if ln.strip().startswith("ERROR ")]

    runoff_err = None
    routing_err = None
    ext_outflow = 0.0
    flood_loss = None
    final_stored = 0.0
    total_precip = 0.0

    section = ""
    dash_cnt = 0
    node_floods: dict[str, dict[str, float]] = {}
    link_flows: dict[str, dict[str, Any]] = {}

    for ln in lines:
        s = ln.strip()
        if "Runoff Quantity Continuity" in s:
            section = "runoff_c"
            continue
        elif "Flow Routing Continuity" in s:
            section = "routing_c"
            continue
        elif "Node Flooding Summary" in s:
            section = "node_flood"
            dash_cnt = 0
            continue
        elif "Link Flow Summary" in s:
            section = "link_flow"
            dash_cnt = 0
            continue
        elif s.startswith("****") and section in ("node_flood", "link_flow") and dash_cnt >= 2:
            section = ""
            continue

        if section == "runoff_c":
            if "Total Precipitation" in s:
                total_precip = float(s.split()[-1])
            elif "Continuity Error (%)" in s:
                runoff_err = float(s.split()[-1])
                section = ""
        elif section == "routing_c":
            if "External Outflow" in s:
                ext_outflow = float(s.split()[-1])
            elif "Flooding Loss" in s:
                flood_loss = float(s.split()[-1])
            elif "Final Stored Volume" in s:
                final_stored = float(s.split()[-1])
            elif "Continuity Error (%)" in s:
                routing_err = float(s.split()[-1])
                section = ""
        elif section == "node_flood":
            if s.startswith("----"):
                dash_cnt += 1
                continue
            if dash_cnt >= 2:
                if not s:
                    section = ""
                    continue
                p = s.split()
                if len(p) >= 6:
                    try:
                        node_floods[p[0]] = {
                            "hours": float(p[1]),
                            "max_rate_cms": float(p[2]),
                            "vol_10e6_ltr": float(p[5]),
                            "ponded_m": float(p[6]) if len(p) >= 7 else 0.0,
                        }
                    except ValueError:
                        pass
        elif section == "link_flow":
            if s.startswith("----"):
                dash_cnt += 1
                continue
            if dash_cnt >= 2:
                if not s:
                    section = ""
                    continue
                p = s.split()
                if len(p) >= 6:
                    try:
                        link_flows[p[0]] = {
                            "type": p[1],
                            "max_flow_cms": float(p[2]),
                            "max_vel_mps": float(p[5]) if p[1] == "CONDUIT" else 0.0,
                        }
                    except ValueError:
                        pass

    return {
        "has_error": bool(errors) or (routing_err is None) or (flood_loss is None),
        "error_lines": errors,
        "total_precip_mm": total_precip,
        "runoff_continuity_err_pct": runoff_err,
        "routing_continuity_err_pct": routing_err if routing_err is not None else 999.0,
        "external_outflow_10e6_ltr": ext_outflow,
        "total_flood_10e6_ltr": flood_loss,
        "final_stored_10e6_ltr": final_stored,
        "node_floods": node_floods,
        "link_flows": link_flows,
    }


def _inject_files_directive(inp_text: str, directive_line: str) -> str:
    """向 .inp 安全注入或替换 [FILES] 段（使用 lambda 替换避免 Windows 路径反斜杠被 re.sub 解析）."""
    block = f"[FILES]\n;;Interfacing Files\n{directive_line}\n\n"
    if re.search(r"^\s*\[FILES\]", inp_text, flags=re.IGNORECASE | re.MULTILINE):
        return re.sub(
            r"^\s*\[FILES\][^\[]*",
            lambda _: block,
            inp_text,
            count=1,
            flags=re.IGNORECASE | re.MULTILINE,
        )
    if re.search(r"^\s*\[EVAPORATION\]", inp_text, flags=re.IGNORECASE | re.MULTILINE):
        return re.sub(
            r"^\s*\[EVAPORATION\]",
            lambda _: block + "[EVAPORATION]",
            inp_text,
            count=1,
            flags=re.IGNORECASE | re.MULTILINE,
        )
    return inp_text + "\n" + block


def _apply_rain_stub_for_use_runoff(inp_text: str) -> str:
    """ADR-002：启用 USE RUNOFF 时，将外挂雨量 FILE 或长 TIMESERIES 替换为 2 行零雨量桩以消除 gage_setState I/O 税."""
    # 解析 [OPTIONS] START_DATE / END_DATE 与 [RAINGAGES] 绑定的 TIMESERIES 名称
    start_m = re.search(r"^\s*START_DATE\s+(\S+)", inp_text, flags=re.IGNORECASE | re.MULTILINE)
    end_m = re.search(r"^\s*END_DATE\s+(\S+)", inp_text, flags=re.IGNORECASE | re.MULTILINE)
    start_d = start_m.group(1) if start_m else "01/01/2000"
    end_d = end_m.group(1) if end_m else start_d

    # 提取所有 RAINGAGES 引用的 TIMESERIES 名称
    rg_match = re.search(r"^\s*\[RAINGAGES\](.*?)(?=^\s*\[|\Z)", inp_text, flags=re.IGNORECASE | re.MULTILINE | re.DOTALL)
    ts_names: list[str] = []
    if rg_match:
        for ln in rg_match.group(1).splitlines():
            code = ln.split(";", 1)[0].strip()
            if not code:
                continue
            parts = code.split()
            if len(parts) >= 6 and parts[4].upper() == "TIMESERIES":
                ts_names.append(parts[5])

    if not ts_names:
        return inp_text

    # 仅替换 TIMESERIES 段中与雨量站绑定的序列，保留其他非雨量时间序列（如有潮位/入流序列）
    ts_match = re.search(r"(^\s*\[TIMESERIES\])(.*?)(?=^\s*\[|\Z)", inp_text, flags=re.IGNORECASE | re.MULTILINE | re.DOTALL)
    if not ts_match:
        return inp_text

    ts_header = ts_match.group(1)
    ts_body = ts_match.group(2)
    rain_set = set(ts_names)
    kept_lines: list[str] = []
    for ln in ts_body.splitlines():
        code = ln.split(";", 1)[0].strip()
        if not code:
            continue
        first_tok = code.split()[0]
        if first_tok not in rain_set:
            kept_lines.append(ln)

    stub_rows: list[str] = [";;ADR-002 Rain-Stub for USE RUNOFF"]
    for name in dict.fromkeys(ts_names):
        stub_rows.append(f"{name:<15} {start_d} 00:00:00   0.0")
        stub_rows.append(f"{name:<15} {end_d} 23:55:00   0.0")

    new_ts_block = ts_header + "\n" + "\n".join(kept_lines + stub_rows) + "\n\n"
    return inp_text[: ts_match.start()] + new_ts_block + inp_text[ts_match.end() :]


class SimulationEngine(ABC):
    """底层仿真运行器抽象基类."""

    @abstractmethod
    def run_recorded(
        self,
        inp_path: Path,
        work_dir: Path,
        sample_every_sec: float = 60.0,
        watch_nodes: list[str] | None = None,
        watch_links: list[str] | None = None,
        use_runoff_file: Path | None = None,
        save_runoff_file: Path | None = None,
    ) -> EngineRunResult:
        """逐演算步长执行仿真并采集状态过程与 4 类事件书签."""

    @abstractmethod
    def run_batch_fast(self, inp_path: Path, rpt_path: Path, out_path: Path) -> dict[str, Any]:
        """无 Python 步长交互的纯求解器极速批处理."""

    @abstractmethod
    def run_replay_window(
        self,
        inp_path: Path,
        work_dir: Path,
        start_sec: float,
        end_sec: float,
        nodes: list[str] | None = None,
        links: list[str] | None = None,
        use_runoff_file: Path | None = None,
    ) -> ReplayWindowResult:
        """确定性重放指定时间窗内的每一演算步长细节."""


class PySWMMEngine(SimulationEngine):
    """基于 PySWMM 2.0.1 + swmm.toolkit 的 Windows 原生纯 Python 引擎实现."""

    def _prepare_working_inp(
        self,
        src_inp: Path,
        work_inp: Path,
        use_runoff_file: Path | None = None,
        save_runoff_file: Path | None = None,
    ) -> None:
        text = src_inp.read_text(encoding="utf-8", errors="replace")
        if use_runoff_file is not None:
            text = _apply_rain_stub_for_use_runoff(text)
            text = _inject_files_directive(text, f'USE RUNOFF "{use_runoff_file.resolve()}"')
        elif save_runoff_file is not None:
            save_runoff_file.parent.mkdir(parents=True, exist_ok=True)
            text = _inject_files_directive(text, f'SAVE RUNOFF "{save_runoff_file.resolve()}"')
        work_inp.write_text(text, encoding="utf-8")

    def run_recorded(
        self,
        inp_path: Path,
        work_dir: Path,
        sample_every_sec: float = 60.0,
        watch_nodes: list[str] | None = None,
        watch_links: list[str] | None = None,
        use_runoff_file: Path | None = None,
        save_runoff_file: Path | None = None,
    ) -> EngineRunResult:
        t0 = time.perf_counter()
        work_dir.mkdir(parents=True, exist_ok=True)
        run_inp = work_dir / "_engine_run.inp"
        run_rpt = work_dir / "_engine_run.rpt"
        run_out = work_dir / "_engine_run.out"

        # 原子写入临时 .ro，完成后再 rename 到最终缓存位置，防止并发半写入污染
        tmp_save_ro: Path | None = None
        if save_runoff_file is not None and use_runoff_file is None:
            tmp_save_ro = work_dir / f"_tmp_{os.getpid()}.ro"

        self._prepare_working_inp(
            inp_path,
            run_inp,
            use_runoff_file=use_runoff_file,
            save_runoff_file=tmp_save_ro,
        )

        node_rows: list[tuple[float, str, float, float, float, float]] = []
        link_rows: list[tuple[float, str, float, float, float]] = []

        first_surcharge: dict[str, tuple[float, float]] = {}
        first_flood: dict[str, tuple[float, float]] = {}
        first_backflow: dict[str, tuple[float, float]] = {}
        peak_flood: dict[str, tuple[float, float]] = {}
        peak_flow: dict[str, tuple[float, float]] = {}

        steps = 0
        next_sample = 0.0
        last_elapsed = 0.0
        t_start: datetime | None = None

        # ADR-001：绝不调用 Simulation.execute()，步长观测统一使用加锁与异常清理的 _open_guarded_sim
        with _open_guarded_sim(run_inp, run_rpt, run_out) as sim:
            nodes_coll = Nodes(sim)
            links_coll = Links(sim)

            if watch_nodes is not None:
                watched_n = [nodes_coll[nid] for nid in watch_nodes if nid in nodes_coll]
            else:
                watched_n = list(nodes_coll)

            if watch_links is not None:
                watched_l = [links_coll[lid] for lid in watch_links if lid in links_coll]
            else:
                watched_l = list(links_coll)

            node_meta = [(nd, nd.nodeid, float(nd.full_depth)) for nd in watched_n]
            link_meta = [(lk, lk.linkid) for lk in watched_l]

            for _ in sim:
                steps += 1
                cur = sim.current_time
                if t_start is None:
                    t_start = cur
                elapsed = (cur - t_start).total_seconds()
                last_elapsed = elapsed

                if sample_every_sec <= 0.0:
                    do_sample = True
                else:
                    do_sample = elapsed >= next_sample - 1e-6
                    if do_sample:
                        next_sample = (int(elapsed // sample_every_sec) + 1) * sample_every_sec

                for nd, nid, full_d in node_meta:
                    d = float(nd.depth)
                    fl = float(nd.flooding)
                    if full_d > 0.0 and d >= full_d - 1e-4 and nid not in first_surcharge:
                        first_surcharge[nid] = (elapsed, d)
                    if fl > 1e-5:
                        if nid not in first_flood:
                            first_flood[nid] = (elapsed, fl)
                        if nid not in peak_flood or fl > peak_flood[nid][1]:
                            peak_flood[nid] = (elapsed, fl)
                    if do_sample:
                        node_rows.append((elapsed, nid, d, float(nd.head), fl, float(nd.volume)))

                for lk, lid in link_meta:
                    q = float(lk.flow)
                    if q < -1e-4 and lid not in first_backflow:
                        first_backflow[lid] = (elapsed, q)
                    if lid not in peak_flow or abs(q) > abs(peak_flow[lid][1]):
                        peak_flow[lid] = (elapsed, q)
                    if do_sample:
                        link_rows.append((elapsed, lid, q, float(lk.depth), float(lk.current_setting)))

        sim_obs_ms = (time.perf_counter() - t0) * 1000.0

        saved_ok = False
        if tmp_save_ro is not None and tmp_save_ro.exists() and save_runoff_file is not None:
            try:
                if not save_runoff_file.exists():
                    shutil.move(str(tmp_save_ro), str(save_runoff_file))
                    saved_ok = True
                else:
                    tmp_save_ro.unlink(missing_ok=True)
            except OSError:
                tmp_save_ro.unlink(missing_ok=True)

        events: list[tuple[str, str, str, float, float, str]] = []
        for nid, (ts, val) in first_surcharge.items():
            events.append(("first_surcharge", "node", nid, ts, val, "Node reached crown/full_depth at routing step"))
        for nid, (ts, val) in first_flood.items():
            events.append(("first_flooding", "node", nid, ts, val, "Node overflow onset at routing step"))
        for lid, (ts, val) in first_backflow.items():
            events.append(("first_backflow", "link", lid, ts, val, "Negative/reverse flow detected at routing step"))
        for nid, (ts, val) in peak_flood.items():
            events.append(("true_peak_flood", "node", nid, ts, val, "Routing-step true maximum flooding rate (CMS)"))
        for lid, (ts, val) in peak_flow.items():
            events.append(("true_peak_flow", "link", lid, ts, val, "Routing-step peak flow rate (CMS)"))

        rpt_metrics = parse_rpt_summary(run_rpt)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return EngineRunResult(
            steps=steps,
            duration_sec=last_elapsed,
            node_rows=node_rows,
            link_rows=link_rows,
            events=events,
            rpt_metrics=rpt_metrics,
            elapsed_ms=elapsed_ms,
            sim_obs_ms=sim_obs_ms,
            used_runoff_cache=(use_runoff_file is not None),
            saved_runoff_cache=saved_ok,
            start_datetime_iso=t_start.isoformat() if t_start else "",
        )

    def run_batch_fast(self, inp_path: Path, rpt_path: Path, out_path: Path) -> dict[str, Any]:
        """ADR-001：使用 swmm.toolkit.solver.swmm_run 纯 C 批处理运行（统一步调互斥锁）."""
        with _SWMM_ENGINE_LOCK:
            swmm_solver.swmm_run(str(inp_path), str(rpt_path), str(out_path))
        return parse_rpt_summary(rpt_path)

    def run_replay_window(
        self,
        inp_path: Path,
        work_dir: Path,
        start_sec: float,
        end_sec: float,
        nodes: list[str] | None = None,
        links: list[str] | None = None,
        use_runoff_file: Path | None = None,
    ) -> ReplayWindowResult:
        """在完全相同的求解器配置下确定性重放 [start_sec, end_sec] 内的每一个演算步长."""
        t0 = time.perf_counter()
        work_dir.mkdir(parents=True, exist_ok=True)
        rep_inp = work_dir / "_replay.inp"
        rep_rpt = work_dir / "_replay.rpt"
        rep_out = work_dir / "_replay.out"

        self._prepare_working_inp(inp_path, rep_inp, use_runoff_file=use_runoff_file)

        node_records: list[dict[str, Any]] = []
        link_records: list[dict[str, Any]] = []
        steps_in_window = 0
        s_lo = max(0.0, float(start_sec))
        s_hi = float(end_sec)

        with _open_guarded_sim(rep_inp, rep_rpt, rep_out) as sim:
            nodes_coll = Nodes(sim)
            links_coll = Links(sim)
            target_nodes = [nodes_coll[n] for n in (nodes or []) if n in nodes_coll] if nodes is not None else list(nodes_coll)
            target_links = [links_coll[k] for k in (links or []) if k in links_coll] if links is not None else list(links_coll)

            n_meta = [(nd, nd.nodeid) for nd in target_nodes]
            l_meta = [(lk, lk.linkid) for lk in target_links]
            t_start: datetime | None = None

            for _ in sim:
                cur = sim.current_time
                if t_start is None:
                    t_start = cur
                elapsed = (cur - t_start).total_seconds()
                if elapsed < s_lo - 1e-6:
                    continue
                if elapsed > s_hi + 1e-6:
                    break
                steps_in_window += 1
                for nd, nid in n_meta:
                    node_records.append(
                        {
                            "t_sec": elapsed,
                            "node": nid,
                            "depth": float(nd.depth),
                            "head": float(nd.head),
                            "flood_rate": float(nd.flooding),
                            "volume": float(nd.volume),
                        }
                    )
                for lk, lid in l_meta:
                    link_records.append(
                        {
                            "t_sec": elapsed,
                            "link": lid,
                            "flow": float(lk.flow),
                            "depth": float(lk.depth),
                            "setting": float(lk.current_setting),
                        }
                    )

        return ReplayWindowResult(
            start_sec=s_lo,
            end_sec=s_hi,
            steps_in_window=steps_in_window,
            node_records=node_records,
            link_records=link_records,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
