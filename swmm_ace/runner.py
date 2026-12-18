"""部件 2：可回放录像引擎 (runner.py).

核心职责：
1. 自动判断耦合熔断（地下水 / 出流回灌汇水区 / 已有 [FILES]），安全启用 SAVE / USE RUNOFF 产流复用（配合 ADR-002 零雨量桩）；
2. 驱动 SimulationEngine 逐演算步长捕捉 4 类事件书签（首次超载、首次溢流、首次倒流、演算步长真实峰值）；
3. 单事务 SQLite WAL 落盘到 run.db，向 AI 暴露开箱即用的 run.sql(...)、run.events(...) 与 run.replay(...)。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import time
from typing import Any

from .contract import parse_canonical_sections
from .engine import EngineRunResult, PySWMMEngine, ReplayWindowResult, SimulationEngine


EVENT_TYPE_ALIASES: dict[str, str] = {
    "first_surcharge": "first_surcharge",
    "surcharge": "first_surcharge",
    "surcharge_onset": "first_surcharge",
    "first_flooding": "first_flooding",
    "flooding": "first_flooding",
    "flooding_onset": "first_flooding",
    "first_backflow": "first_backflow",
    "backflow": "first_backflow",
    "backflow_onset": "first_backflow",
    "true_peak_flood": "true_peak_flood",
    "peak_flood": "true_peak_flood",
    "true_peak_flow": "true_peak_flow",
    "peak_flow": "true_peak_flow",
}

HYDROLOGY_SECTIONS = (
    "OPTIONS",
    "EVAPORATION",
    "RAINGAGES",
    "SUBCATCHMENTS",
    "SUBAREAS",
    "INFILTRATION",
    "SNOWPACKS",
    "TIMESERIES",
)


@dataclass(frozen=True)
class EventBookmark:
    """演算步长级事件书签（支持 .time 与 .t_sec 双属性访问）."""

    event_type: str
    obj_type: str
    obj_id: str
    t_sec: float
    val: float
    note: str = ""

    @property
    def time(self) -> float:
        return self.t_sec

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_type": self.event_type,
            "obj_type": self.obj_type,
            "obj_id": self.obj_id,
            "t_sec": self.t_sec,
            "val": self.val,
            "note": self.note,
        }


class EventQueryResult:
    """事件书签查询结果封装（支持 .first()、迭代、长度与字典导出）."""

    def __init__(self, items: list[EventBookmark]) -> None:
        self._items = items

    def first(self) -> EventBookmark | None:
        return self._items[0] if self._items else None

    def all(self) -> list[EventBookmark]:
        return list(self._items)

    def to_dicts(self) -> list[dict[str, Any]]:
        return [x.to_dict() for x in self._items]

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self):
        return iter(self._items)

    def __getitem__(self, idx: int) -> EventBookmark:
        return self._items[idx]

    def __bool__(self) -> bool:
        return bool(self._items)

    def __repr__(self) -> str:
        return f"EventQueryResult(count={len(self._items)}, items={self._items!r})"


@dataclass
class RunoffCacheDecision:
    """产流复用自动判定结果."""

    eligible: bool
    hydrology_key: str
    bypass_reason: str = ""


def inspect_runoff_reuse_eligibility(inp_text: str) -> RunoffCacheDecision:
    """检查水文耦合熔断条件，并计算确定性水文缓存键（ADR-002）."""
    sections = parse_canonical_sections(inp_text)

    # 1) 若存在地下水/含水层耦合路径，自动关闭产流复用
    if sections.get("GROUNDWATER") or sections.get("AQUIFERS"):
        return RunoffCacheDecision(eligible=False, hydrology_key="", bypass_reason="检测到 GROUNDWATER/AQUIFERS 地下水耦合，自动关闭产流复用")

    # 2) 若出流口存在 Route To 汇水区回灌耦合，自动关闭产流复用
    sub_ids = {r[0] for r in sections.get("SUBCATCHMENTS", []) if r}
    for row in sections.get("OUTFALLS", []):
        if len(row) >= 5 and row[-1] in sub_ids:
            return RunoffCacheDecision(
                eligible=False,
                hydrology_key="",
                bypass_reason=f"检测到排口 {row[0]} 回灌至汇水区 {row[-1]}，自动关闭产流复用",
            )

    # 3) 若用户已手工声明 [FILES]，尊重原设置不强行覆盖
    if sections.get("FILES"):
        return RunoffCacheDecision(eligible=False, hydrology_key="", bypass_reason="模型已自定义 [FILES] 接口段，跳过自动产流复用")

    # 4) 若模型完全无汇水区，无需产流复用
    if not sections.get("SUBCATCHMENTS"):
        return RunoffCacheDecision(eligible=False, hydrology_key="", bypass_reason="模型无汇水区对象，跳过产流复用")

    # 5) 仅对水文及仿真时钟相关配置计算哈希（注意忽略纯粹动力波计算选项如 ROUTING_STEP? 不，保守起见纳入水文/时钟/单位）
    hydro_payload = {sec: sections.get(sec, []) for sec in HYDROLOGY_SECTIONS}
    serialized = json.dumps(hydro_payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    h_key = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]
    return RunoffCacheDecision(eligible=True, hydrology_key=h_key)


def _write_run_sqlite(
    db_path: Path,
    res: EngineRunResult,
    meta_info: dict[str, Any],
) -> float:
    """ADR-003：单事务 SQLite WAL 落盘（包含虚拟列 time 兼容两种 SQL 写法）."""
    t0 = time.perf_counter()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")

    with conn:
        conn.executescript(
            """
            CREATE TABLE nodes (
                t_sec REAL NOT NULL,
                time REAL GENERATED ALWAYS AS (t_sec) VIRTUAL,
                node TEXT NOT NULL,
                depth REAL NOT NULL,
                head REAL NOT NULL,
                flood_rate REAL NOT NULL,
                volume REAL NOT NULL
            );
            CREATE TABLE links (
                t_sec REAL NOT NULL,
                time REAL GENERATED ALWAYS AS (t_sec) VIRTUAL,
                link TEXT NOT NULL,
                flow REAL NOT NULL,
                depth REAL NOT NULL,
                setting REAL NOT NULL
            );
            CREATE TABLE events (
                event_type TEXT NOT NULL,
                obj_type TEXT NOT NULL,
                obj_id TEXT NOT NULL,
                t_sec REAL NOT NULL,
                time REAL GENERATED ALWAYS AS (t_sec) VIRTUAL,
                val REAL NOT NULL,
                note TEXT
            );
            CREATE TABLE node_summary (
                node TEXT PRIMARY KEY,
                hours_flooded REAL NOT NULL,
                max_rate_cms REAL NOT NULL,
                total_vol_10e6_ltr REAL NOT NULL,
                ponded_m REAL NOT NULL
            );
            CREATE TABLE link_summary (
                link TEXT PRIMARY KEY,
                link_type TEXT NOT NULL,
                max_flow_cms REAL NOT NULL,
                max_vel_mps REAL NOT NULL
            );
            CREATE TABLE run_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE INDEX idx_nodes_node_flood ON nodes(node, flood_rate);
            CREATE INDEX idx_nodes_time ON nodes(t_sec);
            CREATE INDEX idx_links_link_time ON links(link, t_sec);
            CREATE INDEX idx_events_type_obj ON events(event_type, obj_id);
            """
        )
        conn.executemany("INSERT INTO nodes (t_sec, node, depth, head, flood_rate, volume) VALUES (?, ?, ?, ?, ?, ?)", res.node_rows)
        conn.executemany("INSERT INTO links (t_sec, link, flow, depth, setting) VALUES (?, ?, ?, ?, ?)", res.link_rows)
        conn.executemany("INSERT INTO events (event_type, obj_type, obj_id, t_sec, val, note) VALUES (?, ?, ?, ?, ?, ?)", res.events)

        ns_rows = [
            (nid, info["hours"], info["max_rate_cms"], info["vol_10e6_ltr"], info["ponded_m"])
            for nid, info in res.rpt_metrics.get("node_floods", {}).items()
        ]
        if ns_rows:
            conn.executemany("INSERT INTO node_summary VALUES (?, ?, ?, ?, ?)", ns_rows)

        ls_rows = [
            (lid, info["type"], info["max_flow_cms"], info["max_vel_mps"])
            for lid, info in res.rpt_metrics.get("link_flows", {}).items()
        ]
        if ls_rows:
            conn.executemany("INSERT INTO link_summary VALUES (?, ?, ?, ?)", ls_rows)

        meta_rows = [(str(k), json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v) for k, v in meta_info.items()]
        conn.executemany("INSERT INTO run_meta VALUES (?, ?)", meta_rows)

    # 切回 DELETE journal mode 关闭 WAL 附属文件，保证 run.db 为干净的单文件 SQLite 产物
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    conn.execute("PRAGMA journal_mode=DELETE;")
    conn.close()
    return (time.perf_counter() - t0) * 1000.0


@dataclass
class RunRecording:
    """单次仿真生成的 SQLite 录像库封装，供 AI 通过 SQL、事件书签与高清重放检索."""

    run_id: str
    db_path: Path
    inp_path: Path
    steps: int
    duration_sec: float
    rpt_metrics: dict[str, Any]
    used_runoff_cache: bool
    saved_runoff_cache: bool
    runoff_cache_bypass_reason: str = ""
    runoff_cache_file: Path | None = None
    elapsed_ms: float = 0.0
    sqlite_write_ms: float = 0.0
    _engine: SimulationEngine = field(default_factory=PySWMMEngine, repr=False)

    def sql(self, query: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        """在 run.db 上执行只读 SQL 查询，返回字典列表."""
        clean_q = query.strip().upper()
        if not (clean_q.startswith("SELECT") or clean_q.startswith("WITH") or clean_q.startswith("PRAGMA") or clean_q.startswith("EXPLAIN")):
            raise ValueError("run.sql() 仅允许只读查询 (SELECT / WITH / PRAGMA / EXPLAIN)")
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        try:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def events(
        self,
        type: str | None = None,  # noqa: A002
        node: str | None = None,
        link: str | None = None,
        obj_id: str | None = None,
    ) -> EventQueryResult:
        """按事件类型或节点/管段检索演算步长级事件书签."""
        clauses: list[str] = []
        params: list[Any] = []

        if type is not None:
            norm_type = EVENT_TYPE_ALIASES.get(type.strip().lower(), type.strip())
            clauses.append("event_type = ?")
            params.append(norm_type)
        if node is not None:
            clauses.append("obj_type = 'node' AND obj_id = ?")
            params.append(node)
        elif link is not None:
            clauses.append("obj_type = 'link' AND obj_id = ?")
            params.append(link)
        elif obj_id is not None:
            clauses.append("obj_id = ?")
            params.append(obj_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.sql(
            f"SELECT event_type, obj_type, obj_id, t_sec, val, note FROM events {where_sql} ORDER BY t_sec ASC, ABS(val) DESC",
            tuple(params),
        )
        return EventQueryResult([EventBookmark(**r) for r in rows])

    def top_flooding_nodes(self, limit: int = 10) -> list[dict[str, Any]]:
        """一条 SQL 联合查询最严重积水点、首次溢流时刻、演算步长真实峰值与累计溢流量."""
        return self.sql(
            """
            SELECT e_peak.obj_id AS node,
                   e_onset.t_sec AS first_flood_sec,
                   e_peak.val AS true_peak_flood_cms,
                   COALESCE(ns.total_vol_10e6_ltr, 0.0) AS total_flood_10e6_ltr,
                   COALESCE(ns.hours_flooded, 0.0) AS hours_flooded
            FROM events e_peak
            LEFT JOIN events e_onset
              ON e_peak.obj_id = e_onset.obj_id AND e_onset.event_type = 'first_flooding'
            LEFT JOIN node_summary ns
              ON e_peak.obj_id = ns.node
            WHERE e_peak.event_type = 'true_peak_flood'
            ORDER BY e_peak.val DESC
            LIMIT ?
            """,
            (int(limit),),
        )

    def replay(
        self,
        start: float,
        end: float,
        nodes: list[str] | None = None,
        links: list[str] | None = None,
    ) -> ReplayWindowResult:
        """按需高清重放指定时间窗 [start, end] 的每一个演算步长细节."""
        with tempfile.TemporaryDirectory(prefix="swmm_ace_replay_", ignore_cleanup_errors=True) as td:
            ro_file = self.runoff_cache_file if (self.used_runoff_cache and self.runoff_cache_file and self.runoff_cache_file.exists()) else None
            return self._engine.run_replay_window(
                inp_path=self.inp_path,
                work_dir=Path(td),
                start_sec=float(start),
                end_sec=float(end),
                nodes=nodes,
                links=links,
                use_runoff_file=ro_file,
            )


class SimulationRunner:
    """部件 2 主入口：统筹产流复用缓存、演算步长录制与 SQLite 录像库管理."""

    def __init__(
        self,
        cache_dir: str | Path | None = None,
        engine: SimulationEngine | None = None,
    ) -> None:
        self.engine: SimulationEngine = engine or PySWMMEngine()
        self.cache_dir = Path(cache_dir).resolve() if cache_dir else Path(tempfile.gettempdir()) / "swmm_ace_runoff_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        inp_path: str | Path,
        work_dir: str | Path | None = None,
        db_path: str | Path | None = None,
        sample_every_sec: float = 60.0,
        reuse_runoff: bool = True,
        watch_nodes: list[str] | None = None,
        watch_links: list[str] | None = None,
        run_id: str | None = None,
    ) -> RunRecording:
        src_inp = Path(inp_path).resolve()
        if not src_inp.exists():
            raise FileNotFoundError(f"找不到输入模型文件: {src_inp}")

        inp_text = src_inp.read_text(encoding="utf-8", errors="replace")
        inp_sha = hashlib.sha256(inp_text.encode("utf-8")).hexdigest()[:12]
        rid = run_id or f"run_{inp_sha}_{int(time.time() * 1000) % 1000000}"

        # 自动产流复用决策 + 耦合熔断检查
        use_ro: Path | None = None
        save_ro: Path | None = None
        ro_cache_file: Path | None = None
        bypass_reason = ""

        if reuse_runoff:
            dec = inspect_runoff_reuse_eligibility(inp_text)
            if dec.eligible:
                ro_cache_file = self.cache_dir / f"runoff_{dec.hydrology_key}.ro"
                if ro_cache_file.exists() and ro_cache_file.stat().st_size > 0:
                    use_ro = ro_cache_file
                else:
                    save_ro = ro_cache_file
            else:
                bypass_reason = dec.bypass_reason
        else:
            bypass_reason = "调用方显式禁用产流复用 (reuse_runoff=False)"

        # 执行仿真（若未指定持久工作目录，则使用独立临时目录并在落盘后清理）
        cleanup_dir: tempfile.TemporaryDirectory[str] | None = None
        if work_dir is not None:
            wdir = Path(work_dir).resolve()
            wdir.mkdir(parents=True, exist_ok=True)
        else:
            cleanup_dir = tempfile.TemporaryDirectory(prefix=f"swmm_ace_{rid}_", ignore_cleanup_errors=True)
            wdir = Path(cleanup_dir.name)

        try:
            # 保留一份干净输入副本，供后续 run.replay() 脱离外部路径独立重放
            saved_inp = wdir / "model_snapshot.inp"
            if db_path is not None and work_dir is None:
                # 若仅指定了 db_path，把快照放到 db_path 同级 .inp.snapshot 旁
                saved_inp = Path(db_path).resolve().with_suffix(".snapshot.inp")
                saved_inp.parent.mkdir(parents=True, exist_ok=True)
            saved_inp.write_text(inp_text, encoding="utf-8")

            eng_res = self.engine.run_recorded(
                inp_path=saved_inp,
                work_dir=wdir,
                sample_every_sec=sample_every_sec,
                watch_nodes=watch_nodes,
                watch_links=watch_links,
                use_runoff_file=use_ro,
                save_runoff_file=save_ro,
            )

            final_db = Path(db_path).resolve() if db_path is not None else (wdir / "run.db")
            meta_info = {
                "run_id": rid,
                "inp_sha256": inp_sha,
                "steps": eng_res.steps,
                "duration_sec": eng_res.duration_sec,
                "sample_every_sec": sample_every_sec,
                "used_runoff_cache": eng_res.used_runoff_cache,
                "saved_runoff_cache": eng_res.saved_runoff_cache,
                "runoff_cache_bypass_reason": bypass_reason,
                "runoff_continuity_err_pct": eng_res.rpt_metrics.get("runoff_continuity_err_pct"),
                "routing_continuity_err_pct": eng_res.rpt_metrics.get("routing_continuity_err_pct"),
                "total_flood_10e6_ltr": eng_res.rpt_metrics.get("total_flood_10e6_ltr"),
                "external_outflow_10e6_ltr": eng_res.rpt_metrics.get("external_outflow_10e6_ltr"),
                "start_datetime_iso": eng_res.start_datetime_iso,
            }
            db_ms = _write_run_sqlite(final_db, eng_res, meta_info)
            total_ms = round(eng_res.elapsed_ms + db_ms, 2)

            return RunRecording(
                run_id=rid,
                db_path=final_db,
                inp_path=saved_inp if saved_inp.exists() else src_inp,
                steps=eng_res.steps,
                duration_sec=eng_res.duration_sec,
                rpt_metrics=eng_res.rpt_metrics,
                used_runoff_cache=eng_res.used_runoff_cache,
                saved_runoff_cache=eng_res.saved_runoff_cache,
                runoff_cache_bypass_reason=bypass_reason,
                runoff_cache_file=ro_cache_file,
                elapsed_ms=total_ms,
                sqlite_write_ms=round(db_ms, 2),
                _engine=self.engine,
            )
        finally:
            if cleanup_dir is not None and db_path is not None:
                cleanup_dir.cleanup()
