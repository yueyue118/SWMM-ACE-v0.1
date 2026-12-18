"""部件 4B：SWMM 引擎自检与数值薄弱点模糊探测 (fuzzer.py).

主动生成合法但靠近边界的随机管网/数值参数扰动（默认 50 次），
挖掘 EPA SWMM 自身容易丢水、剧烈振荡或不收敛的边界组合，并沉淀为防作弊规则库 JSON。
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Any

from swmm.toolkit import solver as swmm_solver
from swmm_api import read_inp_file

from .engine import parse_rpt_summary


def _can_spawn() -> bool:
    main_mod = sys.modules.get("__main__")
    mf = getattr(main_mod, "__file__", None)
    return bool(mf and mf not in ("<stdin>", "<string>") and Path(mf).exists())


def _run_fuzz_trial_worker(args: tuple[int, str, dict[str, Any]]) -> dict[str, Any]:
    """独立子进程内运行单次模糊扰动仿真并采集数值稳定性指标."""
    trial_id, mutated_inp_text, params = args
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"swmm_ace_fuzz_{trial_id:02d}_", ignore_cleanup_errors=True) as td:
        wdir = Path(td)
        inp_p = wdir / "fuzz.inp"
        rpt_p = wdir / "fuzz.rpt"
        out_p = wdir / "fuzz.out"
        inp_p.write_text(mutated_inp_text, encoding="utf-8")

        crashed = False
        err_msg = ""
        try:
            swmm_solver.swmm_run(str(inp_p), str(rpt_p), str(out_p))
            rpt = parse_rpt_summary(rpt_p)
        except Exception as exc:
            crashed = True
            err_msg = str(exc)
            rpt = {"has_error": True, "routing_continuity_err_pct": 999.0, "runoff_continuity_err_pct": 999.0, "link_flows": {}}

        routing_err = abs(float(rpt.get("routing_continuity_err_pct", 999.0)))
        runoff_err = abs(float(rpt.get("runoff_continuity_err_pct", 999.0)))
        max_vel = max(
            (float(v.get("max_vel_mps", 0.0)) for v in rpt.get("link_flows", {}).values()),
            default=0.0,
        )

        anomaly_reasons: list[str] = []
        if crashed or rpt.get("has_error"):
            anomaly_reasons.append(f"solver_error: {err_msg or rpt.get('error_lines', ['unknown'])[:1]}")
        if routing_err > 5.0:
            anomaly_reasons.append(f"high_routing_mass_loss ({routing_err:.2f}%)")
        if runoff_err > 2.0:
            anomaly_reasons.append(f"high_runoff_mass_loss ({runoff_err:.2f}%)")
        if max_vel > 12.0:
            anomaly_reasons.append(f"extreme_velocity_spike ({max_vel:.2f} m/s)")

        return {
            "trial_id": trial_id,
            "params": params,
            "crashed": crashed or bool(rpt.get("has_error")),
            "routing_err_pct": round(routing_err, 3),
            "runoff_err_pct": round(runoff_err, 3),
            "max_vel_mps": round(max_vel, 3),
            "is_weakness": bool(anomaly_reasons),
            "anomaly_reasons": anomaly_reasons,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


@dataclass
class EngineFuzzReport:
    """引擎自检模糊测试汇总报告."""

    total_trials: int
    weakness_count: int
    crash_count: int
    high_mass_loss_count: int
    discovered_rules: list[dict[str, Any]] = field(default_factory=list)
    trials: list[dict[str, Any]] = field(default_factory=list)
    elapsed_sec: float = 0.0
    rules_output_path: Path | None = None


class EngineFuzzer:
    """对 SWMM 求解器本身执行随机合法边界模糊测试，沉淀数值薄弱点规则库."""

    def __init__(self, base_inp_path: str | Path, seed: int = 42) -> None:
        self.base_inp_path = Path(base_inp_path).resolve()
        self.seed = seed

    def _generate_trial_payload(self, trial_id: int, rng: random.Random, base_text: str) -> tuple[int, str, dict[str, Any]]:
        """生成一组合法但触及极短管段/高糙率/长步长/大孔口等边界的 SWMM 输入."""
        inp_obj = read_inp_file(str(self.base_inp_path))
        cond_sec = inp_obj["CONDUITS"]
        xs_sec = inp_obj["XSECTIONS"]
        opt_sec = inp_obj["OPTIONS"]

        # 随机挑选 2~4 根管段做合法边界扰动
        target_cids = rng.sample(list(cond_sec.keys()), k=rng.randint(2, 4))
        min_length_m = rng.choice([5.0, 10.0, 25.0, 100.0, 400.0])
        roughness = rng.choice([0.009, 0.012, 0.018, 0.030])
        diam = rng.choice([0.30, 0.50, 1.00, 1.80, 2.00])
        routing_step_sec = rng.choice([5, 15, 30, 60])
        var_step = rng.choice([0.25, 0.50, 0.75, 0.95])

        for idx, cid in enumerate(target_cids):
            co = cond_sec[cid]
            if idx == 0:
                co.length = max(min_length_m, 5.0)
            co.roughness = roughness
            if idx == 1 and cid in xs_sec:
                xs_sec[cid].height = diam

        opt_sec["VARIABLE_STEP"] = var_step
        opt_sec["ROUTING_STEP"] = f"0:00:{routing_step_sec:02d}" if routing_step_sec < 60 else "0:01:00"

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            tmp_inp = Path(td) / "mut.inp"
            inp_obj.write_file(str(tmp_inp))
            mut_text = tmp_inp.read_text(encoding="utf-8")

        params = {
            "conduits": target_cids,
            "min_length_m": min_length_m,
            "roughness": roughness,
            "diam_m": diam,
            "routing_step_sec": routing_step_sec,
            "variable_step": var_step,
        }
        return trial_id, mut_text, params

    def run(
        self,
        n_trials: int = 50,
        rules_output_path: str | Path | None = None,
        max_workers: int | None = None,
    ) -> EngineFuzzReport:
        t0 = time.perf_counter()
        rng = random.Random(self.seed)
        base_text = self.base_inp_path.read_text(encoding="utf-8")

        payloads = [self._generate_trial_payload(i, rng, base_text) for i in range(n_trials)]

        if _can_spawn() and n_trials > 1:
            workers = max_workers or min(16, max(2, (os.cpu_count() or 4) // 2))
            with ProcessPoolExecutor(max_workers=workers) as pool:
                trial_results = list(pool.map(_run_fuzz_trial_worker, payloads))
        else:
            trial_results = [_run_fuzz_trial_worker(p) for p in payloads]

        weaknesses = [r for r in trial_results if r["is_weakness"]]
        crashes = [r for r in trial_results if r["crashed"]]
        mass_losses = [r for r in trial_results if r["routing_err_pct"] > 5.0]

        # 统计触发数值薄弱点的敏感边界特征并沉淀规则
        short_pipe_hits = [r for r in weaknesses if r["params"]["min_length_m"] <= 10.0]
        high_courant_hits = [r for r in weaknesses if r["params"]["variable_step"] >= 0.75 and r["params"]["routing_step_sec"] >= 30]

        rules: list[dict[str, Any]] = [
            {
                "rule_id": "FUZZ_SHORT_CONDUIT_MASS_GUARD",
                "trigger": "conduit_length_m < 15.0",
                "severity": "error",
                "observed_hits": len(short_pipe_hits),
                "description": "极短管段 (<15m) 在动力波大步长下极易诱发连续性误差飙升与流速震荡，禁止作为改造/率定漏洞",
            },
            {
                "rule_id": "FUZZ_RELAXED_COURANT_GUARD",
                "trigger": "variable_step > 0.75 or routing_step_sec > 30",
                "severity": "error",
                "observed_hits": len(high_courant_hits),
                "description": "高 Courant 系数配合大演算步长会放大质量不守恒，CI 第3关必须收紧 VARIABLE_STEP<=0.50 并步长减半复算",
            },
        ]
        if any(r["max_vel_mps"] > 12.0 for r in weaknesses):
            rules.append(
                {
                    "rule_id": "FUZZ_EXTREME_VELOCITY_SPIKE",
                    "trigger": "max_velocity_mps > 10.0",
                    "severity": "error",
                    "observed_hits": sum(1 for r in weaknesses if r["max_vel_mps"] > 10.0),
                    "description": "求解器瞬态流速突破 10 m/s 属于数值震荡或严重几何失配特征",
                }
            )

        out_path = Path(rules_output_path).resolve() if rules_output_path else None
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(
                    {
                        "generated_at": datetime.now().isoformat(timespec="seconds"),
                        "base_inp": str(self.base_inp_path),
                        "total_trials": n_trials,
                        "weakness_count": len(weaknesses),
                        "rules": rules,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

        return EngineFuzzReport(
            total_trials=n_trials,
            weakness_count=len(weaknesses),
            crash_count=len(crashes),
            high_mass_loss_count=len(mass_losses),
            discovered_rules=rules,
            trials=trial_results,
            elapsed_sec=round(time.perf_counter() - t0, 3),
            rules_output_path=out_path,
        )
