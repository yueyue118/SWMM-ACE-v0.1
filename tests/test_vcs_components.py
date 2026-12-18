"""Branch comparisons and pool dispatch, with no live worker or simulator required."""

from copy import deepcopy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import swmm_ace as ace
from swmm_ace import branch_diff, ci, process_pool, vcs


def test_pool_is_lazy_shared_and_releases_each_executor_once(monkeypatch):
    # Leave any live pool from other integration tests untouched.
    monkeypatch.setattr(process_pool, "_WARM_POOL", None)
    monkeypatch.setattr(process_pool, "_WARM_POOL_SIZE", 0)
    small, large = Mock(), Mock()
    factory = Mock(side_effect=[small, large])
    monkeypatch.setattr(process_pool, "ProcessPoolExecutor", factory)
    assert vcs._can_use_process_pool is ci._can_use_process_pool is process_pool._can_use_process_pool
    assert vcs._get_warm_pool(2) is ci._get_warm_pool(2) is small
    factory.assert_called_once_with(max_workers=2)
    assert ci._get_warm_pool(3) is large
    small.shutdown.assert_called_once_with(wait=False)
    large.shutdown.assert_not_called()
    vcs._shutdown_warm_pool()
    process_pool._shutdown_warm_pool()
    large.shutdown.assert_called_once_with(wait=False)
    assert process_pool._WARM_POOL is None


def test_pool_requires_an_importable_main_file(monkeypatch, tmp_path):
    main = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "__main__", main)
    assert not process_pool._can_use_process_pool()
    for name in ("<stdin>", "<string>", str(tmp_path / "missing.py")):
        main.__file__ = name
        assert not process_pool._can_use_process_pool()
    main.__file__ = __file__
    assert process_pool._can_use_process_pool()


def test_dispatch_preserves_vcs_hooks_and_job_order(monkeypatch):
    worker = Mock(side_effect=lambda job: job["name"])
    pool = Mock()
    pool.map.side_effect = map
    monkeypatch.setattr(vcs, "_parallel_branch_run_worker", worker)
    monkeypatch.setattr(vcs, "_get_warm_pool", lambda: pool)
    jobs = [{"name": "right"}, {"name": "left"}]
    monkeypatch.setattr(vcs, "_can_use_process_pool", lambda: False)
    assert list(vcs._map_branch_jobs(jobs)) == ["right", "left"]
    monkeypatch.setattr(vcs, "_can_use_process_pool", lambda: True)
    assert list(vcs._map_branch_jobs(jobs[:1])) == ["right"]
    assert list(vcs._map_branch_jobs([])) == []
    pool.map.assert_not_called()
    assert list(vcs._map_branch_jobs(jobs)) == ["right", "left"]
    pool.map.assert_called_once_with(worker, jobs)


def _snapshot(patches, cost, volumes, peaks, onsets):
    return {
        "patches": patches, "estimated_cost_cny": cost,
        "metrics_summary": {
            "rpt_metrics": {
                "total_flood_10e6_ltr": sum(volumes.values()),
                "node_floods": {k: {"vol_10e6_ltr": v} for k, v in volumes.items()},
            },
            "events_peak_flood": [{"obj_id": k, "val": v} for k, v in peaks.items()],
            "events_flood_onset": [{"obj_id": k, "t_sec": t} for k, t in onsets.items()],
        },
    }


def test_branch_comparison_preserves_order_multiplicity_and_zero_onset():
    a = _snapshot(["a", "b", "a", "c"], 12, {"T1": 5, "T2": 2}, {"T1": 0.9}, {"T1": 0, "T2": 0})
    b = _snapshot(["b", "a", "b"], 8, {"T1": 4, "T3": 2}, {"T1": 0.67212, "T4": 0.001}, {"T1": 17, "T3": 0})
    before = deepcopy((a, b))
    report = branch_diff.compare_branches("A", "B", a, b)
    assert (a, b) == before
    assert type(report) is vcs.DiffReport is ace.DiffReport
    assert report.patches_shared == ["a", "b"]
    assert report.patches_only_in_a == ["a", "c"]
    assert report.patches_only_in_b == ["b"]
    assert report.cost_delta_cny == -4 and report.total_flood_delta_10e6_ltr == -1
    assert [d.node for d in report.node_diffs] == ["T2", "T3", "T1", "T4"]
    assert all(isinstance(d, vcs.NodeHydraulicDiff) for d in report.node_diffs)
    t1 = report.node_diffs[2]
    assert t1.true_peak_delta_cms == -0.2279 and t1.onset_shift_sec == 17
    assert report.node_diffs[-1].true_peak_delta_cms == 0.001
    text = report.summary_text()
    for onset in ("消除溢流", "新增溢流", "+17s", "-"):
        assert "首发时刻: " + onset in text
    reverse = branch_diff.compare_branches("B", "A", b, a)
    assert reverse.cost_delta_cny == 4 and reverse.node_diffs[2].onset_shift_sec == -17
