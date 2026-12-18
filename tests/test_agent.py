"""Exercise structured actions on a synthetic network with no model provider."""

from pathlib import Path
import shutil

import pytest

from swmm_ace.agent import NativeToolAdapter
from swmm_ace.agent.design_search import KEEP_CURRENT, _run_design_coordinate_search


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
UPGRADE = "upgrade_conduit('P1', to='DN450', align='invert')"


def session(tmp_path, budget=20_000):
    return NativeToolAdapter(EXAMPLES / "toy.yaml", tmp_path, budget_cny=budget)


def test_repeated_targets_replace_and_invalid_edits_preserve_state(tmp_path):
    agent = session(tmp_path)
    assert "optimize_design_contract" not in agent.available_tools()
    assert "P1" in agent.execute_tool("inspect", {})["conduits"]
    for volume in (40, 20):
        result = agent.execute_tool(
            "patch",
            {
                "patches": [f"add_storage('J1', volume_m3={volume})"],
                "auto_run": False,
            },
        )
        assert result["passed"]
        assert result["estimated_cost_cny"] == volume * agent.ws.contract.unit_costs_cny["storage_per_m3"]
    prior = agent.export_candidate_inp()
    rejected = agent.execute_tool("patch", {"patches": ["upgrade_conduit('P2', to='DN300')"]})
    assert not rejected["passed"]
    assert agent.export_candidate_inp() == prior


def test_query_replay_and_submit_bind_the_same_version(tmp_path):
    agent = session(tmp_path)
    edit = agent.execute_tool("patch", {"patches": [UPGRADE]})
    assert edit["passed"] and "run_summary" in edit
    events = agent.execute_tool("events", {"link": "P1", "type": "peak_flow"})
    assert events["events"]
    window = agent.execute_tool("replay", {"start_sec": 360, "end_sec": 420, "links": ["P1"]})
    assert window["steps_in_window"] > 0
    assert agent.execute_tool("sql", {"query": "SELECT COUNT(*) FROM links"})["row_count"] == 1
    accepted = agent.execute_tool("submit", {})
    assert accepted["submitted"] and not accepted["engineering_approved"]
    assert accepted["version_id"] == edit["version_id"]
    assert "error" in agent.execute_tool("patch", {"patches": []})


def test_over_budget_blocks_submission(tmp_path):
    agent = session(tmp_path, budget=1)
    assert agent.execute_tool("patch", {"patches": [UPGRADE], "auto_run": False})["budget_exceeded"]
    response = agent.execute_tool("submit", {})
    assert response["release_blocked"] and not response["submitted"]
    assert not agent.submitted


def test_recheck_inputs_before_submission(tmp_path):
    for name in ("toy.yaml", "toy.inp"):
        shutil.copyfile(EXAMPLES / name, tmp_path / name)
    agent = NativeToolAdapter(tmp_path / "toy.yaml", tmp_path, budget_cny=20_000)
    with (tmp_path / "toy.inp").open("a", encoding="utf8") as f:
        f.write("\n; changed outside the workspace\n")
    with pytest.raises(RuntimeError):
        agent.execute_tool("submit", {})


def test_search_evaluates_incumbent_first_and_respects_limit():
    ledger = []
    _run_design_coordinate_search(
        ["P1"],
        [],
        {"P1": 0.3},
        {},
        lambda pipes, volumes: {"valid": True, "score": 0, "solver_runs": 1},
        max_evals=2,
        ledger=ledger,
    )
    assert len(ledger) == 2
    assert ledger[0]["conduits"]["P1"] == KEEP_CURRENT
