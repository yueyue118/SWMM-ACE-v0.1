"""Offline checks using only the synthetic tutorial network."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

import swmm_ace as ace


CONTRACT = Path(__file__).resolve().parents[1] / "examples" / "toy.yaml"
UPGRADE = "upgrade_conduit('P1', to='DN450')"


@pytest.fixture
def workspace():
    with TemporaryDirectory(prefix="ace_test_") as directory:
        yield ace.open(CONTRACT, workspace_dir=directory)


@pytest.mark.parametrize("patch", [
    "upgrade_conduit('P2', to='DN300')",  # Downsizing
    "upgrade_conduit('P1', to='DN777')",  # Unknown diameter
    "add_storage('J1', volume_m3=-1)",
    "tune_parameter('conduit:P1', n=0.02)",  # Outside the allowed actions
])
def test_rejection_keeps_last_valid_version(workspace, patch):
    candidate = workspace.branch("candidate").apply(UPGRADE)
    version = candidate.version_id
    assert not workspace.patch(patch).passed
    with pytest.raises(ValueError):
        candidate.apply(patch)
    assert candidate.version_id == version
    assert candidate.patches == [UPGRADE]


def test_charge_final_pipe_once_and_verify_storage(workspace):
    baseline = workspace.branch("main")
    proposal = workspace.branch("proposal").apply(UPGRADE)
    proposal.apply("upgrade_conduit('P1', to='DN600')")
    proposal.apply("add_storage('J1', volume_m3=40)")
    prices = workspace.contract.unit_costs_cny
    expected = 100 * prices["conduit_per_meter"]["DN600"] + 40 * prices["storage_per_m3"]
    assert proposal.estimated_cost_cny == expected
    assert workspace.contract.verify_inp(proposal.inp_path, {"J1"}).passed
    assert baseline.inp_path.read_bytes() == workspace.contract.base_inp_path.read_bytes()


def test_lock_detects_changed_rainfall(workspace):
    baseline = workspace.contract.base_inp_path.read_text(encoding="utf-8")
    modified = workspace.branch("changed").dir / "unauthorized.inp"
    modified.write_text(baseline.replace("00:10:00  6", "00:10:00  9"), encoding="utf-8")
    audit = workspace.contract.verify_inp(modified)
    assert not audit.passed
    assert "C01" in audit.codes
    assert audit.actual_hash != audit.expected_hash


def test_conflicting_pipe_sizes_do_not_publish_a_merge(workspace):
    first = workspace.branch("first").apply(UPGRADE)
    second = workspace.branch("second").apply("upgrade_conduit('P1', to='DN600')")
    result = workspace.merge([first, second], target_name="combined")
    assert not result.passed and result.conflicts
    assert "combined" not in workspace.vcs.list_branches()


def test_record_and_replay_peak_from_solver(workspace):
    recording = workspace.branch("pipe").apply(UPGRADE).run(reuse_runoff=False)
    peak = recording.events("peak_flow", link="P1").first()
    assert peak is not None and peak.val > 0
    window = recording.replay(peak.time - 30, peak.time + 30, nodes=["J1"], links=["P1"])
    assert window.steps_in_window > 0
    assert window.peak_flow("P1")["flow"] == pytest.approx(peak.val)
    assert {row["node"] for row in window.node_records} == {"J1"}


def test_local_checks_enforce_budget_and_version(workspace):
    candidate = workspace.branch("pipe").apply(UPGRADE)
    cost = candidate.estimated_cost_cny
    rejected = workspace.ci(candidate, budget_cny=cost / 2, run_stress=False)
    assert not rejected.passed
    assert any("C04" in gate.codes for gate in rejected.failed_gates())
    accepted = workspace.ci(candidate, budget_cny=cost, run_stress=False)
    assert accepted.passed, accepted.summary_text()
    workspace.vcs.assert_acceptance(candidate, accepted)
    candidate.apply("upgrade_conduit('P1', to='DN600')")
    with pytest.raises(RuntimeError):
        workspace.vcs.assert_acceptance(candidate, accepted)
