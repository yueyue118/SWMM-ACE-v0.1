"""Run a synthetic retrofit with `python -m examples.demo` from the repository root."""

from pathlib import Path
from tempfile import TemporaryDirectory

import swmm_ace as ace


def main() -> None:
    contract = Path(__file__).with_name("toy.yaml")
    with TemporaryDirectory(prefix="ace_demo_") as directory:
        workspace = ace.open(contract, workspace_dir=directory)

        # Preview a forbidden downsizing without changing the baseline.
        preview = workspace.patch("upgrade_conduit('P2', to='DN300')")
        if preview.passed:
            raise RuntimeError("The compiler unexpectedly accepted a smaller pipe.")
        print("The compiler rejected the downsizing of P2.")

        candidate = workspace.branch("wider_pipe")
        candidate.apply("upgrade_conduit('P1', to='DN450', align='invert')")
        recording = candidate.run(reuse_runoff=False)
        peak = recording.events("peak_flow", link="P1").first()
        if peak is None:
            raise RuntimeError("Missing peak flow event for P1.")

        # Replay only the minute around the peak, at the solver's own time steps.
        window = recording.replay(peak.time - 30, peak.time + 30, nodes=["J1"], links=["P1"])
        print(f"Replayed {window.steps_in_window} routing steps around the P1 peak.")

        # The built-in benchmark stress scenarios target a different network.
        report = workspace.ci(candidate, budget_cny=20_000, run_stress=False)
        if not report.passed:
            raise RuntimeError(report.summary_text())
        print("The synthetic candidate passed the local checks. Stress scenarios were disabled.")


if __name__ == "__main__":
    main()
