"""Unit tests for the CLI, doctor command, and Stage 0 manual demo."""

import pytest
from replay.cli import main, run_demo_stage0, run_doctor


class TestCLI:
    def test_doctor_runs_cleanly(self):
        exit_code = run_doctor()
        assert exit_code == 0

    def test_cli_help(self, capsys):
        exit_code = main(["--help"])
        assert exit_code == 0
        captured = capsys.readouterr()
        assert "RE:PLAY Football Intelligence" in captured.out

    def test_cli_doctor_dispatch(self):
        exit_code = main(["doctor"])
        assert exit_code == 0

    def test_demo_stage0_execution(self):
        exit_code = run_demo_stage0()
        assert exit_code == 0

    def test_cli_demo_dispatch(self):
        exit_code = main(["demo", "stage-0"])
        assert exit_code == 0

    def test_cli_unknown_demo_stage(self):
        exit_code = main(["demo", "stage-99"])
        assert exit_code == 1
