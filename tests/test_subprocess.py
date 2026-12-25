"""Unit tests for the isolated SubprocessRunner."""

import sys
import pytest
from replay.core.exceptions import SubprocessExecutionError
from replay.core.subprocess_runner import run_command


class TestSubprocessRunner:
    def test_successful_trivial_subprocess(self):
        # Run python to print a known string
        cmd = [sys.executable, "-c", "print('SUBPROCESS_TEST_PASS')"]
        result = run_command(cmd, check=True)
        assert result.success is True
        assert result.exit_code == 0
        assert "SUBPROCESS_TEST_PASS" in result.stdout

    def test_failed_subprocess_captures_stderr(self):
        cmd = [sys.executable, "-c", "import sys; sys.stderr.write('CRITICAL_MOCK_ERROR\\n'); sys.exit(2)"]
        with pytest.raises(SubprocessExecutionError) as exc_info:
            run_command(cmd, check=True)

        err = exc_info.value
        assert err.exit_code == 2
        assert "CRITICAL_MOCK_ERROR" in err.stderr

    def test_subprocess_no_check_returns_result(self):
        cmd = [sys.executable, "-c", "import sys; sys.exit(5)"]
        result = run_command(cmd, check=False)
        assert result.exit_code == 5
        assert result.success is False
