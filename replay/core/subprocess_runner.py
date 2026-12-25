"""Generic, safe subprocess executor for isolated external environments."""

from __future__ import annotations
import logging
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union
from replay.core.exceptions import SubprocessExecutionError

logger = logging.getLogger(__name__)


@dataclass
class SubprocessResult:
    """Outcome of an external process execution."""
    cmd: List[str]
    exit_code: int
    stdout: str
    stderr: str
    duration_seconds: float

    @property
    def success(self) -> bool:
        return self.exit_code == 0


def run_command(
    cmd: Union[List[str], str],
    cwd: Optional[Path | str] = None,
    timeout_seconds: Optional[int] = 600,
    extra_env: Optional[Dict[str, str]] = None,
    check: bool = True,
) -> SubprocessResult:
    """Execute an external command in an isolated child process.
    
    Args:
        cmd: Command and arguments as a list of strings, or a string.
        cwd: Working directory for the process.
        timeout_seconds: Maximum run duration before TimeoutExpired.
        extra_env: Environment variables to merge into os.environ.
        check: If True, raises SubprocessExecutionError on non-zero exit code.
    
    Returns:
        SubprocessResult containing exit code, stdout, stderr, and duration.
    """
    if isinstance(cmd, str):
        # Prefer list format; if string provided, split safely or use shell
        cmd_list = cmd.split()
    else:
        cmd_list = [str(arg) for arg in cmd]

    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)

    logger.debug(f"Executing subprocess: {' '.join(cmd_list)} (cwd: {cwd})")
    start_time = time.perf_counter()

    try:
        proc = subprocess.run(
            cmd_list,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=env,
            encoding="utf-8",
            errors="replace",
        )
        duration = round(time.perf_counter() - start_time, 4)

        result = SubprocessResult(
            cmd=cmd_list,
            exit_code=proc.returncode,
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
            duration_seconds=duration,
        )

        if check and proc.returncode != 0:
            raise SubprocessExecutionError(
                cmd=" ".join(cmd_list),
                exit_code=proc.returncode,
                stdout=result.stdout,
                stderr=result.stderr,
            )

        return result

    except subprocess.TimeoutExpired as e:
        duration = round(time.perf_counter() - start_time, 4)
        cmd_str = " ".join(cmd_list)
        logger.error(f"Subprocess timed out after {timeout_seconds}s: {cmd_str}")
        raise SubprocessExecutionError(
            cmd=cmd_str,
            exit_code=-1,
            stdout=e.stdout or "" if hasattr(e, "stdout") else "",
            stderr=f"Process timed out after {timeout_seconds} seconds",
        ) from e
    except Exception as e:
        if isinstance(e, SubprocessExecutionError):
            raise
        cmd_str = " ".join(cmd_list)
        raise SubprocessExecutionError(
            cmd=cmd_str,
            exit_code=-1,
            stderr=f"Failed to spawn subprocess: {e}",
        ) from e
