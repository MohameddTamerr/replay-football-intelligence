"""RE:PLAY v2 - Typed Exception Hierarchy."""

from typing import Optional, Any, Dict


class ReplayError(Exception):
    """Base exception for all RE:PLAY errors."""

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def __str__(self) -> str:
        if self.details:
            return f"{self.message} (details: {self.details})"
        return self.message


class ConfigurationError(ReplayError):
    """Raised when configuration loading, parsing, or validation fails."""
    pass


class ArtifactError(ReplayError):
    """Raised when an artifact cannot be found, read, written, or validated."""
    pass


class StageExecutionError(ReplayError):
    """Raised when a pipeline stage execution fails."""

    def __init__(
        self,
        stage_name: str,
        message: str,
        details: Optional[Dict[str, Any]] = None,
    ):
        full_msg = f"Stage '{stage_name}' failed: {message}"
        details = details or {}
        details["stage_name"] = stage_name
        super().__init__(full_msg, details=details)
        self.stage_name = stage_name


class SubprocessExecutionError(ReplayError):
    """Raised when an isolated subprocess stage fails or exits with non-zero code."""

    def __init__(
        self,
        cmd: str,
        exit_code: int,
        stdout: str = "",
        stderr: str = "",
        details: Optional[Dict[str, Any]] = None,
    ):
        details = details or {}
        details.update({
            "cmd": cmd,
            "exit_code": exit_code,
            "stderr": stderr.strip(),
        })
        message = f"Subprocess command failed with exit code {exit_code}: {cmd}"
        super().__init__(message, details=details)
        self.cmd = cmd
        self.exit_code = exit_code
        self.stdout = stdout
        self.stderr = stderr


class SchemaValidationError(ReplayError):
    """Raised when canonical schema validation fails."""
    pass


class DeviceError(ReplayError):
    """Raised when GPU or computation device allocation fails."""
    pass
