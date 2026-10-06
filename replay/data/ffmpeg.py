"""FFmpeg and ffprobe discovery and execution utilities."""

from __future__ import annotations
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional
from replay.core.exceptions import ReplayError
from replay.core.subprocess_runner import run_command

logger = logging.getLogger(__name__)

# Cache discovered binary paths
_CACHED_FFMPEG_PATH: Optional[Path] = None
_CACHED_FFPROBE_PATH: Optional[Path] = None


class FFmpegNotFoundError(ReplayError):
    """Raised when FFmpeg or ffprobe executable cannot be located on the system."""

    def __init__(self, binary_name: str = "ffmpeg"):
        message = (
            f"Required binary '{binary_name}' was not found on the system PATH.\n"
            "Installation Guidance for Windows:\n"
            "  1. Install via winget:\n"
            "       winget install Gyan.FFmpeg.Essentials\n"
            "  2. Or install via Chocolatey:\n"
            "       choco install ffmpeg\n"
            "  3. Or download static binaries from https://gyan.dev/ffmpeg/builds/ and add the 'bin' folder to your PATH."
        )
        super().__init__(message)
        self.binary_name = binary_name


def _search_binary(binary_name: str, env_var: str) -> Optional[Path]:
    """Search for executable in PATH, environment overrides, and common Windows locations."""
    # 1. Environment variable override
    if env_var in os.environ:
        custom_path = Path(os.environ[env_var])
        if custom_path.exists() and custom_path.is_file():
            return custom_path

    # 2. System PATH
    found = shutil.which(binary_name)
    if found:
        return Path(found)

    # 3. Common Windows package locations (winget, chocolatey, scoop, local)
    candidates = []
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    if local_app_data:
        winget_root = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
        if winget_root.exists():
            for p in winget_root.rglob(f"{binary_name}.exe"):
                if p.is_file():
                    candidates.append(p)

        windows_apps = Path(local_app_data) / "Microsoft" / "WindowsApps"
        candidates.append(windows_apps / f"{binary_name}.exe")

    # Common system drives
    for root in ["C:\\ProgramData\\chocolatey\\bin", "C:\\ffmpeg\\bin", "C:\\tools\\ffmpeg\\bin"]:
        candidates.append(Path(root) / f"{binary_name}.exe")

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            # Inject parent into PATH so child subprocesses inherit it
            parent_dir = str(candidate.parent)
            if parent_dir not in os.environ.get("PATH", ""):
                os.environ["PATH"] = f"{parent_dir};" + os.environ.get("PATH", "")
            return candidate

    return None


def find_ffmpeg() -> Optional[Path]:
    """Locate the ffmpeg binary on the host system."""
    global _CACHED_FFMPEG_PATH
    if _CACHED_FFMPEG_PATH and _CACHED_FFMPEG_PATH.exists():
        return _CACHED_FFMPEG_PATH

    _CACHED_FFMPEG_PATH = _search_binary("ffmpeg", "REPLAY_FFMPEG_PATH")
    return _CACHED_FFMPEG_PATH


def find_ffprobe() -> Optional[Path]:
    """Locate the ffprobe binary on the host system."""
    global _CACHED_FFPROBE_PATH
    if _CACHED_FFPROBE_PATH and _CACHED_FFPROBE_PATH.exists():
        return _CACHED_FFPROBE_PATH

    _CACHED_FFPROBE_PATH = _search_binary("ffprobe", "REPLAY_FFPROBE_PATH")
    return _CACHED_FFPROBE_PATH


def get_ffmpeg_status() -> Dict[str, Any]:
    """Return discovery status and version info for ffmpeg and ffprobe."""
    ffmpeg_bin = find_ffmpeg()
    ffprobe_bin = find_ffprobe()

    ffmpeg_ver = None
    if ffmpeg_bin:
        try:
            res = run_command([str(ffmpeg_bin), "-version"], timeout_seconds=5, check=False)
            if res.success and res.stdout:
                ffmpeg_ver = res.stdout.split("\n")[0].strip()
        except Exception:
            pass

    ffprobe_ver = None
    if ffprobe_bin:
        try:
            res = run_command([str(ffprobe_bin), "-version"], timeout_seconds=5, check=False)
            if res.success and res.stdout:
                ffprobe_ver = res.stdout.split("\n")[0].strip()
        except Exception:
            pass

    return {
        "ffmpeg_detected": ffmpeg_bin is not None,
        "ffmpeg_path": str(ffmpeg_bin) if ffmpeg_bin else None,
        "ffmpeg_version": ffmpeg_ver,
        "ffprobe_detected": ffprobe_bin is not None,
        "ffprobe_path": str(ffprobe_bin) if ffprobe_bin else None,
        "ffprobe_version": ffprobe_ver,
    }


def probe_file(file_path: Path | str) -> Dict[str, Any]:
    """Run ffprobe on a video file and return parsed JSON container metadata."""
    ffprobe_bin = find_ffprobe()
    if not ffprobe_bin:
        raise FFmpegNotFoundError("ffprobe")

    target = Path(file_path).resolve()
    if not target.exists():
        raise FileNotFoundError(f"Video file does not exist: {target}")

    cmd = [
        str(ffprobe_bin),
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(target),
    ]

    result = run_command(cmd, timeout_seconds=15, check=True)
    try:
        return json.loads(result.stdout)
    except Exception as e:
        raise ReplayError(f"Failed to parse ffprobe JSON output for {target}: {e}")
