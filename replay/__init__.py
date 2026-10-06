"""RE:PLAY v2 - Football Intelligence & Tactical Decision Analysis Platform."""

import os
import sys

__version__ = "2.0.0.dev0"

# Windows Path Safety: Handle workspace paths containing semicolons (e.g. 'RE;PLAY')
if sys.platform == "win32":
    try:
        import ctypes
        from pathlib import Path
        site_dirs = [
            Path(sys.executable).parent.parent / "Lib" / "site-packages",
            Path(__file__).resolve().parent.parent / ".venv" / "Lib" / "site-packages",
        ]
        for s in site_dirs:
            numpy_libs = s / "numpy.libs"
            if numpy_libs.exists():
                for dll in numpy_libs.glob("*.dll"):
                    try:
                        ctypes.CDLL(str(dll))
                    except Exception:
                        pass
    except Exception:
        pass
