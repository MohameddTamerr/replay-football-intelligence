"""Local application server for RE:PLAY.

Serves the web interfaces (UI A, UI B, the 3D viewer) and one JSON API over the
artifacts the pipeline already writes. It adds no third-party dependency: HTTP is
the standard library, storage is SQLite, validation is Pydantic (already a core
dependency).
"""

from replay.server.app import create_server, serve

__all__ = ["create_server", "serve"]
