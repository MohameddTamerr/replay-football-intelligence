# RE:PLAY app

One local server runs UI A, UI B and the 3D viewer over the same matches, sessions, notes and teams.

## Run it

From the repository root, with Python 3.10 or newer:

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements/base.txt      # Windows: .venv\Scripts\python
.venv/bin/python -m replay serve
```

Open `http://127.0.0.1:8000/`. To include the 3D viewer, build it once first (Node 20 or newer):

```bash
npm ci --prefix viewer/tactical-3d
npm run build --prefix viewer/tactical-3d
```

| Address | What opens |
| --- | --- |
| `/ui-a/` | UI A |
| `/ui-b/` | UI B |
| `/viewer-3d/?scenario=full-30s` | 3D viewer |
| `/api/health` | What this computer can do |

`--port` changes the port. `--data-dir` changes where uploads and sessions are kept (default `data/app`, which Git ignores). Delete that folder to start again.

Choose **Continue without an account** to work with the matches on this computer. Signing in uses the project's existing Supabase accounts and is needed only for users and access requests.

## What happens to an uploaded match

1. **Read the video**: size, frame rate and length.
2. **Make the contact sheet**: five sampled frames.
3. **Fit the pitch lines**: the repository's baseline calibration.
4. **Find and track players**: needs model weights and the GPU setup. Without them the step says *Blocked* and the match stays *Video only*. You can still watch it, take notes and save sessions.

To add analysis from the command-line pipeline, export a `replay.tactical-scenario.v1` file to `data/app/matches/<match id>/analysis/scenario.json` and press **Retry**.

## Folders

| Folder | Holds |
| --- | --- |
| `shared/` | API client, sessions, pitch drawing, review workspace, tokens. Both interfaces load these. |
| `ui-a/` | UI A: `app.js` (shell, routing), `screens.js`, `charts.js`, `ui-a.css` |
| `ui-b/` | UI B. `assets/backend.js` connects it to the server and does nothing on a static host, so GitHub Pages works as before. |
| `tactical-3d/` | The Three.js viewer, unchanged |
| `../replay/server/` | HTTP server, SQLite store, job runner, artifact reader |

## API

JSON under `/api`. Errors are `{"error": {"code", "message"}}`.

| Path | Methods |
| --- | --- |
| `/health`, `/alerts`, `/audit`, `/audit.csv` | GET |
| `/matches` | GET, POST (raw video body, `?filename&title&team&competition`) |
| `/matches/{id}` | GET, PATCH, DELETE |
| `/matches/{id}/summary`, `/frames`, `/players`, `/events`, `/positioning`, `/media/{kind}` | GET |
| `/matches/{id}/events/{event}/review` | PUT, DELETE |
| `/jobs`, `/jobs/{id}` | GET |
| `/jobs/{id}/cancel`, `/jobs/{id}/retry` | POST |
| `/sessions` | GET, POST |
| `/sessions/{id}` | GET, PATCH, DELETE |
| `/sessions/{id}/annotations`, `/sessions/{id}/annotations/{note}` | GET, POST, PATCH, DELETE |
| `/workspace/teams`, `/workspace/preferences` | GET, PUT |

Sessions and workspace documents carry a `version`. A write with an old version gets `409` and the current copy, and the client puts its own change on top.

The server listens on `127.0.0.1` only and has no login of its own. Do not expose it to a network.

## Tests

```bash
python -m pytest tests/test_server.py
python -m pip install playwright && python -m playwright install chromium
python -m pytest tests/test_ui_browser.py
```

## The server only listens on this computer

`python -m replay serve` binds **127.0.0.1** and nothing else. It refuses to start on any
other address, and it rejects a request whose `Host` header is not `localhost`, `127.0.0.1`
or `::1`, so another machine cannot reach it by IP either. It has no login of its own: it is
a single-person tool, not a service. Do not put it on a network, and do not expose it through
a tunnel or a proxy.

The published copy of the interfaces does not need it. With no server answering, both
interfaces read the bundled match and keep teams, preferences, review sessions, notes and
coach verdicts in the browser's own storage (`viewer/shared/local-api.js`). Uploading a
match, running tracking and sending to a headset need the pipeline, so those actions say so
instead of failing. A server elsewhere can be named without touching code:
`?api=https://host.example` or `<meta name="replay-api" content="https://host.example">`
(read in `viewer/shared/config.js`).
