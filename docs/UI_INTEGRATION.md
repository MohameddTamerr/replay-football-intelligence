# UI A and UI B integration

What was connected, what was not, and how it was checked. Run instructions are in [viewer/README.md](../viewer/README.md).

## Design sources

| Link in the brief | What it is | Result |
| --- | --- | --- |
| `MFW6zyWTuKLwEvo4APMtfF`, given as UI A | A file titled "RE:PLAY UI-B" that holds **both** designs: UI A frames (`70-web-dark-01-home 1` to `76`, `08-users`, `09-settings`, `10-audit`, web light, `39-mobile-dark-01-home` to `50`) and UI B frames (`B / Admin / web / dark / …`) | Viewed in a browser as pictures. The Figma connector had no access, so exact spacing, tokens and assets were not read. |
| `6cMoGyC9oetsqJDcpw1D6s`, given as UI B | Not shared with either account that was tried | Not seen |

Layouts follow the frames by eye. Nothing here is claimed to be pixel-perfect. Where a frame shows figures the project does not have (128 matches, 342 mistakes, revenue), the screen shows real figures or an empty state instead.

## Implementation matrix

| Screen | Figma reference | Support that already existed | What changed |
| --- | --- | --- | --- |
| A Home | 70, mobile 39 | Scenario, Stage 11 decisions | New. Real counts, the flagged moment on a real pitch frame, positioning candidates over time |
| A Teams, team detail, add club | 71, 72, 73 | UI B's browser-only teams list | New screens over one saved teams list shared with UI B. Starting activity is labelled demo. The club picker uses the design's sample names |
| A Matches | 74 | None in a UI | New. Upload with progress, background steps, retry, cancel, rename, delete |
| A Review | none | Videos, scenario, decisions, 3D viewer | New. Broadcast with boxes beside the tactical map, third person or first person, moments, decision, players, notes |
| A Analysis | 75 | Stage 11 positioning and decisions | New. Four findings, two charts, filterable episode list |
| A Billing | 76 | None | Says it is not connected. Shows the design's plans as examples |
| A Users | 08 | Supabase profiles and requests | New screen over the existing tables. Admin sign-in needed |
| A Settings, audit | 09, 10 | None | Working preferences and a real activity log with export. Two-factor and automatic sign-out are marked not available |
| A Login | login frames | UI B's Supabase client | Same accounts, plus local use without an account |
| B Home, Teams, Analysis, More | B / Admin 01 to 05 | Yes | Kept. Teams are now saved on the computer. Home pitch corrected |
| B Matches | B / Admin / 06 | Comparison player | Kept, with upload, queue, session, moments, decision and notes added |
| B Alerts, All Matches | Admin extra | Example rows | Real rows when the server runs |
| B other roles | Role frames | Demo pages, live club fixtures | Unchanged apart from honest labels |
| 3D viewer | none | Yes | Unchanged. Opened at the current time and player |

## Backend and sessions

- New `replay/server/` and `python -m replay serve`. No framework added.
- Pipeline artifacts are read only. Verdicts are stored beside the pipeline's answer.
- Uploads run ingest, contact sheet and calibration for real. Tracking is reported as blocked when weights are missing.
- A session keeps match, time, camera, selected player and moment, overlays and notes. UI A and UI B open the same one. Versions stop one tab from overwriting another.
- Clubs already saved in a browser by the old UI B are copied into the shared list once.

## Changes to existing files

| File | Change |
| --- | --- |
| `replay/cli.py` | `serve` command |
| `requirements/base.txt` | `pandas`, `scipy`, `pyarrow`. The code already imported them |
| `viewer/ui-b/assets/ui.js` | Hook for the server connection, look picker, honest text on demo buttons, and the Home pitch, which was drawn upside down compared with the broadcast |
| `viewer/ui-b/assets/teams.js` | Date and total helpers moved to `team-data.js` so UI A can use them |
| `viewer/ui-b/assets/roles.js` | Demo pages say "Sample data" instead of "Supabase" |
| `viewer/ui-b/web.html`, `mobile.html` | Load the new files |

One navigation bar (`viewer/ui-b/assets/nav-bar.css`) serves every role, skin and club. Themes only set its colours, and text on a club colour is picked for contrast.

Role pages now fill the window (`viewer/ui-b/assets/page-fit.css`). Their Home was a fixed 1441 px drawing that started below an empty strip.

UI B's admin pages now open in the Figma look. The later editorial skin is in **More > Appearance**, and the other roles still use it because their live match pages are styled only there. To make it the admin default again, change `current = 'figma'` in `viewer/ui-b/assets/skin.js`.

## Tests

| Suite | Result |
| --- | --- |
| Whole Python suite, including the two below | 818 passed, 17 failed, 2 skipped |
| `tests/test_server.py` (new) | 41 passed |
| `tests/test_ui_browser.py` (new, Chrome) | 23 passed |
| 3D viewer | 59 passed |

Before this work the suite had 753 passed, 18 failed and 2 skipped. The 17 that remain are the same tests as before. They need model weights, videos or frozen files that are not in the repository. The eighteenth passes now that `pyarrow` is listed.

The browser tests replace Supabase with a stand-in. Signing in to the live project was not tested.

## Not finished

- Player tracking for new uploads. It needs weights and a GPU, and still starts from the command line.
- Billing, two-factor sign-in, automatic sign-out and headset sending.
- Arabic in UI A, and in the parts added to UI B.
- UI B's club, coach, player, support and maintenance pages still show sample figures.

## Limits to know about

- The bundled match is 30 seconds long. It has 13 events: 7 were assessed and 1 was flagged.
- Player numbers are tracker IDs, not shirt numbers or names.
- Accuracy has not been measured. Every mistake is a candidate until a coach decides.
- One of the 33 positioning candidates, P013, belongs to a track the scenario labels as the referee. UI A marks it. The pipeline should exclude it.
- The server is for one computer. It has no login of its own and must not be put on a network.

## Next steps

1. Share the second Figma file or confirm the first one is the reference for both.
2. Exclude referees in Stage 11 positioning.
3. Start tracking jobs from the upload queue on the GPU machine.
4. Replace the sample figures on the other UI B roles.
