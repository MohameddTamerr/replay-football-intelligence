# RE:PLAY UI B

A desktop and mobile workspace built from the UI B designs. Open `index.html` to start on **Teams**. **More → Design gallery** opens the original Figma previews.

<p align="center">
  <img src="img/frames/web-analysis-dark.png" width="560" alt="Dark desktop Analysis screen">
  <img src="img/frames/mobile-teams-dark.png" width="150" alt="Dark mobile Teams screen">
</p>

## Try a two-minute walkthrough

1. Select a club from **Teams**. Click an activity bar to see how many minutes were logged that day. **Open** edits the minutes for that day, and **Add Club** creates a new club. The four starting clubs use example activity. Your additions and edits are stored in that browser.
2. In **Analysis**, select any interval to see its observed, inferred, and missing ball samples. **Review interval** opens the sample broadcast at that time.
3. **Matches** puts the original broadcast next to a full 30-second reconstruction. **Play both** and the timeline control both views. **Tactical**, **Third person**, and **First person** switch the recording at the current time. Use **Full screen** to expand the comparison. **More** switches theme or layout. Press **T** to switch themes while you're outside a form.

## Run locally

To use uploads, saved sessions, decisions and notes, run `python -m replay serve` from the repository root and open `http://127.0.0.1:8000/ui-b/`. See the [app guide](../README.md). The steps below serve UI B alone.

From the repository root in PowerShell, copy the sample broadcast and the matching camera recordings into the site's media folder, then start the server:

```powershell
npm.cmd ci --prefix viewer/tactical-3d
node scripts/record-match-comparison.mjs
Copy-Item data/test/sample_match.mp4 viewer/ui-b/media/sample_match_source.mp4
node viewer/tactical-3d/node_modules/vite/bin/vite.js viewer/ui-b --host 127.0.0.1 --port 4173 --strictPort
```

Open `http://127.0.0.1:4173/`. The command uses the repository's Vite installation to serve only UI B. The website reads its bundled team and coverage data and serves the four MP4 files from `media/`. A static host needs to support byte-range requests for video seeking.

Recording requires Chrome and FFmpeg. Each camera export contains one frame per source frame, for 750 frames at 25 fps. Third person and first person follow P019. At source frames 375–377, the camera keeps its last position and displays a tracking-gap notice because P019 has no position samples there.

## Figma coverage

The [UI B design file](https://www.figma.com/design/MFW6zyWTuKLwEvo4APMtfF/RE-PLAY-UI-B?node-id=0-1) has 13 pages. This local demo covers the five main Admin destinations on desktop and mobile, with both themes.

| Design area | Local implementation |
| --- | --- |
| Page 1, Admin Web Light/Dark and Mobile Light/Dark | Home, Teams, Matches, Analysis and More. The club add and team-detail actions open local editing dialogs. |
| Admin match upload and review, settings, billing, users, audit | The supplied match is playable and More has appearance settings. With the local server, Matches also has upload, a processing queue, sessions, decisions and notes. Account settings, billing, users and audit remain design screens here and are in UI A. |
| Admin extra | More and the existing match review are available. With the local server, Alerts and All Matches list real rows. Help and profile remain design screens. |
| Club themed dashboards and Club, Coach, Player, Support and Maintenance roles | Separate role workspaces and club branding remain in the design file. |
| Login & Onboarding | Login and onboarding remain design screens. |

## Find your way around the files

| File | What it controls |
| --- | --- |
| [index.html](index.html) and [design-frames.html](design-frames.html) | Website entry and original design gallery |
| [web.html](web.html) and [mobile.html](mobile.html) | Desktop and mobile layouts |
| [assets/ui.js](assets/ui.js) and [assets/teams.js](assets/teams.js) | Navigation, theme switching, match review, and locally saved team activity |
| [assets/match-data.js](assets/match-data.js) | Coverage summary from the bundled scenario and the flagged Stage 11 event |
| [assets/backend.js](assets/backend.js) | Connection to the local server. Inactive on a static host |
| [assets/skin.js](assets/skin.js) | Editorial skin (the default everywhere) or the Figma look for admin and sign-in, set in More > Appearance or with ?skin=figma |
| [assets/ui.css](assets/ui.css) | Layout, typography, and both themes |
| [img/frames](img/frames/) | Exported Figma frames used in the gallery |

To link to a specific view on a static host, use `web.html?theme=dark#analysis` or `mobile.html?theme=dark#teams`.

[Original package notes](README.txt) · [Project overview](../../README.md)
