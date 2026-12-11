<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/replay-wordmark.png">
    <img src="docs/media/replay-wordmark-light-mode.png" width="216" alt="RE:PLAY wordmark">
  </picture>
</p>

<h1 align="center">RE:PLAY</h1>

<p align="center"><strong>AI Sports Intelligence &amp; Mixed Reality Training Platform</strong></p>
<p align="center">Arab Academy for Science, Technology &amp; Maritime Transport</p>

RE:PLAY turns football broadcast footage into an interactive 3D reconstruction. A coach can review a moment on the pitch, select a player, and replay the same decision from tactical, third-person, or first-person views.

## Watch the five-minute demo

<p align="center">
  <a href="https://www.youtube.com/watch?v=22JeDOkJAJc"><img src="docs/media/replay-demo-thumbnail.png" width="760" alt="Watch RE:PLAY turn football broadcast footage into a 3D player view"></a>
</p>

[Watch the demo on YouTube](https://www.youtube.com/watch?v=22JeDOkJAJc) · [Full shot list](https://github.com/MohameddTamerr/replay-football-intelligence/blob/video/video/SHOTLIST.md)

| Time | What you’ll see |
| --- | --- |
| [0:00](https://www.youtube.com/watch?v=22JeDOkJAJc&t=0s) | The same play in three synchronized views |
| [0:40](https://www.youtube.com/watch?v=22JeDOkJAJc&t=40s) | Broadcast footage, player and ball tracking, and pitch reconstruction |
| [1:49](https://www.youtube.com/watch?v=22JeDOkJAJc&t=109s) | Player selection and camera switching in the viewer |
| [2:29](https://www.youtube.com/watch?v=22JeDOkJAJc&t=149s) | Decision and scanning exercises |
| [3:17](https://www.youtube.com/watch?v=22JeDOkJAJc&t=197s) | Coach review, annotations, and calibration coverage |
| [4:10](https://www.youtube.com/watch?v=22JeDOkJAJc&t=250s) | Validation results, calibration limits, and headset features on the roadmap |

## Try the prototype

The `video` branch contains the demo viewers and the bundled 30-second reconstruction.

- [Tactical 3D viewer](https://github.com/MohameddTamerr/replay-football-intelligence/tree/video/viewer/tactical-3d) lets you select a player and switch between tactical, third-person, and first-person cameras.
- [UI B prototype](https://github.com/MohameddTamerr/replay-football-intelligence/tree/video/viewer/ui-b) contains the standalone desktop and mobile sample screens.
- [Run the viewers locally](https://github.com/MohameddTamerr/replay-football-intelligence/tree/video#try-the-prototype) for setup and synchronized match playback.

## Documentation

| Guide | Covers |
| --- | --- |
| [Architecture](docs/ARCHITECTURE.md) | Pipeline stages, data contracts, and backend interfaces |
| [Pipeline setup and validation](docs/VALIDATION_GUIDE.md) | Python setup and stage-by-stage checks from ingestion to action spotting |
| [Coordinate system](docs/COORDINATE_SYSTEM.md) | Pitch dimensions and coordinate conventions |
| [Environments](docs/ENVIRONMENTS.md) | Python environments and process isolation |
| [Datasets](docs/DATASETS.md) and [external components](docs/EXTERNAL_COMPONENTS.md) | Data sources and third-party dependencies |
| [Viewer screenshots](https://github.com/MohameddTamerr/replay-football-intelligence/tree/video/docs/screenshots) | Tactical, occupancy, and first-person views from the prototype |
| [Roadmap](docs/ROADMAP.md) | Planned development, including headset training |
