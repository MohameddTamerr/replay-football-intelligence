# Phase 0.7 — Pitch Landmark Model Comparison

## Candidate review

| Candidate | Output | Pretrained weights | Local status | Hardware/fit | Decision |
|---|---|---|---|---|---|
| `martinjolif/yolo-football-pitch-detection` | YOLOv8x pose, 32 indexed pitch points | Yes; 140 MB upstream, AGPL-3.0 | Present locally, 140,147,688 bytes; SHA-256 `06623b51f77f51695cde731da146596e6df73c95a5b4776f6afe7094389ed209` | Existing CPU worker runs now; GPU runtime currently unavailable | **Selected for pilot** |
| SoccerNet calibration baseline | DeepLabv3 semantic line segmentation and extremity extraction | Official repository links weights through Google Drive; size was not established locally | Not installed | Heavier integration and output is semantic lines rather than the Phase 0.6 point catalog | Documented, not downloaded |
| TVCalib | Semantic segment localization followed by camera-parameter optimization | Official repository links `train_59.pt`; size was not established locally | Not installed | Strong long-term line/curve option, but not a lightweight annotation adapter | Documented, not downloaded |
| Sportlight SoccerNet 2023 winner | HRNetV2-W48 keypoint heatmaps plus separate line model and heuristics | Repository documents training/configuration but no ready checkpoint was established in the inspected instructions | Not installed | Official setup states Linux, Docker, and at least 24 GB GPU; incompatible with the 4 GB pilot target | Rejected for this phase |
| PnLCalib | Point-and-line networks plus geometric optimization | Inference expects named weight directories, but no compatible local weights were found | Not installed | Larger integration; useful future comparison | Documented, not downloaded |
| SoccerSegCal | Six-class pitch segmentation plus differentiable camera fitting | Official repository links a pretrained checkpoint | Not installed; size not established | MIT code and semantic-line output are attractive for future comparison | Documented, not downloaded |

Primary sources:

- [Local YOLO model card and 140 MB weight listing](https://huggingface.co/martinjolif/yolo-football-pitch-detection/tree/7e4e358d66715b1231260bf4a9ce68c542e04213)
- [SoccerNet calibration baseline](https://github.com/SoccerNet/sn-calibration)
- [TVCalib inference and pretrained segmentation link](https://github.com/MM4SPA/tvcalib/blob/main/README.md)
- [Sportlight HRNet/line implementation](https://github.com/NikolasEnt/soccernet-calibration-sportlight)
- [PnLCalib official implementation](https://github.com/mguti97/PnLCalib)
- [SoccerSegCal and pretrained checkpoint](https://github.com/Spiideo/soccersegcal)

No external checkpoint was downloaded. Unknown checkpoint sizes remain explicitly unknown.

## Selection rationale

The YOLO model was selected because it is the only suitable pretrained semantic landmark model actually present in the repository, has a known source and license, already has an isolated inference environment, accepts 1920×1080 frames through Ultralytics resizing, and produces indexed keypoints that can be mapped conservatively to the existing catalog.

The model's 32 outputs are not treated as 32 valid RE:PLAY landmarks. The adapter exposes only 28 exact semantic matches. It does not fabricate the center spot or convert four virtual/helper samples into physical landmark labels.

## Licensing and independence

The selected upstream model is listed as AGPL-3.0. RE:PLAY's production distribution needs a dedicated license/compliance review before shipping this dependency.

The same model family already contributes to the learned calibration backend. It can accelerate development annotation, but its accepted suggestions are not maximally independent evidence against that backend. A fully manual/adjudicated holdback is required for the strongest accuracy claim.

## RTX 3050 4 GB conclusion

The machine has an RTX 3050 Laptop GPU with 4,096 MiB, but `external/replay-calib` contains CPU-only PyTorch (`2.14.1+cpu`). Therefore CPU execution is verified; CUDA execution and peak VRAM are **not verified**. Model file size alone is insufficient to promise that YOLOv8x pose will fit reliably in 4 GB under this Windows runtime.

