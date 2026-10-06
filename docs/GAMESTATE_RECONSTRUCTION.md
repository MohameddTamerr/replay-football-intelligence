# RE:PLAY Stage 6 — Game State Reconstruction

## 1. Executive Summary

Stage 6 (**Game State Reconstruction**) fuses all approved upstream spatial, temporal, kit appearance, and camera calibration information into one unified, canonical per-frame representation of the football match.

Stage 6 operates under strict semantic boundaries:
- **Spatial & Identity State Reconstruction ONLY**: Tracks, pitch coordinates, team affiliations, and confident jersey numbers.
- **Strictly Deferred to Stage 7+**: Action spotting, ball possession attribution, passing events, shot detection, tactical features, decision analysis, mistake detection, and counterfactuals.
- **Immutable Upstream Pipeline**: Approved Stage 2 calibration, Stage 3 detections, Stage 4 tracks, and Stage 5 identity attributes are consumed as immutable artifacts without re-running previous stages.

---

## 2. Canonical Coordinate System

RE:PLAY uses the standard IFAB pitch coordinate convention established in Stage 0:

- **Units**: Meters ($m$)
- **Origin $(0.0, 0.0)$**: Pitch geometric center (center spot)
- **Length Axis ($X$)**: Longitudinal dimension along the touchlines:
  $$X \in [-52.5, +52.5]\text{ meters}$$
  - $X = -52.5\text{m}$: Left goal line
  - $X = +52.5\text{m}$: Right goal line
- **Width Axis ($Y$)**: Lateral dimension across the pitch:
  $$Y \in [-34.0, +34.0]\text{ meters}$$
  - $Y = -34.0\text{m}$: Bottom touchline (near camera in standard broadcast view)
  - $Y = +34.0\text{m}$: Top touchline (far side across pitch)
- **Attacking Direction**: Stage 6 maintains absolute pitch coordinates. Directional normalization (e.g. standardizing attacking left-to-right) is intentionally deferred to tactical context stages.

---

## 3. Ground-Contact Anchor Semantics

### 3.1 Player / Human Entity Anchor
For human players, goalkeepers, and referees, the ground-contact point (feet on the pitch surface) is approximated using the **bounding-box bottom-center**:
$$u = \frac{x_1 + x_2}{2}, \quad v = y_2$$
The projected point $(X, Y)$ is computed by applying the inverse camera homography $H_{i2p}$ to $(u, v, 1)^T$.
> [!IMPORTANT]
> The geometric bounding box center $(u_c, v_c) = ((x_1+x_2)/2, (y_1+y_2)/2)$ corresponds to player torso height (~1.0–1.2m above turf) and must **NEVER** be projected with planar turf homographies, as it introduces severe perspective parallax displacement.

### 3.2 Match Ball Ground-Plane Approximation
Planar pitch homography mathematically assumes the target point resides on the $Z = 0$ ground turf plane.

When a football is airborne:
1. Homography projection does **NOT** yield true 3D spatial position $(X, Y, Z)$.
2. An airborne ball will project to an apparent turf location displaced along the camera ray.
3. In Stage 6, the ball projection is explicitly stored as an approximate ground-plane contact with `ground_plane_assumption = True` and Turf Height $Z = 0.0\text{m}$.
4. True 3D parabolic trajectory modeling belongs in dedicated multi-view or physics reconstruction modules.

---

## 4. Projection Status & Boundary Semantics

To ensure errors and outliers remain fully auditable, RE:PLAY **NEVER silently clamps** projected positions to pitch boundaries.

Every projected entity is assigned a discrete `ProjectionStatus`:
- `VALID_ON_PITCH`: $|X| \le 52.5\text{m}$ and $|Y| \le 34.0\text{m}$. The entity is located within the regulation field of play.
- `VALID_OFF_PITCH`: Outside regulation pitch markings but within valid runoff boundaries ($|X| \le 60.0\text{m}$, $|Y| \le 42.0\text{m}$). Examples: Assistant referees operating along touchlines, players taking corner kicks or throw-ins, coaches in technical areas.
- `OUTLIER`: Coordinate exceeds runoff bounds ($|X| > 60.0\text{m}$ or $|Y| > 42.0\text{m}$) or is geometrically anomalous.
- `INVALID_HOMOGRAPHY`: Matrix is singular, ill-conditioned, contains NaN/Inf, or produces non-finite projections.
- `NO_CALIBRATION`: Calibration unavailable for the frame.

---

## 5. Raw vs. Filtered Pitch Positions

To preserve ground-truth auditability while providing clean trajectories for downstream tactical analysis:
- `pitch_position_raw`: The exact, unedited planar homography projection $[X_{raw}, Y_{raw}]$.
- `pitch_position_filtered`: A conservative, track-aware temporal low-pass filter (exponential moving average $\alpha = 0.65$) applied strictly across continuous valid observations within a single tracklet.
- The filtered position **never bridges across camera cuts, occlusion restarts, or outlier projections**, ensuring camera jumps and calibration failures are never artificially concealed.

---

## 6. Calibration Provenance & Modes

Calibration state is tracked frame-by-frame:
- `DIRECT`: Exact homography computed from detected pitch keypoints in that frame.
- `INTERPOLATED`: Geometrically blended homography matrix linearly interpolated between verified bounding calibration frames.
- `HELD`: Homography carried forward or backward from the nearest calibrated frame at sequence boundaries.
- `UNAVAILABLE`: Calibration missing or failed numerical validation.

---

## 7. Entity Identity Semantics

Track IDs remain **anonymous temporal identities** (e.g., `T034`, `T192`).
- No fabricated player names (e.g. no roster hallucinations).
- Team affiliations are inherited directly from approved Stage 5 clustering (`TEAM_A`, `TEAM_B`, `UNKNOWN`, or `null` for match officials).
- Jersey numbers are populated **only** if approved as `CONFIDENT` in Stage 5 (e.g., `T192 #1`). All others remain `null` with jersey status indicated.

---

## 8. Physical Sanity & Diagnostic Flags

Human displacement between consecutive valid frames ($dt = 0.04\text{s}$) is computed descriptively:
$$\text{speed} = \frac{\Delta d}{\Delta t}\quad (\text{m/s})$$
If $\text{speed} > 15.0\text{m/s}$ (~54 km/h), the frame observation is flagged with `PHYSICAL_SPEED_OUTLIER`.
- This is a diagnostic flag highlighting detector box vertical jitter under extreme perspective foreshortening. Trajectories are not automatically edited or smoothed away.

---

## 9. Known Limitations

1. **Mono-Camera Ball Elevation**: Airborne footballs project distortedly onto the planar turf.
2. **Perspective Foreshortening Jitter**: Bounding box foot-point jitter in the far half of the pitch produces instantaneous velocity spikes.
3. **Out-of-Frame Players**: Broadcast cameras capture only a subset of the 22 players at any given moment. Missing players are not artificially hallucinated.

---

## 10. Downstream Contract & Three-Tier Human Eligibility Semantics

### 10.1 Downstream Mandate for Stage 7+
All downstream tactical and analytical stages (Action Spotting, Ball Possession, Pass Detection, Spatial Metrics, Decision Analysis) **MUST** filter GameState human entities using:
```python
tactical_entities = [e for e in frame.entities if e.tactical_analysis_eligible]
```
Downstream consumers must **NEVER** use `tracker_active == True` as a substitute for tactical presence.
Predicted-human continuity may be used later only by an explicit interpolation or offline reconstruction component.

### 10.2 Three-Tier Human Eligibility Semantics
To prevent "ghost tactical entities" caused by tracker `max_age` retention while preserving 100% of raw Stage 4 tracking provenance, human entity states are categorized into three distinct tiers:

1. `tracker_active: bool`:
   - **Definition**: True for all entities maintained by the Stage 4 multi-object tracker.
   - **Purpose**: Raw tracker provenance, diagnostics, and continuity auditing.

2. `continuity_eligible: bool`:
   - **Definition**: True for directly observed entities and short predicted states ($age \le 2$ frames) with no high-IoU ($>0.80$) overlap conflict.
   - **Purpose**: Identity continuity, temporal interpolation support, offline track stitching, diagnostics.

3. `tactical_analysis_eligible: bool`:
   - **Definition**: True if and only if the entity is allowed to participate in instantaneous tactical calculations (e.g., spacing, pressure, passing lanes, team shape).
   - **Conservative Default Policy**:
     - `OBSERVED` humans: `tactical_analysis_eligible = True`
     - `PREDICTED` humans: `tactical_analysis_eligible = False` (strictly 0 predicted humans participate by default).
   - **Backwards Compatibility**: `analysis_eligible` is maintained as an alias for `tactical_analysis_eligible`.

### 10.3 Ball Semantics: Explicit Distinction
The observed-only restriction applies strictly to humans. The match ball maintains distinct Kalman prediction semantics:
- Ball predictions are explicitly marked with `is_predicted: bool`.
- Ball pitch coordinates represent a **ground-plane turf contact approximation ($Z=0$)**, NOT a true 3D spatial position.
- `ground_plane_assumption: bool = True` is permanently attached to all `BallState` projections.

### 10.4 High-Overlap Predicted Track Disambiguation
When a predicted track strongly overlaps ($\text{IoU} > 0.80$) an observed entity in the same frame, the predicted entity is marked `continuity_eligible = False` and `tactical_analysis_eligible = False` with the diagnostic flag `STALE_PREDICTION_OVERLAP`. Neither track is deleted or merged, preserving 100% raw Stage 4 tracking provenance.


