# RE:PLAY v2 — Canonical Coordinate System & Spatial Conventions

## 1. Executive Summary

A core failure mode in multi-camera and multi-repository sports vision pipelines is coordinate ambiguity. Different tools adopt conflicting conventions:
- Some place the origin $(0, 0)$ at the top-left corner of the pitch.
- Some use centimeter units, others meters, others normalized $[0, 1]$ coordinates.
- Some tie the $+X$ axis permanently to the "attacking direction" of a specific team, causing coordinates to invert at halftime.

RE:PLAY establishes a single, invariant, metric **Canonical Pitch Coordinate System**.

---

## 2. Canonical Pitch Coordinate Standard

```
                                  Touchline (+Y = +34.0m)
           +---------------------------------+---------------------------------+
           |                                 |                                 |
           |             +---+               |               +---+             |
           |             |   |               | (0, 0)        |   |             |
Goal Line  |     +-------+   |               o Center Spot   |   +-------+     | Goal Line
(-52.5m)   | [G] |           |             / | \             |           | [G] | (+52.5m)
           |     +-------+   |            |  |  |            |   +-------+     |
           |             |   |             \ | /             |   |             |
           |             +---+               |               +---+             |
           |                                 |                                 |
           +---------------------------------+---------------------------------+
                                  Touchline (-Y = -34.0m)
           <--------------------------- 105.0 meters -------------------------->
```

### 2.1 Dimensions and Units
- **Unit of Measurement**: Metric **meters** ($m$) for all physical positions, and **meters per second** ($m/s$) for velocities.
- **Default Reference Pitch**: Standard FIFA tournament pitch:
  - **Length**: $105.0\text{ m}$
  - **Width**: $68.0\text{ m}$
- **Configurable Dimensions**: Because stadium dimensions vary across competitions (e.g., length $100\text{ m}$ to $110\text{ m}$, width $64\text{ m}$ to $75\text{ m}$), RE:PLAY schemas and configuration store `pitch_length_m` (default: `105.0`) and `pitch_width_m` (default: `68.0`). Canonical coordinates are normalized to the nominal $105 \times 68$ reference model when cross-match comparative statistics are generated.

### 2.2 Origin and Axis Directions
- **Origin $(0.0, 0.0, 0.0)$**: Located precisely at the **center spot of the pitch** on the grass surface ($Z = 0.0$).
- **X-Axis (Pitch Length)**:
  - Parallel to the touchlines.
  - Range: $[-L/2, +L/2]$, nominally $[-52.5\text{ m}, +52.5\text{ m}]$.
  - $-52.5\text{ m}$: Left goal line (outer edge).
  - $+52.5\text{ m}$: Right goal line (outer edge).
  - $0.0\text{ m}$: Halfway line.
- **Y-Axis (Pitch Width)**:
  - Parallel to the halfway line / goal lines.
  - Range: $[-W/2, +W/2]$, nominally $[-34.0\text{ m}, +34.0\text{ m}]$.
  - $-34.0\text{ m}$: Bottom touchline (as seen from standard main broadcast camera stand).
  - $+34.0\text{ m}$: Top touchline (far touchline opposite main broadcast camera).
- **Z-Axis (Height Above Turf)**:
  - Perpendicular to the pitch plane, pointing upwards.
  - Range: $[0.0\text{ m}, +15.0\text{ m}]$.
  - $Z = 0.0\text{ m}$: Turf surface.
  - Crossbar height: $2.44\text{ m}$.

---

## 3. Direction of Play Invariance

**Rule**: The physical coordinate system $(X, Y, Z)$ NEVER changes when teams switch sides at halftime or when cameras switch perspectives.

- A player standing at $(X = 20.0, Y = 10.0)$ is always physically located 20 meters to the right of the center circle, regardless of whether their team is attacking to the right $(+X)$ or to the left $(-X)$.
- **Attacking Direction Property**: Attacking direction is decoupled from spatial coordinates and stored as an explicit state metadata attribute:
  ```yaml
  attacking_direction:
    home: "+X"   # Home team attacks towards positive X (right goal)
    away: "-X"   # Away team attacks towards negative X (left goal)
  ```
- When computing progressive metrics (such as Expected Threat / xT or progressive passes), analytical functions ingest the team's active `attacking_direction` and invert signs dynamically without corrupting the canonical ground-truth coordinates.

---

## 4. Image-Plane Coordinate Standards

For raw perception data (bounding boxes, camera line detections, keypoints):

### 4.1 Normalized Bounding Boxes
- Format: `[x1, y1, x2, y2]` where:
  - `0.0 <= x1 < x2 <= 1.0` (horizontal axis, left to right)
  - `0.0 <= y1 < y2 <= 1.0` (vertical axis, top to bottom)
- `(0.0, 0.0)` is the top-left pixel of the video frame.
- `(1.0, 1.0)` is the bottom-right pixel of the video frame.
- Normalized coordinates are resolution-invariant (compatible with 720p, 1080p, 4K).

### 4.2 Player Foot Contact Projection Point
- When projecting a player from image plane $(u, v)$ to pitch plane $(X, Y)$ via the 3×3 homography matrix $H_t$, the reference image point is the **bottom-center** of the bounding box:
  $$u_{contact} = \frac{x1 + x2}{2}, \quad v_{contact} = y2$$
- This anchors the projection to the player's feet contacting the turf, satisfying the planar homography assumption ($Z = 0$).

---

## 5. Summary Reference Table

| Dimension | Minimum | Center / Origin | Maximum | Units |
| :--- | :--- | :--- | :--- | :--- |
| **Pitch X (Length)** | $-52.5\text{ m}$ (Left Goal) | $0.0\text{ m}$ (Halfway Line) | $+52.5\text{ m}$ (Right Goal) | Meters ($m$) |
| **Pitch Y (Width)** | $-34.0\text{ m}$ (Near Touchline) | $0.0\text{ m}$ (Pitch Center) | $+34.0\text{ m}$ (Far Touchline) | Meters ($m$) |
| **Pitch Z (Height)** | $0.0\text{ m}$ (Turf) | $0.0\text{ m}$ (Ground Plane) | $+15.0\text{ m}$ (High Ball Flight) | Meters ($m$) |
| **Image X (Normalized)** | $0.0$ (Left) | $0.5$ | $1.0$ (Right) | Unitless ratio |
| **Image Y (Normalized)** | $0.0$ (Top) | $0.5$ | $1.0$ (Bottom) | Unitless ratio |
| **Velocity ($v_x, v_y$)** | $-12.0\text{ m/s}$ | $0.0\text{ m/s}$ (Stationary) | $+12.0\text{ m/s}$ | $m/s$ |
