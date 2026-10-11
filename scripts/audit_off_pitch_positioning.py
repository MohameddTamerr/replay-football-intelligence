import json, math

with open("outputs/sample_match/decisions/positioning_opportunities.jsonl") as f:
    pos_opps = [json.loads(l) for l in f]

pitch_x_min, pitch_x_max = -52.5, 52.5
pitch_y_min, pitch_y_max = -34.0, 34.0
tolerance = 0.05 # 5cm numerical tolerance

off_pitch = []

for p in pos_opps:
    x = p["x"]
    y = p["y"]
    
    dx = 0.0
    if x < pitch_x_min:
        dx = pitch_x_min - x
    elif x > pitch_x_max:
        dx = x - pitch_x_max
        
    dy = 0.0
    if y < pitch_y_min:
        dy = pitch_y_min - y
    elif y > pitch_y_max:
        dy = y - pitch_y_max
        
    dist_outside = math.hypot(dx, dy)
    if dist_outside > tolerance:
        off_pitch.append({
            "frame": p["frame_id"],
            "track_id": p["track_id"],
            "x": x,
            "y": y,
            "distance_outside_pitch_m": round(dist_outside, 2),
            "coverage_quality": p["coverage_quality"],
            "positioning_quality": p["positioning_analysis_quality"],
        })

print(f"Total positioning opportunities: {len(pos_opps)}")
print(f"Total off-pitch source opportunities: {len(off_pitch)}")
print("\nOff-pitch opportunities list:")
for o in off_pitch:
    print(f"  Frame F{o['frame']:03d} Track T{o['track_id']:03d}: pos=({o['x']}, {o['y']}) dist_outside={o['distance_outside_pitch_m']}m cov={o['coverage_quality']} qual={o['positioning_quality']}")
