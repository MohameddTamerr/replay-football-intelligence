#!/usr/bin/env python3
"""Generate the Analysis data the viewer reads, from the tracking run itself.

Inputs (the real run in outputs/sample_match):
  gamestate/game_state.jsonl      per frame, per player: pitch_x / pitch_y in metres
  ball_reliability/ball_reliability_run.json   observed / predicted ball counts
  tracking/tracking_run.json      track totals and frame count
  mistakes/mistake_run.json       what the mistake stage assessed and decided

Output: viewer/ui-b/assets/analysis-data.js  (window.replayAnalysis)

Nothing here is invented: every number is counted from those files, and a field
the run does not carry is emitted as null so the screen can say so.
"""
import json
import os
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE = os.path.join(ROOT, 'outputs', 'sample_match')
OUT = os.path.join(ROOT, 'viewer', 'ui-b', 'assets', 'analysis-data.js')

GRID_X, GRID_Y = 12, 8
PITCH_X, PITCH_Y = 52.5, 34.0
INTERVALS = [(0, 15000, '0-15s'), (15000, 30001, '15-30s')]


def load(path):
    with open(path, encoding='utf-8') as fh:
        return json.load(fh)


def grid_of(points):
    g = [[0] * GRID_X for _ in range(GRID_Y)]
    for x, y in points:
        col = min(GRID_X - 1, max(0, int((x + PITCH_X) / (2 * PITCH_X) * GRID_X)))
        row = min(GRID_Y - 1, max(0, int((y + PITCH_Y) / (2 * PITCH_Y) * GRID_Y)))
        g[row][col] += 1
    return g


def main():
    rel = load(os.path.join(SAMPLE, 'ball_reliability', 'ball_reliability_run.json'))
    trk = load(os.path.join(SAMPLE, 'tracking', 'tracking_run.json'))
    mis = load(os.path.join(SAMPLE, 'mistakes', 'mistake_run.json'))

    frames = int(trk.get('total_frames') or rel.get('total_frames') or 0)
    observed = int(rel.get('validated_observed_count') or 0)
    predicted = int(rel.get('predicted_count') or 0)

    # ball presence per five-second window, straight from the frame tracks
    seg_ms = 5000
    ball_segments = []

    players = {}
    interval_points = defaultdict(list)          # (track, interval index) -> [(x,y)]
    per_interval_frames = [0] * len(INTERVALS)
    on_pitch = 0
    off_pitch = 0

    # ball track per frame: observed, predicted, or absent
    tracks_path = os.path.join(SAMPLE, 'tracking', 'tracks.jsonl')
    with open(tracks_path, encoding='utf-8') as fh:
        for line in fh:
            if not line.strip():
                continue
            fr = json.loads(line)
            ms = fr.get('timestamp_ms') or 0
            while len(ball_segments) <= ms // seg_ms:
                i = len(ball_segments)
                ball_segments.append({'from': i * seg_ms, 'to': (i + 1) * seg_ms, 'observed': 0, 'predicted': 0, 'missing': 0})
            bucket = ms // seg_ms
            ball = None
            for t in fr.get('tracks', []):
                if t.get('class_name') == 'ball':
                    ball = t
                    break
            if ball is None:
                ball_segments[bucket]['missing'] += 1
            elif ball.get('is_predicted'):
                ball_segments[bucket]['predicted'] += 1
            else:
                ball_segments[bucket]['observed'] += 1

    path = os.path.join(SAMPLE, 'gamestate', 'game_state.jsonl')
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            if not line.strip():
                continue
            fr = json.loads(line)
            ms = fr.get('timestamp_ms') or 0
            idx = None
            for i, (a, b, _) in enumerate(INTERVALS):
                if a <= ms < b:
                    idx = i
                    break
            for ent in fr.get('entities', []):
                if ent.get('class_name') != 'player':
                    continue
                pos = ent.get('pitch_position_filtered') or ent.get('pitch_position_raw')
                if not pos or len(pos) != 2:
                    continue
                x, y = float(pos[0]), float(pos[1])
                if abs(x) > PITCH_X or abs(y) > PITCH_Y:
                    off_pitch += 1
                    continue
                on_pitch += 1
                tid = ent.get('track_id')
                rec = players.get(tid)
                if rec is None:
                    rec = players[tid] = {
                        'id': tid, 'label': ent.get('track_label') or f'T{tid:03d}',
                        'team': ent.get('team_label') or '', 'frames': 0,
                        'predicted': 0, 'sum_x': 0.0, 'sum_y': 0.0, 'points': [],
                    }
                rec['frames'] += 1
                if ent.get('is_predicted'):
                    rec['predicted'] += 1
                rec['sum_x'] += x
                rec['sum_y'] += y
                rec['points'].append((x, y))
                if idx is not None:
                    interval_points[(tid, idx)].append((x, y))
                    if len(rec['points']) == 1:
                        per_interval_frames[idx] += 1

    out_players = []
    for tid, rec in sorted(players.items(), key=lambda kv: -kv[1]['frames']):
        if rec['frames'] < 15:
            continue
        entry = {
            'id': tid, 'label': rec['label'], 'team': rec['team'],
            'frames': rec['frames'], 'predictedFrames': rec['predicted'],
            'meanX': round(rec['sum_x'] / rec['frames'], 1),
            'meanY': round(rec['sum_y'] / rec['frames'], 1),
            'heat': grid_of(rec['points']),
            'intervals': [],
        }
        for i, (a, b, label) in enumerate(INTERVALS):
            pts = interval_points.get((tid, i), [])
            entry['intervals'].append({
                'label': label,
                'frames': len(pts),
                'heat': grid_of(pts) if pts else None,
            })
        out_players.append(entry)

    coverage = round(observed / frames * 1000) / 10 if frames else None
    data = {
        'generatedFrom': 'outputs/sample_match',
        'match': {
            'frames': frames,
            'tracks': int(trk.get('descriptive_metrics', {}).get('total_tracks') or 0),
            'playerTracks': int(trk.get('descriptive_metrics', {}).get('player_tracks') or 0),
            'ballObserved': observed,
            'ballPredicted': predicted,
            'coverage': coverage,
            'onPitchPoints': on_pitch,
            'offPitchPoints': off_pitch,
        },
        'grid': {'x': GRID_X, 'y': GRID_Y},
        'intervals': [{'label': lbl, 'from': a, 'to': b} for a, b, lbl in INTERVALS],
        'ballSegments': ball_segments,
        'mistakes': {
            'assessed': mis.get('total_events_assessed'),
            'playerLevel': mis.get('player_level_eligible_count'),
            'teamContext': mis.get('team_context_only_count'),
            'insufficient': mis.get('insufficient_evidence_count'),
            'decisionMistakes': mis.get('decision_mistakes_count'),
            'positioningEvaluated': mis.get('positioning_opportunities_evaluated'),
            'positioningEligible': mis.get('positioning_opportunities_eligible'),
        },
        'players': out_players,
    }

    body = json.dumps(data, separators=(',', ':'))
    with open(OUT, 'w', encoding='utf-8') as fh:
        fh.write('// Generated by tools/build_analysis.py from outputs/sample_match - do not edit by hand.\n')
        fh.write('window.replayAnalysis = ')
        fh.write(body)
        fh.write(';\n')

    print('ball segments', [(b['observed'], b['predicted'], b['missing']) for b in ball_segments][:3])
    print('players', len(out_players), 'coverage', coverage, 'on-pitch', on_pitch, 'off-pitch', off_pitch,
          'bytes', os.path.getsize(OUT))


if __name__ == '__main__':
    main()
