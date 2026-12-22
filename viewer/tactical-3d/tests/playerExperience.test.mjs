import test from 'node:test';
import assert from 'node:assert/strict';
import {
  advanceGazeAngle, approximateHeadingSuggestion, approximateInitialHeading, assistedLookSuggestion,
  automaticGazeAllowed, crossedDecisionTimestamp, decisionRecord, firstPersonPose, GAZE_MODES,
  initialHeadingFromVelocity, recommendedFocalPlayer, scenarioQuality, shortestAngleDelta, supportedBallWeight,
} from '../src/playerExperience.js';
import {
  createScanningSession, deriveScanningEvents, finishScanningSession, HEAD_POSE_STATES,
  historicalOrientationAt, scanningComparison, scanningSample,
} from '../src/scanningExperience.js';

test('first-person pose uses pitch coordinates and configured eye height', () => {
  const pose = firstPersonPose({ x_m: 12, y_m: -8 }, 1.8, 0, 0);
  assert.deepEqual(pose.position, [12, 1.8, 8]);
  assert.deepEqual(pose.direction, [0, 0, -1]);
});

test('first-person pose is unavailable when focal tracking is missing', () => {
  assert.equal(firstPersonPose(null, 1.72, 0, 0), null);
});

test('heading is derived from velocity without claiming gaze', () => {
  assert.ok(Math.abs(initialHeadingFromVelocity({ velocity_x_mps: 1, velocity_y_mps: 0 }) - Math.PI / 2) < 1e-9);
  assert.equal(initialHeadingFromVelocity({ velocity_x_mps: 0, velocity_y_mps: 2 }), 0);
  assert.equal(initialHeadingFromVelocity({ velocity_x_mps: 0, velocity_y_mps: 0 }), 0);
});

test('approximate heading prefers a supported ball then pitch interior', () => {
  assert.ok(Math.abs(approximateInitialHeading({ x_m: 0, y_m: -30 }, { x_m: 10, y_m: 0, observation_state: 'observed' }) - Math.atan2(10, 30)) < 1e-9);
  assert.equal(approximateInitialHeading({ x_m: 0, y_m: -33, velocity_x_mps: 0, velocity_y_mps: -3 }), 0);
});

test('focal recommendation favors stable interior player with nearby observations', () => {
  const scenario = {
    entities: [
      { entity_id: 'edge', role: 'player', team_id: 'TEAM_A' },
      { entity_id: 'centre', role: 'player', team_id: 'TEAM_A' },
    ],
    frames: Array.from({ length: 5 }, (_, frame_id) => ({
      frame_id, scenario_time_ms: frame_id * 40,
      entities: [
        { entity_id: 'edge', x_m: 0, y_m: -33 },
        { entity_id: 'centre', x_m: 0, y_m: 0 },
      ],
    })),
  };
  assert.equal(recommendedFocalPlayer(scenario, 80).entityId, 'centre');
});

test('gaze angle advances across the wrap boundary without snapping', () => {
  const current = Math.PI - .05;
  const target = -Math.PI + .05;
  const advanced = advanceGazeAngle(current, target, .1, .2, 0);
  assert.ok(Math.abs(shortestAngleDelta(current, advanced)) <= .021);
  assert.equal(advanceGazeAngle(0, .02, 1, 2, .05), 0);
});

test('assisted look trusts observed ball more than inferred ball and never targets unknown ball', () => {
  const focal = { entity_id: 'p1', x_m: 0, y_m: 0 };
  const observed = assistedLookSuggestion(focal, { x_m: 10, y_m: 0, observation_state: 'observed' }, []);
  const inferred = assistedLookSuggestion(focal, { x_m: 10, y_m: 0, observation_state: 'inferred' }, []);
  const unknown = assistedLookSuggestion(focal, { x_m: 10, y_m: 0, observation_state: 'unknown' }, []);
  assert.equal(observed.source, 'observed_ball_context');
  assert.equal(observed.ballWeight, 1);
  assert.equal(inferred.source, 'inferred_ball_reduced_weight');
  assert.equal(inferred.ballWeight, .28);
  assert.equal(unknown, null);
  assert.equal(supportedBallWeight({ x_m: 2, y_m: 2, reliability_state: 'MISSING' }), 0);
});

test('assisted look can use supported nearby-player context without inventing a ball target', () => {
  const suggestion = assistedLookSuggestion(
    { entity_id: 'p1', x_m: 0, y_m: 0 },
    { x_m: 15, y_m: 0, observation_state: 'unknown' },
    [{ entity_id: 'p2', x_m: 0, y_m: 12 }],
  );
  assert.equal(suggestion.source, 'nearby_player_context');
  assert.equal(suggestion.ballWeight, 0);
  assert.equal(suggestion.yaw, 0);
});

test('approximate heading rejects noisy speed and preserves stable orientation', () => {
  const preserved = approximateHeadingSuggestion(
    { x_m: 0, y_m: 0, velocity_x_mps: 30, velocity_y_mps: 0 },
    { x_m: 2, y_m: 2, observation_state: 'unknown' },
    .7,
  );
  assert.equal(preserved.source, 'stable_previous_heading');
  assert.ok(Math.abs(preserved.yaw - .7) < 1e-9);
  const valid = approximateHeadingSuggestion({ x_m: 0, y_m: 0, velocity_x_mps: 2, velocity_y_mps: 0 }, null, 0);
  assert.equal(valid.source, 'valid_velocity_heading');
  assert.ok(Math.abs(valid.yaw - Math.PI / 2) < 1e-9);
});

test('manual override blocks automatic gaze until its cooldown expires', () => {
  assert.equal(automaticGazeAllowed(GAZE_MODES.FREE, 9000, 0), false);
  assert.equal(automaticGazeAllowed(GAZE_MODES.ASSISTED, 3000, 4000), false);
  assert.equal(automaticGazeAllowed(GAZE_MODES.ASSISTED, 4000, 4000), true);
});

test('decision timestamp crossing is exact and one-directional', () => {
  assert.equal(crossedDecisionTimestamp(4960, 5010, 5000), true);
  assert.equal(crossedDecisionTimestamp(5000, 5040, 5000), false);
});

test('quality warns for missing focal sample and unknown ball', () => {
  const quality = scenarioQuality({
    scenario: { data_kind: 'real_tracking_experimental' },
    frame: { ball: null, ball_reliability_state: 'UNKNOWN', calibration_status: 'homography_present' },
    focalEntityId: 'track:7', focalSample: null, nearbyAvailable: 1,
  });
  assert.equal(quality.trainingGrade, false);
  assert.equal(quality.ballState, 'UNKNOWN');
  assert.ok(quality.warnings.some(item => item.code === 'FOCAL_SAMPLE_MISSING'));
  assert.ok(quality.warnings.some(item => item.code === 'BALL_UNAVAILABLE'));
});

test('decision record stores response time and never declares correctness', () => {
  const record = decisionRecord({
    scenario: { scenario_id: 's1', data_kind: 'experimental' },
    frame: { frame_id: 125, scenario_time_ms: 5000, source_timestamp_ms: 5000 },
    focalEntityId: 'track:7', action: { type: 'PASS_TARGET', target_entity_id: 'track:9' },
    responseTimeMs: 734.6, quality: { ballState: 'OBSERVED', warnings: [] },
    recordedAt: '2026-10-18T00:00:00.000Z',
  });
  assert.equal(record.response_time_ms, 735);
  assert.equal(record.correctness, null);
});

test('historical orientation stays UNKNOWN when angles are unsupported', () => {
  const index = new Map([['track:8:12', {
    entity_id: 'track:8', frame_id: 12, head_yaw_rad: null, head_pitch_rad: null,
    confidence: 0, provenance: 'resolution_feasibility_assessment',
  }]]);
  const pose = historicalOrientationAt(index, 'track:8', 12);
  assert.equal(pose.available, false);
  assert.equal(pose.state, HEAD_POSE_STATES.UNKNOWN);
});

test('coach-authored orientation remains explicitly marked', () => {
  const index = new Map([['track:8:12', {
    entity_id: 'track:8', frame_id: 12, head_yaw_rad: .4, head_pitch_rad: -.1,
    confidence: .8, provenance: 'coach_authored_keyframe',
  }]]);
  const pose = historicalOrientationAt(index, 'track:8', 12);
  assert.equal(pose.available, true);
  assert.equal(pose.state, HEAD_POSE_STATES.COACH_AUTHORED);
});

test('free scanning session records camera provenance and derived turns', () => {
  const session = createScanningSession({ sessionId: 'session-1', scenarioId: 's1', focalPlayerId: 'track:8' });
  session.samples.push(scanningSample({
    scenarioTimeMs: 0, sourceTimestampMs: 0, frameId: 0, yaw: 0, pitch: 0,
    quaternion: [0, 0, 0, 1], position: [0, 1.72, 0],
  }));
  session.samples.push(scanningSample({
    scenarioTimeMs: 120, sourceTimestampMs: 120, frameId: 3, yaw: .6, pitch: .1,
    quaternion: [0, 0, .2, .98], position: [1, 1.72, 0], decisionActive: true,
  }));
  const completed = finishScanningSession(session, { decision: { action: 'PASS' } });
  assert.equal(completed.samples[1].orientation_state, HEAD_POSE_STATES.USER_CONTROLLED);
  assert.equal(completed.metrics.head_turn_count, 1);
  assert.equal(completed.decision.action, 'PASS');
});

test('comparison refuses to fabricate an original timeline', () => {
  const comparison = scanningComparison({ orientations: [{ head_yaw_rad: null, head_pitch_rad: null }] }, { samples: [1], metrics: {} });
  assert.equal(comparison.original_available, false);
  assert.match(comparison.unavailable_reason, /UNKNOWN/);
});

test('scan event derivation handles yaw wrapping', () => {
  const result = deriveScanningEvents([
    { camera_yaw_rad: Math.PI - .1, scenario_timestamp_ms: 0 },
    { camera_yaw_rad: -Math.PI + .1, scenario_timestamp_ms: 100 },
  ]);
  assert.ok(result.metrics.angular_movement_rad < .21);
});
