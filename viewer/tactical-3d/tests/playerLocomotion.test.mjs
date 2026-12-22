import test from 'node:test';
import assert from 'node:assert/strict';
import {
  MOTION_STATES, advanceBodyHeading, advanceGaitPhase, blendLocomotionPresentation,
  engineNeutralAnimationState, estimateLocomotion, gaitParameters, motionStateForSpeed,
  proceduralPose, sampleVelocity,
} from '../src/playerLocomotion.js';

test('motion thresholds distinguish supported locomotion states', () => {
  assert.equal(motionStateForSpeed(0.1), MOTION_STATES.IDLE);
  assert.equal(motionStateForSpeed(1.2), MOTION_STATES.WALK);
  assert.equal(motionStateForSpeed(3), MOTION_STATES.JOG);
  assert.equal(motionStateForSpeed(6), MOTION_STATES.RUN);
  assert.equal(motionStateForSpeed(8), MOTION_STATES.SPRINT);
  assert.equal(motionStateForSpeed(30), MOTION_STATES.UNKNOWN);
});

test('timestamped positions provide velocity without assuming frame duration', () => {
  const velocity = sampleVelocity({ x_m: 2, y_m: 1 }, { x_m: 0, y_m: 0 }, 500, 0);
  assert.deepEqual(velocity, { x: 4, y: 2, source: 'timestamped_world_difference' });
});

test('inferred observations and implausible jumps become UNKNOWN', () => {
  const inferred = estimateLocomotion({ entity_id: 'p1', x_m: 1, y_m: 1, velocity_x_mps: 1, velocity_y_mps: 0, observation_state: 'inferred' }, { timestampMs: 40 });
  assert.equal(inferred.motion_state, MOTION_STATES.UNKNOWN);
  assert.equal(inferred.uncertainty, 'HIGH');
  const jump = estimateLocomotion({ entity_id: 'p1', x_m: 20, y_m: 0, velocity_x_mps: 24, velocity_y_mps: 0, observation_state: 'observed' }, { timestampMs: 80 });
  assert.equal(jump.motion_state, MOTION_STATES.UNKNOWN);
});

test('body heading is rate limited across the wrap boundary', () => {
  const current = Math.PI - .1;
  const target = -Math.PI + .1;
  const advanced = advanceBodyHeading(current, target, .01, 1);
  assert.ok(Math.abs(advanced - current) < .011);
});

test('procedural cadence follows speed and preserves world position separately', () => {
  const estimate = estimateLocomotion({ entity_id: 'p1', x_m: 4, y_m: 5, velocity_x_mps: 4, velocity_y_mps: 0, observation_state: 'observed' }, { timestampMs: 400 });
  const gait = gaitParameters(estimate);
  const pose = proceduralPose(estimate, Math.PI / 2);
  const output = engineNeutralAnimationState(estimate, .4);
  assert.ok(gait.cadence_hz > 0);
  assert.notEqual(pose.left_hip_rad, 0);
  assert.deepEqual(output.position, { x_m: 4, y_m: 5 });
  assert.equal(output.historically_verified_body_motion, false);
});

test('UNKNOWN states expose evidence-based causes', () => {
  const missing = estimateLocomotion(null, { entityId: 'p1', timestampMs: 120 });
  assert.deepEqual(missing.unknown_causes, ['MISSING_TRACKING_OBSERVATION']);
  const calibration = estimateLocomotion(
    { entity_id: 'p1', x_m: 0, y_m: 0, velocity_x_mps: 1, velocity_y_mps: 0, observation_state: 'observed' },
    { timestampMs: 120, calibrationReliable: false },
  );
  assert.equal(calibration.primary_unknown_cause, 'CALIBRATION_INSTABILITY');
});

test('re-rendering the same timestamp does not fabricate a temporal gap', () => {
  const sample = { entity_id: 'p1', x_m: 0, y_m: 0, velocity_x_mps: 3, velocity_y_mps: 0, observation_state: 'observed' };
  const estimate = estimateLocomotion(sample, { timestampMs: 120, previousTimestampMs: 120, previousSample: sample });
  assert.equal(estimate.motion_state, MOTION_STATES.JOG);
  assert.equal(estimate.primary_unknown_cause, null);
});

test('presentation blending decays unsupported motion rather than snapping', () => {
  const supported = estimateLocomotion(
    { entity_id: 'p1', x_m: 0, y_m: 0, velocity_x_mps: 4, velocity_y_mps: 0, observation_state: 'observed' },
    { timestampMs: 0 },
  );
  const moving = blendLocomotionPresentation(null, supported, .04);
  const unsupported = estimateLocomotion(null, { entityId: 'p1', timestampMs: 40 });
  const decaying = blendLocomotionPresentation(moving, unsupported, .04);
  assert.ok(decaying.visual_speed_mps > 0);
  assert.ok(decaying.visual_speed_mps < moving.visual_speed_mps);
  assert.equal(decaying.reliability, 'DECAYING_UNCERTAIN_POSE');
});

test('distance-driven gait phase and procedural foot contacts remain explicit approximations', () => {
  const estimate = estimateLocomotion(
    { entity_id: 'p1', x_m: 0, y_m: 0, velocity_x_mps: 2, velocity_y_mps: 0, observation_state: 'observed' },
    { timestampMs: 0 },
  );
  const gait = gaitParameters(estimate);
  const phase = advanceGaitPhase(0, gait.stride_length_m / 2, gait);
  const pose = proceduralPose(estimate, phase);
  assert.ok(Math.abs(Math.abs(phase) - Math.PI) < 1e-9);
  assert.notEqual(pose.left_foot_contact, pose.right_foot_contact);
  const state = engineNeutralAnimationState(estimate, 0, null, pose);
  assert.equal(state.foot_contacts.provenance, 'procedural_phase_estimate_not_observed_contact');
});
