import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { avatarQualityForDistance, QUALITY_UPDATE_INTERVAL } from '../src/avatarQuality.js';
import {
  AUTHORED_CLIP_BINDINGS, UNSUPPORTED_AUTHORED_STATES,
  clipForMotionState, contactFromFootSample, directionalPresentation,
  playbackRateForMotion, riggedAnimationState, stripRootTranslationTracks,
} from '../src/riggedLocomotion.js';

test('supported locomotion states map only to authored clips', () => {
  assert.equal(clipForMotionState('WALK'), 'Walk_Loop');
  assert.equal(clipForMotionState('SPRINT'), 'Sprint_Loop');
  assert.equal(clipForMotionState('STRAFE_LEFT'), 'Idle_Loop');
  assert.ok(UNSUPPORTED_AUTHORED_STATES.includes('BACKPEDAL'));
});

test('missing authored clips are reported instead of fabricated', () => {
  assert.equal(clipForMotionState('WALK', ['Idle_Loop']), null);
  assert.equal(clipForMotionState('UNKNOWN', ['Idle_Loop']), 'Idle_Loop');
});

test('playback scaling is bounded and speed aware', () => {
  assert.equal(playbackRateForMotion('IDLE', 0), 1);
  assert.equal(playbackRateForMotion('WALK', 1.35), 1);
  assert.equal(playbackRateForMotion('SPRINT', 30), 1.38);
});

test('root translation tracks are removed from imported clips', () => {
  const clip = new THREE.AnimationClip('walk', 1, [
    new THREE.VectorKeyframeTrack('root.position', [0, 1], [0, 0, 0, 1, 0, 0]),
    new THREE.QuaternionKeyframeTrack('pelvis.quaternion', [0, 1], [0, 0, 0, 1, 0, 0, 0, 1]),
  ]);
  const sanitized = stripRootTranslationTracks(clip);
  assert.deepEqual(sanitized.tracks.map(track => track.name), ['pelvis.quaternion']);
  assert.equal(clip.tracks.length, 2);
});

test('engine-neutral rigged state preserves source and render roots', () => {
  const estimate = { entity_id: 'track:8', timestamp_ms: 4800, position: { x_m: 2, y_m: 3 }, motion_state: 'JOG', reliable: true };
  const state = riggedAnimationState(estimate, { visual_motion_state: 'JOG' }, AUTHORED_CLIP_BINDINGS.JOG);
  assert.deepEqual(state.source_position, { x_m: 2, y_m: 3 });
  assert.deepEqual(state.render_root_position, state.source_position);
  assert.equal(state.historical_body_pose_verified, false);
  assert.equal(state.root_motion_policy, 'SOURCE_TRACKING_OWNS_WORLD_ROOT');
  assert.deepEqual(state.world_position, { x_m: 2, y_m: 3 });
  assert.equal(state.animation_clip_identifier, AUTHORED_CLIP_BINDINGS.JOG);
  assert.equal(state.playback_phase_0_1, null);
  assert.equal(state.playback_rate, 1);
  assert.equal(state.motion_confidence, 'SUPPORTED');
  assert.equal(state.animation_provenance, 'licensed_authored_clip_selected_from_reconstructed_motion');
  assert.equal(state.ik_policy, 'TWO_BONE_IK_NOT_APPLIED');
});

test('avatar quality prioritizes focal and uses hysteresis at distance boundaries', () => {
  assert.deepEqual(QUALITY_UPDATE_INTERVAL, { HIGH: 1, MEDIUM: 2, LOW: 3 });
  assert.equal(avatarQualityForDistance(100, null, { focal: true }), 'HIGH');
  assert.equal(avatarQualityForDistance(11), 'HIGH');
  assert.equal(avatarQualityForDistance(14, 'HIGH'), 'HIGH');
  assert.equal(avatarQualityForDistance(16, 'HIGH'), 'MEDIUM');
  assert.equal(avatarQualityForDistance(35, 'MEDIUM'), 'MEDIUM');
  assert.equal(avatarQualityForDistance(37, 'MEDIUM'), 'LOW');
  assert.equal(avatarQualityForDistance(5, null, { mode: 'LOW' }), 'LOW');
});

test('directional fallback is labeled approximate and never historical', () => {
  const fallback = directionalPresentation('STRAFE_LEFT', ['Idle_Loop', 'Walk_Loop'], true);
  assert.equal(fallback.clip, 'Walk_Loop');
  assert.equal(fallback.provenance, 'APPROXIMATE_ROTATED_FORWARD_GAIT');
  assert.match(fallback.limitation, /not reconstructed historical/i);
  const safe = directionalPresentation('BACKPEDAL', ['Idle_Loop', 'Walk_Loop'], false);
  assert.equal(safe.provenance, 'SAFE_IDLE_FALLBACK');
});

test('geometric foot contact detects stance drift without changing the root', () => {
  const previous = { x_m: 1, y_m: .03, z_m: 2, stance: true };
  const contact = contactFromFootSample({ x_m: 1.01, y_m: .035, z_m: 2 }, previous, 1 / 60);
  assert.equal(contact.stance, true);
  assert.ok(Math.abs(contact.drift_m - .01) < 1e-9);
  const swing = contactFromFootSample({ x_m: 1, y_m: .2, z_m: 2 }, previous, 1 / 60);
  assert.equal(swing.stance, false);
});
