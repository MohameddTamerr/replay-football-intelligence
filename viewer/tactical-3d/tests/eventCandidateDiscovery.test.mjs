import test from 'node:test';
import assert from 'node:assert/strict';
import {
  discoverTacticalEventCandidates, evaluateEventCandidates, reviewTacticalEventCandidate,
} from '../src/eventCandidateDiscovery.js';

const entity = (id, x, y, team, state = 'observed') => ({ entity_id: id, x_m: x, y_m: y, team_id: team, observation_state: state });
const scenario = {
  scenario_id: 'candidate-fixture', data_kind: 'real_tracking_experimental', duration_ms: 800, nominal_fps: 25,
  source: { video: { uri: '/fixture.mp4', fps: 25, scenario_to_video: 'video_time_ms = 1000 + scenario_time_ms' } },
  entities: [
    { entity_id: 'track:1', tracker_id: 1, team_id: 'TEAM_A', identity_kind: 'tracker_identity', role: 'player' },
    { entity_id: 'track:2', tracker_id: 2, team_id: 'TEAM_B', identity_kind: 'tracker_identity', role: 'player' },
    { entity_id: 'track:3', tracker_id: 3, team_id: 'TEAM_A', identity_kind: 'tracker_identity', role: 'player' },
  ],
  frames: Array.from({ length: 21 }, (_, frameId) => {
    const t = frameId * 40;
    const progress = frameId / 20;
    return {
      frame_id: frameId, scenario_time_ms: t, source_timestamp_ms: 1000 + t, calibration_status: 'homography_present',
      entities: [
        entity('track:1', progress * 8, 0, 'TEAM_A'),
        entity('track:2', 8.5, 1, 'TEAM_B'),
        entity('track:3', 16, 4, 'TEAM_A'),
      ],
      ball: { x_m: progress * 8 + (frameId < 10 ? 7 - progress * 7 : 0.5), y_m: 0, observation_state: 'observed' },
    };
  }),
};

test('discovery produces evidence-linked geometric candidates without ratings or possession claims', () => {
  const result = discoverTacticalEventCandidates(scenario, { sampleStride: 1, lookbackFrames: 5, cooldownMs: 0, movementM: 1 });
  assert.ok(result.candidates.length > 0);
  for (const candidate of result.candidates) {
    assert.equal(candidate.prediction.automatic_score, null);
    assert.equal(candidate.prediction.tactical_polarity, 'UNASSESSED');
    assert.equal(candidate.prediction.is_verified_action, false);
    assert.equal(candidate.player.verified_physical_identity, false);
    assert.equal(candidate.review.status, 'PROPOSED');
    assert.equal(candidate.source_video.source_timestamp_ms, candidate.source_timestamp_ms);
    assert.match(candidate.evidence_quality.claim_boundary, /not a verified football action/i);
  }
});

test('inferred ball samples cannot create ball-dependent candidates', () => {
  const uncertain = structuredClone(scenario);
  uncertain.frames.forEach(frame => { frame.ball.observation_state = 'inferred'; });
  const result = discoverTacticalEventCandidates(uncertain, { sampleStride: 1, lookbackFrames: 5, cooldownMs: 0, movementM: 100 });
  assert.equal(result.candidates.filter(item => item.prediction.category.includes('BALL') || item.prediction.category === 'PASSING_WINDOW_HYPOTHESIS').length, 0);
});

test('review decisions preserve the prediction snapshot and remain separate', () => {
  const candidate = discoverTacticalEventCandidates(scenario, { sampleStride: 1, lookbackFrames: 5, cooldownMs: 0, movementM: 1 }).candidates[0];
  const reviewed = reviewTacticalEventCandidate(candidate, {
    status: 'ACCEPTED', reviewer: 'coach-1', note: 'Useful review point.', tacticalInterpretation: 'Discuss spacing.', reviewedAt: '2026-10-19T00:00:00.000Z',
  });
  assert.deepEqual(reviewed.prediction_snapshot, candidate.prediction);
  assert.equal(reviewed.coach_review.tactical_interpretation_is_observation, false);
  assert.equal(reviewed.training_eligible, true);
  assert.equal(candidate.review.status, 'PROPOSED');
});

test('corrected decisions require a valid geometric category', () => {
  const candidate = discoverTacticalEventCandidates(scenario, { sampleStride: 1, lookbackFrames: 5, cooldownMs: 0, movementM: 1 }).candidates[0];
  assert.throws(() => reviewTacticalEventCandidate(candidate, { status: 'CORRECTED', reviewer: 'coach-1', correctedCategory: 'GOAL' }));
});

test('evaluation metrics are unavailable without independent review labels', () => {
  const set = discoverTacticalEventCandidates(scenario, { sampleStride: 1, lookbackFrames: 5, cooldownMs: 0, movementM: 1 });
  const evaluation = evaluateEventCandidates(set, []);
  assert.equal(evaluation.precision.status, 'UNAVAILABLE');
  assert.equal(evaluation.recall.status, 'UNAVAILABLE');
  assert.equal(evaluation.temporal_localization_ms.status, 'UNAVAILABLE');
});

test('evaluation matches only explicitly independently reviewed references', () => {
  const set = discoverTacticalEventCandidates(scenario, { sampleStride: 1, lookbackFrames: 5, cooldownMs: 0, movementM: 1 });
  const candidate = set.candidates[0];
  const references = [
    { independently_reviewed: false, category: candidate.prediction.category, player_id: candidate.player.entity_id, scenario_timestamp_ms: candidate.scenario_timestamp_ms },
    { independently_reviewed: true, category: candidate.prediction.category, player_id: candidate.player.entity_id, scenario_timestamp_ms: candidate.scenario_timestamp_ms + 80 },
  ];
  const evaluation = evaluateEventCandidates(set, references, { toleranceMs: 100 });
  assert.equal(evaluation.independently_reviewed_reference_count, 1);
  assert.equal(evaluation.true_positive_matches, 1);
  assert.equal(evaluation.temporal_localization_ms.status, 'AVAILABLE');
  assert.ok(evaluation.temporal_localization_ms.median_absolute_error <= 80);
});
