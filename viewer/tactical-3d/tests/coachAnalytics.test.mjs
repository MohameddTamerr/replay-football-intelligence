import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildContributionEvidence, buildPlayerAnalysis, coachContributionTag, createContributionEvent,
  reviewContributionEvent, trainingLaunchContext,
} from '../src/coachAnalytics.js';

const scenario = {
  scenario_id: 'clip-1', data_kind: 'real_tracking_experimental', duration_ms: 160, nominal_fps: 25,
  entities: [{ entity_id: 'track:8', identity_kind: 'tracker_identity' }],
  frames: [
    { frame_id: 0, scenario_time_ms: 0, source_timestamp_ms: 1000, calibration_status: 'homography_present', entities: [{ entity_id: 'track:8', x_m: 0, y_m: 0, observation_state: 'observed' }], ball: { x_m: 2, y_m: 0, observation_state: 'observed' } },
    { frame_id: 1, scenario_time_ms: 40, source_timestamp_ms: 1040, entities: [{ entity_id: 'track:8', x_m: 1, y_m: 0, observation_state: 'observed' }], ball: { x_m: 30, y_m: 0, observation_state: 'observed' } },
    { frame_id: 2, scenario_time_ms: 80, source_timestamp_ms: 1080, entities: [], ball: { x_m: 2, y_m: 0, observation_state: 'observed' } },
    { frame_id: 3, scenario_time_ms: 120, source_timestamp_ms: 1120, entities: [{ entity_id: 'track:8', x_m: 4, y_m: 0, observation_state: 'inferred' }], ball: null },
    { frame_id: 4, scenario_time_ms: 160, source_timestamp_ms: 1160, entities: [{ entity_id: 'track:8', x_m: 5, y_m: 0, observation_state: 'observed' }], ball: { x_m: 5, y_m: 0, observation_state: 'inferred' } },
  ],
};

test('heatmap separates observed, inferred, and missing samples', () => {
  const analysis = buildPlayerAnalysis(scenario, 'track:8');
  assert.equal(analysis.coverage.observed_samples, 3);
  assert.equal(analysis.coverage.inferred_samples, 1);
  assert.equal(analysis.coverage.missing_samples, 1);
  assert.equal(analysis.occupancy.observed.reduce((a, b) => a + b, 0), 3);
  assert.equal(analysis.occupancy.inferred.reduce((a, b) => a + b, 0), 1);
});

test('movement intensity breaks across missing gaps', () => {
  const analysis = buildPlayerAnalysis(scenario, 'track:8');
  assert.equal(analysis.movement_intensity_m.observed.reduce((a, b) => a + b, 0), 1);
  assert.equal(analysis.movement_intensity_m.inferred_supported.reduce((a, b) => a + b, 0), 1);
  assert.equal(analysis.period.analyzed_duration_ms, 80);
});

test('ball proximity requires observed player and observed ball', () => {
  const analysis = buildPlayerAnalysis(scenario, 'track:8');
  assert.equal(analysis.observed_ball_proximity.eligible_observed_pair_samples, 2);
  assert.equal(analysis.observed_ball_proximity.proximity_samples, 1);
});

test('coach tags remain authored interpretations without scores', () => {
  const tag = coachContributionTag({
    scenarioId: 'clip-1', entityId: 'track:8', scenarioTimeMs: 80,
    category: 'NEUTRAL_ACTION', note: 'Held width according to instruction.',
    tacticalRole: 'wide player', coachInstruction: 'maintain width',
  });
  assert.equal(tag.automatic_score, null);
  assert.match(tag.claim_boundary, /Coach-authored/);
  assert.throws(() => coachContributionTag({ category: 'POSITIVE_CONTRIBUTION', note: '' }));
});

test('coach launch context preserves player, timestamp, and warnings', () => {
  const context = trainingLaunchContext({ scenario, entityId: 'track:8', scenarioTimeMs: 120, warnings: ['BALL_UNAVAILABLE'] });
  assert.equal(context.focal_player_id, 'track:8');
  assert.equal(context.scenario_timestamp_ms, 120);
  assert.equal(context.scanning_mode, 'free_training');
  assert.deepEqual(context.data_quality_warnings, ['BALL_UNAVAILABLE']);
});

test('contribution evidence preserves timestamp, identity provenance, and missing data', () => {
  const evidence = buildContributionEvidence(scenario, 'track:8', 80);
  assert.equal(evidence.matched_scenario_timestamp_ms, 80);
  assert.equal(evidence.player, null);
  assert.equal(evidence.evidence_quality.focal_player_state, 'MISSING');
  assert.equal(evidence.evidence_quality.grade, 'INSUFFICIENT');
});

test('contribution events separate observations from tactical interpretation', () => {
  const event = createContributionEvent({
    scenario, entityId: 'track:8', scenarioTimeMs: 0,
    category: 'SUPPORTING_MOVEMENT', label: 'POSITIVE',
    description: 'Coach sees a useful supporting lane.', coachNote: 'Review against team instruction.',
  });
  assert.equal(event.observed_evidence.player.observation_state, 'observed');
  assert.equal(event.tactical_interpretation.is_observation, false);
  assert.equal(event.review.status, 'DRAFT');
  assert.equal(event.review.validated_label, null);
  assert.equal(event.coach_assessment.automatic_score, null);
});

test('subjective labels require an explicit coach review to become validated', () => {
  const draft = createContributionEvent({
    scenario, entityId: 'track:8', scenarioTimeMs: 0,
    category: 'MISSED_POTENTIAL_OPPORTUNITY', label: 'UNCERTAIN',
    description: 'Possible alternative movement for coach review.',
    alternativeMovement: { description: 'Move into the adjacent central lane.', target_x_m: 6, target_y_m: 4 },
  });
  assert.equal(draft.training_eligible, false);
  assert.equal(draft.tactical_interpretation.alternative_movement.provenance, 'COACH_HYPOTHESIS_NOT_RECONSTRUCTED_GROUND_TRUTH');
  const reviewed = reviewContributionEvent(draft, { status: 'VALIDATED', reviewer: 'coach-1', note: 'Validated as a training discussion.' });
  assert.equal(reviewed.review.validated_label, 'UNCERTAIN');
  assert.equal(reviewed.training_eligible, true);
});

test('role context remains an interpretation boundary, not an automatic score', () => {
  const event = createContributionEvent({
    scenario, entityId: 'track:8', scenarioTimeMs: 0,
    category: 'NEUTRAL_ACTION', label: 'NEUTRAL', description: 'Maintained position.',
    tacticalRole: 'wide player', coachInstruction: 'hold width', formation: 'unknown', matchPhase: 'unknown',
  });
  assert.equal(event.role_context.completeness, 'PARTIAL');
  assert.equal(event.coach_assessment.automatic_score, null);
  assert.match(event.claim_boundary, /No player rating/);
});
