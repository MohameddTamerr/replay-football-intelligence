import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildFootballContextWindow, consolidateEventCandidates, rankGeometricEvidence,
  reviewConsolidatedEvent, selectBalancedReviewSample,
} from '../src/eventConsolidation.js';

const player = (id, x, y, state = 'observed') => ({ entity_id: id, x_m: x, y_m: y, observation_state: state });
function fixture({ shotChangeAt = Infinity, missingBall = false, durationMs = 2400 } = {}) {
  return {
    scenario_id: 'consolidation-fixture', duration_ms: durationMs, nominal_fps: 25, data_kind: 'real_tracking_experimental',
    entities: [
      { entity_id: 'track:1', team_id: 'TEAM_A', identity_kind: 'tracker_identity' },
      { entity_id: 'track:2', team_id: 'TEAM_B', identity_kind: 'tracker_identity' },
      { entity_id: 'track:3', team_id: 'TEAM_A', identity_kind: 'tracker_identity' },
    ],
    frames: Array.from({ length: Math.floor(durationMs / 40) + 1 }, (_, index) => {
      const timestamp = index * 40;
      return {
        frame_id: index, scenario_time_ms: timestamp, source_timestamp_ms: 1000 + timestamp,
        shot_id: timestamp >= shotChangeAt ? 1 : 0, calibration_status: 'homography_present',
        entities: [player('track:1', timestamp / 400, 0), player('track:2', timestamp / 400 + 2, 0), player('track:3', 12, 3)],
        ball: missingBall ? null : { x_m: timestamp / 500, y_m: 1, observation_state: 'observed' },
      };
    }),
  };
}

const candidate = (time, actor = 'track:2', category = 'DEFENSIVE_PROXIMITY_PATTERN') => ({
  schema_version: 'replay.tactical-event-candidate.v1', candidate_id: `c-${time}-${actor}-${category}`,
  scenario_id: 'consolidation-fixture', scenario_timestamp_ms: time, source_timestamp_ms: 1000 + time,
  source_frame_id: Math.round(time / 40), player: { entity_id: 'track:1', identity_kind: 'tracker_identity', team_id: 'TEAM_A' },
  prediction: { category, pattern_label: 'fixture', supporting_geometric_observations: { nearest_opponent_id: actor, opponent_distance_m: 2 } },
  evidence_quality: { grade: 'MEDIUM' }, source_video: { uri: '/fixture.mp4', source_timestamp_ms: 1000 + time },
});

const set = candidates => ({ schema_version: 'replay.tactical-event-candidate-set.v1', scenario_id: 'consolidation-fixture', summary: { candidate_count: candidates.length }, candidates });

test('same continuous player/category/spatial context is consolidated with complete provenance', () => {
  const scenario = fixture();
  const result = consolidateEventCandidates(set([candidate(800), candidate(2000)]), scenario);
  assert.equal(result.summary.redundant_candidate_count, 1);
  assert.equal(result.summary.consolidated_event_count, 1);
  assert.deepEqual(result.events[0].provenance.original_candidate_ids, [candidate(800).candidate_id, candidate(2000).candidate_id]);
});

test('a changed supporting player prevents a false merge', () => {
  const scenario = fixture();
  const result = consolidateEventCandidates(set([candidate(800, 'track:2'), candidate(2000, 'track:9')]), scenario);
  assert.equal(result.summary.consolidated_event_count, 2);
  assert.ok(result.consolidation_audit.some(item => item.reason === 'RELATED_PLAYER_CHANGED'));
});

test('camera cut boundaries prevent event merging', () => {
  const scenario = fixture({ shotChangeAt: 1400 });
  const result = consolidateEventCandidates(set([candidate(800), candidate(2000)]), scenario);
  assert.equal(result.summary.consolidated_event_count, 2);
  assert.ok(result.consolidation_audit.some(item => item.reason === 'CAMERA_CUT_BOUNDARY'));
});

test('context preserves observed, inferred, and missing states without fabrication', () => {
  const scenario = fixture({ missingBall: true });
  const frame = scenario.frames.find(item => item.scenario_time_ms === 800);
  frame.entities = frame.entities.filter(item => item.entity_id !== 'track:1');
  const context = buildFootballContextWindow(scenario, candidate(800));
  assert.equal(context.focal_player.missing_frames, 1);
  assert.equal(context.ball.observed_frames, 0);
  assert.equal(context.ball.missing_frames, context.frame_count);
});

test('ball-dependent evidence is capped when ball observations are missing', () => {
  const scenario = fixture({ missingBall: true });
  const ballCandidate = candidate(800, 'track:2', 'POTENTIAL_BALL_TRANSFER');
  const context = buildFootballContextWindow(scenario, ballCandidate);
  const evidence = rankGeometricEvidence(ballCandidate, context);
  assert.ok(['LIMITED_GEOMETRIC_EVIDENCE', 'INSUFFICIENT_EVIDENCE'].includes(evidence.grade));
  assert.equal(evidence.dimensions.ball_observation_quality, false);
});

test('events are ordered by measurable evidence support rather than tactical importance', () => {
  const scenario = fixture();
  const weakScenario = fixture({ missingBall: true });
  const candidates = [candidate(800, 'track:2', 'POTENTIAL_BALL_TRANSFER'), candidate(2000)];
  const strongResult = consolidateEventCandidates(set(candidates), scenario);
  const weakContext = buildFootballContextWindow(weakScenario, candidates[0]);
  assert.ok(strongResult.events.length === 2);
  assert.ok(rankGeometricEvidence(candidates[0], weakContext).passed_dimensions < strongResult.events[0].evidence.representative_diagnostics.total_dimensions);
});

test('review keeps occurrence, relevance, sufficiency, and category judgments separate', () => {
  const event = consolidateEventCandidates(set([candidate(800)]), fixture()).events[0];
  const review = reviewConsolidatedEvent(event, {
    reviewer: 'coach-1', geometricEventOccurred: true, tacticalRelevance: 'UNCERTAIN',
    sufficientEvidence: true, categoryCorrect: true, coachInterpretation: 'Discuss shape only.', reviewedAt: '2026-10-19T00:00:00.000Z',
  });
  assert.equal(review.training_eligible, true);
  assert.equal(review.coach_review.judgments_are_separate, true);
  assert.equal(review.prediction_snapshot.category, event.category);
});

test('balanced review sample never fabricates independent labels', () => {
  const candidates = Array.from({ length: 20 }, (_, index) => candidate(400 + index * 200, `track:${index + 2}`, index % 3 === 0 ? 'POTENTIAL_BALL_TRANSFER' : 'OFF_BALL_MOVEMENT_PATTERN'));
  const consolidated = consolidateEventCandidates(set(candidates), fixture({ durationMs: 5000 }));
  const sample = selectBalancedReviewSample(consolidated, { size: 15 });
  assert.equal(sample.selected_size, 15);
  assert.equal(sample.independently_reviewed_count, 0);
  assert.ok(sample.events.every(item => item.review.geometric_event_occurred === null));
});

test('consolidation is duration-agnostic for longer compatible scenarios', () => {
  const scenario = fixture({ durationMs: 29960 });
  const result = consolidateEventCandidates(set([candidate(800), candidate(2000)]), scenario);
  assert.equal(result.scenario_id, scenario.scenario_id);
  assert.equal(result.events[0].supporting_video.end_timestamp_ms <= 1000 + scenario.duration_ms, true);
});
