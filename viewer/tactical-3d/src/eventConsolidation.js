const GRADE_ORDER = Object.freeze({
  STRONG_GEOMETRIC_EVIDENCE: 4,
  MEDIUM_GEOMETRIC_EVIDENCE: 3,
  LIMITED_GEOMETRIC_EVIDENCE: 2,
  INSUFFICIENT_EVIDENCE: 1,
});

const BALL_DEPENDENT = new Set([
  'POTENTIAL_BALL_RECEPTION', 'POTENTIAL_BALL_TRANSFER', 'POTENTIAL_BALL_PROGRESSION',
  'PASSING_WINDOW_HYPOTHESIS', 'POTENTIAL_BALL_SEPARATION',
]);

const finitePosition = sample => sample && Number.isFinite(sample.x_m) && Number.isFinite(sample.y_m);
const observed = sample => finitePosition(sample) && sample.observation_state === 'observed';
const distance = (a, b) => finitePosition(a) && finitePosition(b) ? Math.hypot(a.x_m - b.x_m, a.y_m - b.y_m) : null;
const entityAt = (frame, entityId) => frame?.entities?.find(entity => entity.entity_id === entityId) || null;
const median = values => {
  const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (!sorted.length) return null;
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
};
const rounded = value => Number.isFinite(value) ? Number(value.toFixed(3)) : null;

function gradeFromPassed(passed, total, hardInsufficient = false) {
  if (hardInsufficient || total === 0) return 'INSUFFICIENT_EVIDENCE';
  if (passed === total) return 'STRONG_GEOMETRIC_EVIDENCE';
  if (passed >= Math.ceil(total * 2 / 3)) return 'MEDIUM_GEOMETRIC_EVIDENCE';
  if (passed >= Math.ceil(total / 3)) return 'LIMITED_GEOMETRIC_EVIDENCE';
  return 'INSUFFICIENT_EVIDENCE';
}

function teamOf(scenario, entityId) {
  const entity = scenario.entities?.find(item => item.entity_id === entityId);
  return entity?.team_id || entity?.team_label || 'UNKNOWN';
}

function maxContinuousObservedRatio(frames, entityId) {
  let longest = 0, run = 0;
  for (const frame of frames) {
    if (observed(entityAt(frame, entityId))) { run += 1; longest = Math.max(longest, run); } else run = 0;
  }
  return frames.length ? longest / frames.length : 0;
}

function temporalStepDiagnostics(frames, entityId) {
  let prior = null, supportedSteps = 0, excessiveSteps = 0, largestStepM = 0;
  for (const frame of frames) {
    const current = entityAt(frame, entityId);
    if (!observed(current)) { prior = null; continue; }
    if (prior) {
      const deltaMs = frame.scenario_time_ms - prior.time;
      const stepM = distance(prior.sample, current);
      if (deltaMs > 0 && deltaMs <= 200 && Number.isFinite(stepM)) {
        supportedSteps += 1;
        largestStepM = Math.max(largestStepM, stepM);
        if (stepM / (deltaMs / 1000) > 15) excessiveSteps += 1;
      }
    }
    prior = { sample: current, time: frame.scenario_time_ms };
  }
  return { supported_steps: supportedSteps, excessive_speed_steps: excessiveSteps, largest_step_m: rounded(largestStepM) };
}

export function buildFootballContextWindow(scenario, candidate, { beforeMs = 800, afterMs = 800, nearbyRadiusM = 20 } = {}) {
  const startMs = Math.max(0, candidate.scenario_timestamp_ms - beforeMs);
  const endMs = Math.min(scenario.duration_ms, candidate.scenario_timestamp_ms + afterMs);
  const frames = scenario.frames.filter(frame => frame.scenario_time_ms >= startMs && frame.scenario_time_ms <= endMs);
  const focalId = candidate.player.entity_id;
  const focalTeam = teamOf(scenario, focalId);
  const focalTrajectory = [];
  const ballSamples = [];
  const nearby = new Map();
  const nearestOpponentDistances = [], nearbyTeammateCounts = [], nearbyOpponentCounts = [];
  const calibration = { reliable: 0, unavailable: 0 };
  const shotIds = new Set();

  for (const frame of frames) {
    const focal = entityAt(frame, focalId);
    if (finitePosition(focal)) focalTrajectory.push({
      scenario_timestamp_ms: frame.scenario_time_ms, x_m: focal.x_m, y_m: focal.y_m,
      observation_state: focal.observation_state, source_frame_id: frame.frame_id,
    });
    const ballState = frame.ball?.observation_state || 'missing';
    ballSamples.push({
      scenario_timestamp_ms: frame.scenario_time_ms, observation_state: ballState,
      x_m: finitePosition(frame.ball) ? frame.ball.x_m : null, y_m: finitePosition(frame.ball) ? frame.ball.y_m : null,
      distance_to_focal_m: distance(focal, frame.ball),
    });
    const reliableCalibration = ['homography_present', 'valid', 'VALID'].includes(frame.calibration_status);
    calibration[reliableCalibration ? 'reliable' : 'unavailable'] += 1;
    shotIds.add(frame.shot_id ?? 0);
    if (!observed(focal)) continue;
    let teammateCount = 0, opponentCount = 0, nearestOpponent = Infinity;
    for (const sample of frame.entities || []) {
      if (sample.entity_id === focalId || !observed(sample)) continue;
      const d = distance(focal, sample);
      if (!Number.isFinite(d) || d > nearbyRadiusM) continue;
      const relation = focalTeam !== 'UNKNOWN' && teamOf(scenario, sample.entity_id) === focalTeam ? 'teammate' : 'opponent_or_unknown';
      const entry = nearby.get(sample.entity_id) || { entity_id: sample.entity_id, relation, observed_frames: 0, minimum_distance_m: Infinity };
      entry.observed_frames += 1;
      entry.minimum_distance_m = Math.min(entry.minimum_distance_m, d);
      nearby.set(sample.entity_id, entry);
      if (relation === 'teammate') teammateCount += 1;
      else { opponentCount += 1; nearestOpponent = Math.min(nearestOpponent, d); }
    }
    nearbyTeammateCounts.push(teammateCount);
    nearbyOpponentCounts.push(opponentCount);
    if (Number.isFinite(nearestOpponent)) nearestOpponentDistances.push(nearestOpponent);
  }

  const observedFocal = focalTrajectory.filter(sample => sample.observation_state === 'observed').length;
  const observedBall = ballSamples.filter(sample => sample.observation_state === 'observed').length;
  const inferredBall = ballSamples.filter(sample => sample.observation_state === 'inferred').length;
  const stepDiagnostics = temporalStepDiagnostics(frames, focalId);
  return {
    schema_version: 'replay.football-context-window.v1',
    start_timestamp_ms: startMs,
    event_timestamp_ms: candidate.scenario_timestamp_ms,
    end_timestamp_ms: endMs,
    frame_count: frames.length,
    focal_player: {
      entity_id: focalId,
      identity_kind: candidate.player.identity_kind,
      identity_provenance: 'TRACKER_IDENTITY_NOT_VERIFIED_ROSTER_IDENTITY',
      observed_frames: observedFocal,
      inferred_frames: focalTrajectory.length - observedFocal,
      missing_frames: frames.length - focalTrajectory.length,
      observation_completeness: frames.length ? observedFocal / frames.length : 0,
      continuous_observed_ratio: maxContinuousObservedRatio(frames, focalId),
      trajectory: focalTrajectory,
      temporal_steps: stepDiagnostics,
    },
    relevant_players: [...nearby.values()].map(item => ({
      ...item, minimum_distance_m: rounded(item.minimum_distance_m),
    })).sort((a, b) => a.minimum_distance_m - b.minimum_distance_m),
    available_space_proxy: {
      median_nearest_opponent_distance_m: rounded(median(nearestOpponentDistances)),
      median_nearby_teammate_count: rounded(median(nearbyTeammateCounts)),
      median_nearby_opponent_or_unknown_count: rounded(median(nearbyOpponentCounts)),
      interpretation: 'Descriptive local geometry only; it does not establish usable tactical space or passing availability.',
    },
    ball: {
      observed_frames: observedBall,
      inferred_frames: inferredBall,
      missing_frames: frames.length - observedBall - inferredBall,
      observed_ratio: frames.length ? observedBall / frames.length : 0,
      samples: ballSamples,
      interpretation: 'Ball state and distance are not possession evidence.',
    },
    calibration: {
      ...calibration,
      reliable_ratio: frames.length ? calibration.reliable / frames.length : 0,
    },
    camera: {
      shot_ids: [...shotIds],
      crosses_camera_cut: shotIds.size > 1,
    },
  };
}

export function rankGeometricEvidence(candidate, context) {
  const geometry = Object.values(candidate.prediction.supporting_geometric_observations || {});
  const geometryCompleteness = geometry.length ? geometry.filter(value => value !== null && value !== undefined).length / geometry.length : 0;
  const ballRequired = BALL_DEPENDENT.has(candidate.prediction.category);
  const dimensions = {
    observation_completeness: context.focal_player.observation_completeness >= 0.8,
    tracking_continuity: context.focal_player.continuous_observed_ratio >= 0.7,
    ball_observation_quality: ballRequired ? context.ball.observed_ratio >= 0.6 : true,
    calibration_reliability: context.calibration.reliable_ratio >= 0.95,
    temporal_consistency: context.focal_player.temporal_steps.supported_steps > 0 && context.focal_player.temporal_steps.excessive_speed_steps === 0,
    geometric_evidence_completeness: geometryCompleteness >= 0.75,
  };
  const passed = Object.values(dimensions).filter(Boolean).length;
  const hardInsufficient = context.frame_count === 0 || context.focal_player.observation_completeness < 0.35
    || context.camera.crosses_camera_cut;
  let grade = gradeFromPassed(passed, Object.keys(dimensions).length, hardInsufficient);
  if (ballRequired && context.ball.observed_ratio < 0.35 && GRADE_ORDER[grade] > GRADE_ORDER.LIMITED_GEOMETRIC_EVIDENCE) {
    grade = 'LIMITED_GEOMETRIC_EVIDENCE';
  }
  return {
    grade,
    passed_dimensions: passed,
    total_dimensions: Object.keys(dimensions).length,
    dimensions,
    diagnostics: {
      observation_completeness: rounded(context.focal_player.observation_completeness),
      continuous_observed_ratio: rounded(context.focal_player.continuous_observed_ratio),
      ball_observed_ratio: rounded(context.ball.observed_ratio),
      calibration_reliable_ratio: rounded(context.calibration.reliable_ratio),
      excessive_speed_steps: context.focal_player.temporal_steps.excessive_speed_steps,
      geometry_completeness: rounded(geometryCompleteness),
    },
    ranking_policy: 'Six equally weighted pass/fail diagnostics. Strong=6/6, medium=4–5, limited=2–3, insufficient=0–1 or a hard continuity/cut failure.',
    claim_boundary: 'Evidence rank describes measurement support, not tactical importance, correctness, or player performance.',
  };
}

function spatialAnchor(context, timestampMs, kind = 'player') {
  const samples = kind === 'ball' ? context.ball.samples : context.focal_player.trajectory;
  return samples.reduce((best, sample) => !finitePosition(sample) ? best
    : !best || Math.abs(sample.scenario_timestamp_ms - timestampMs) < Math.abs(best.scenario_timestamp_ms - timestampMs) ? sample : best, null);
}

function relatedActor(candidate) {
  const observations = candidate.prediction.supporting_geometric_observations || {};
  return observations.nearest_opponent_id || observations.teammate_id || observations.current_nearest_player_id || null;
}

function mergeDecision(previous, current, config) {
  if (previous.candidate.player.entity_id !== current.candidate.player.entity_id) return { merge: false, reason: 'DIFFERENT_FOCAL_PLAYER' };
  if (previous.candidate.prediction.category !== current.candidate.prediction.category) return { merge: false, reason: 'DIFFERENT_CATEGORY' };
  const gap = current.candidate.scenario_timestamp_ms - previous.candidate.scenario_timestamp_ms;
  if (gap > config.maximumGapMs) return { merge: false, reason: 'TEMPORAL_GAP' };
  if (previous.context.camera.shot_ids.at(-1) !== current.context.camera.shot_ids[0]
    || previous.context.camera.crosses_camera_cut || current.context.camera.crosses_camera_cut) return { merge: false, reason: 'CAMERA_CUT_BOUNDARY' };
  const actorA = relatedActor(previous.candidate), actorB = relatedActor(current.candidate);
  if (actorA || actorB) {
    if (actorA !== actorB) return { merge: false, reason: 'RELATED_PLAYER_CHANGED' };
  }
  const playerDistance = distance(spatialAnchor(previous.context, previous.candidate.scenario_timestamp_ms), spatialAnchor(current.context, current.candidate.scenario_timestamp_ms));
  if (!Number.isFinite(playerDistance) || playerDistance > config.maximumPlayerDisplacementM) return { merge: false, reason: 'PLAYER_CONTEXT_CHANGED' };
  if (BALL_DEPENDENT.has(current.candidate.prediction.category)) {
    const ballDistance = distance(spatialAnchor(previous.context, previous.candidate.scenario_timestamp_ms, 'ball'), spatialAnchor(current.context, current.candidate.scenario_timestamp_ms, 'ball'));
    if (!Number.isFinite(ballDistance) || ballDistance > config.maximumBallDisplacementM) return { merge: false, reason: 'BALL_CONTEXT_CHANGED' };
  }
  return { merge: true, reason: 'SAME_CONTINUOUS_GEOMETRIC_SITUATION', gap_ms: gap, player_displacement_m: rounded(playerDistance) };
}

function representativeOf(items) {
  return items.slice().sort((a, b) => GRADE_ORDER[b.evidence.grade] - GRADE_ORDER[a.evidence.grade]
    || b.evidence.passed_dimensions - a.evidence.passed_dimensions
    || a.candidate.scenario_timestamp_ms - b.candidate.scenario_timestamp_ms)[0];
}

function consolidatedEvent(candidateSet, scenario, items, index, config) {
  const representative = representativeOf(items);
  const firstTime = items[0].candidate.scenario_timestamp_ms;
  const lastTime = items.at(-1).candidate.scenario_timestamp_ms;
  const relevant = [...new Set(items.flatMap(item => item.context.relevant_players.map(player => player.entity_id)))];
  const grades = items.map(item => item.evidence.grade);
  const grade = grades.sort((a, b) => GRADE_ORDER[b] - GRADE_ORDER[a])[0];
  const observedBall = items.reduce((sum, item) => sum + item.context.ball.observed_frames, 0);
  const inferredBall = items.reduce((sum, item) => sum + item.context.ball.inferred_frames, 0);
  const missingBall = items.reduce((sum, item) => sum + item.context.ball.missing_frames, 0);
  const sourceStart = Math.max(0, firstTime - config.eventPaddingMs);
  const sourceEnd = Math.min(scenario.duration_ms, lastTime + config.eventPaddingMs);
  return {
    schema_version: 'replay.consolidated-tactical-event.v1',
    event_id: `${scenario.scenario_id}:consolidated:${String(index + 1).padStart(4, '0')}`,
    scenario_id: scenario.scenario_id,
    category: representative.candidate.prediction.category,
    focal_player: representative.candidate.player,
    start_timestamp_ms: sourceStart,
    representative_timestamp_ms: representative.candidate.scenario_timestamp_ms,
    end_timestamp_ms: sourceEnd,
    event_duration_ms: sourceEnd - sourceStart,
    provenance: {
      original_candidate_ids: items.map(item => item.candidate.candidate_id),
      original_candidate_count: items.length,
      all_original_candidates_preserved: true,
    },
    evidence: {
      grade,
      representative_diagnostics: representative.evidence,
      candidate_grades: grades,
      claim_boundary: 'Rank is geometric evidence support, not tactical importance or correctness.',
    },
    relevant_player_ids: relevant,
    ball_state_counts: { observed: observedBall, inferred: inferredBall, missing: missingBall },
    context_window: representative.context,
    supporting_video: {
      ...representative.candidate.source_video,
      start_timestamp_ms: (representative.candidate.source_video.source_timestamp_ms ?? representative.candidate.scenario_timestamp_ms) - (representative.candidate.scenario_timestamp_ms - sourceStart),
      end_timestamp_ms: (representative.candidate.source_video.source_timestamp_ms ?? representative.candidate.scenario_timestamp_ms) + (sourceEnd - representative.candidate.scenario_timestamp_ms),
    },
    review: { status: 'PROPOSED', geometric_event_occurred: null, tactical_relevance: null, sufficient_evidence: null, category_correct: null, coach_interpretation: null },
  };
}

export function consolidateEventCandidates(candidateSet, scenario, options = {}) {
  if (!candidateSet?.candidates || !scenario?.frames) throw new Error('Candidate set and matching scenario are required.');
  if (candidateSet.scenario_id !== scenario.scenario_id) throw new Error('Candidate set and scenario IDs must match.');
  const config = { maximumGapMs: 1600, maximumPlayerDisplacementM: 6, maximumBallDisplacementM: 8, eventPaddingMs: 400, ...options };
  const enriched = candidateSet.candidates.map(candidate => {
    const context = buildFootballContextWindow(scenario, candidate);
    return { candidate, context, evidence: rankGeometricEvidence(candidate, context) };
  }).sort((a, b) => a.candidate.scenario_timestamp_ms - b.candidate.scenario_timestamp_ms);
  const clusters = [], decisions = [];
  for (const item of enriched) {
    let merged = false;
    for (let clusterIndex = clusters.length - 1; clusterIndex >= 0; clusterIndex -= 1) {
      const cluster = clusters[clusterIndex], previous = cluster.at(-1);
      if (previous.candidate.player.entity_id !== item.candidate.player.entity_id
        || previous.candidate.prediction.category !== item.candidate.prediction.category) continue;
      if (item.candidate.scenario_timestamp_ms - previous.candidate.scenario_timestamp_ms > config.maximumGapMs) break;
      const decision = mergeDecision(previous, item, config);
      decisions.push({ previous_candidate_id: previous.candidate.candidate_id, candidate_id: item.candidate.candidate_id, ...decision });
      if (decision.merge) { cluster.push(item); merged = true; break; }
    }
    if (!merged) clusters.push([item]);
  }
  const events = clusters.map((items, index) => consolidatedEvent(candidateSet, scenario, items, index, config));
  events.sort((a, b) => GRADE_ORDER[b.evidence.grade] - GRADE_ORDER[a.evidence.grade]
    || a.representative_timestamp_ms - b.representative_timestamp_ms);
  return {
    schema_version: 'replay.consolidated-tactical-event-set.v1',
    scenario_id: scenario.scenario_id,
    configuration: config,
    ranking_rubric: {
      dimensions: ['observation completeness', 'tracking continuity', 'ball observation quality when required', 'calibration reliability', 'temporal consistency', 'geometric evidence completeness'],
      weighting: 'All dimensions have equal weight; no learned or tactical-importance weights are used.',
      thresholds: { strong: '6/6', medium: '4–5/6', limited: '2–3/6', insufficient: '0–1/6 or hard continuity/camera-cut failure' },
    },
    summary: {
      original_candidate_count: candidateSet.candidates.length,
      consolidated_event_count: events.length,
      redundant_candidate_count: candidateSet.candidates.length - events.length,
      merged_event_count: events.filter(event => event.provenance.original_candidate_count > 1).length,
      evidence_grades: Object.fromEntries(Object.keys(GRADE_ORDER).map(grade => [grade, events.filter(event => event.evidence.grade === grade).length])),
    },
    events,
    consolidation_audit: decisions,
  };
}

export function selectBalancedReviewSample(consolidatedSet, { size = 15 } = {}) {
  const selected = [], selectedIds = new Set();
  const add = event => { if (event && !selectedIds.has(event.event_id) && selected.length < size) { selected.push(event); selectedIds.add(event.event_id); } };
  const addDistinctCategories = (events, limit) => {
    const categories = new Set();
    for (const event of events) {
      if (categories.has(event.category)) continue;
      add(event); categories.add(event.category);
      if (categories.size >= limit || selected.length >= size) break;
    }
  };
  const events = consolidatedSet.events;
  events.filter(event => event.provenance.original_candidate_count > 1).slice(0, 3).forEach(add);
  addDistinctCategories(events.filter(event => BALL_DEPENDENT.has(event.category)), 5);
  events.filter(event => ['LIMITED_GEOMETRIC_EVIDENCE', 'INSUFFICIENT_EVIDENCE'].includes(event.evidence.grade)).slice(0, 4).forEach(add);
  addDistinctCategories(events.filter(event => /MOVEMENT|RUN|POSITIONING/.test(event.category)), 4);
  events.filter(event => event.category === 'DEFENSIVE_PROXIMITY_PATTERN').slice(0, 3).forEach(add);
  events.filter(event => event.evidence.grade === 'STRONG_GEOMETRIC_EVIDENCE').slice(0, 2).forEach(add);
  events.forEach(add);
  return {
    schema_version: 'replay.consolidated-event-review-sample.v1',
    scenario_id: consolidatedSet.scenario_id,
    selection_method: 'Deterministic stratified sample covering merged, ball-dependent, movement, strong, and limited/insufficient evidence events.',
    requested_size: size,
    selected_size: selected.length,
    independently_reviewed_count: 0,
    events: selected.map(event => ({
      event_id: event.event_id,
      category: event.category,
      focal_player_id: event.focal_player.entity_id,
      start_timestamp_ms: event.start_timestamp_ms,
      representative_timestamp_ms: event.representative_timestamp_ms,
      end_timestamp_ms: event.end_timestamp_ms,
      evidence_grade: event.evidence.grade,
      original_candidate_ids: event.provenance.original_candidate_ids,
      review: {
        reviewer: null,
        reviewed_at: null,
        geometric_event_occurred: null,
        tactical_relevance: null,
        sufficient_evidence: null,
        category_correct: null,
        corrected_category: null,
        coach_interpretation: null,
      },
    })),
    claim_boundary: 'This is a review queue, not a labeled evaluation set. Metrics remain unavailable until genuine independent decisions are recorded.',
  };
}

export function reviewConsolidatedEvent(event, {
  reviewer, geometricEventOccurred, tacticalRelevance, sufficientEvidence,
  categoryCorrect, correctedCategory = null, coachInterpretation = '', reviewedAt,
} = {}) {
  if (!String(reviewer || '').trim()) throw new Error('Reviewer identity is required.');
  if (![true, false, 'UNCERTAIN'].includes(geometricEventOccurred)) throw new Error('Geometric occurrence judgment is required.');
  if (!['RELEVANT', 'NOT_RELEVANT', 'UNCERTAIN'].includes(tacticalRelevance)) throw new Error('Tactical relevance judgment is required.');
  if (![true, false, 'UNCERTAIN'].includes(sufficientEvidence)) throw new Error('Evidence sufficiency judgment is required.');
  if (![true, false, 'UNCERTAIN'].includes(categoryCorrect)) throw new Error('Category correctness judgment is required.');
  if (categoryCorrect === false && !String(correctedCategory || '').trim()) throw new Error('A corrected category is required.');
  return {
    schema_version: 'replay.consolidated-tactical-event-review.v1',
    event_id: event.event_id,
    scenario_id: event.scenario_id,
    prediction_snapshot: {
      category: event.category,
      evidence_grade: event.evidence.grade,
      original_candidate_ids: [...event.provenance.original_candidate_ids],
    },
    coach_review: {
      reviewer: String(reviewer).trim(),
      reviewed_at: reviewedAt || new Date().toISOString(),
      geometric_event_occurred: geometricEventOccurred,
      tactical_relevance: tacticalRelevance,
      sufficient_evidence: sufficientEvidence,
      category_correct: categoryCorrect,
      corrected_category: categoryCorrect === false ? String(correctedCategory).trim() : null,
      coach_interpretation: String(coachInterpretation || '').trim() || null,
      judgments_are_separate: true,
    },
    training_eligible: geometricEventOccurred === true && sufficientEvidence === true,
    claim_boundary: 'Coach judgments remain separate from automatic detection and evidence ranking.',
  };
}

export const evidenceGradeOrder = grade => GRADE_ORDER[grade] || 0;
