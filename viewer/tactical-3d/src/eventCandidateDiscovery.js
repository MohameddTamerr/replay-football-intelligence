const OBSERVED = 'observed';

export const EVENT_CANDIDATE_CATEGORIES = Object.freeze([
  'POTENTIAL_BALL_RECEPTION',
  'POTENTIAL_BALL_TRANSFER',
  'POTENTIAL_BALL_PROGRESSION',
  'SUPPORTING_RUN_PATTERN',
  'POSITIONING_CHANGE_PATTERN',
  'DEFENSIVE_PROXIMITY_PATTERN',
  'OFF_BALL_MOVEMENT_PATTERN',
  'PASSING_WINDOW_HYPOTHESIS',
  'POTENTIAL_BALL_SEPARATION',
]);

export const CANDIDATE_REVIEW_STATUSES = Object.freeze([
  'PROPOSED', 'ACCEPTED', 'REJECTED', 'CORRECTED', 'NEEDS_MORE_EVIDENCE',
]);

const distance = (a, b) => a && b && [a.x_m, a.y_m, b.x_m, b.y_m].every(Number.isFinite)
  ? Math.hypot(a.x_m - b.x_m, a.y_m - b.y_m) : null;
const entityAt = (frame, entityId) => frame?.entities?.find(entity => entity.entity_id === entityId) || null;
const observed = sample => sample?.observation_state === OBSERVED
  && Number.isFinite(sample.x_m) && Number.isFinite(sample.y_m);
const sourceVideo = scenario => scenario?.source?.video || {};
const identity = (scenario, entityId) => scenario?.entities?.find(entity => entity.entity_id === entityId) || {};
const teamOf = (scenario, entityId) => identity(scenario, entityId).team_id
  || identity(scenario, entityId).team_label || 'UNKNOWN';
const rounded = value => Number.isFinite(value) ? Number(value.toFixed(3)) : null;

function candidateId(scenarioId, category, playerId, timestampMs) {
  return `${scenarioId}:${category}:${playerId || 'none'}:${Math.round(timestampMs)}`.replace(/[^a-zA-Z0-9:_-]/g, '_');
}

function frameReference(scenario, frame) {
  const video = sourceVideo(scenario);
  const fps = Number(video.fps || scenario.nominal_fps || 25);
  const sourceTimestampMs = Number.isFinite(frame.source_timestamp_ms)
    ? frame.source_timestamp_ms : Number(frame.scenario_time_ms || 0) + Number(scenario?.source?.source_start_timestamp_ms || 0);
  return {
    uri: video.uri || null,
    source_path: video.source_path || null,
    source_frame_id: Number.isFinite(frame.frame_id) ? frame.frame_id : Math.round(sourceTimestampMs / 1000 * fps),
    source_timestamp_ms: sourceTimestampMs,
    mapping: scenario?.source?.video?.scenario_to_video || 'source mapping unavailable',
  };
}

function evidenceGrade({ observedPlayer = true, observedBall = false, calibration = true, identityKnown = true, subjective = false }) {
  const limitations = [];
  if (!observedPlayer) limitations.push('FOCAL_PLAYER_NOT_DIRECTLY_OBSERVED');
  if (!observedBall) limitations.push('BALL_NOT_DIRECTLY_OBSERVED');
  if (!calibration) limitations.push('CALIBRATION_NOT_SUPPORTED');
  if (!identityKnown) limitations.push('IDENTITY_PROVENANCE_UNVERIFIED');
  if (subjective) limitations.push('TACTICAL_INTERPRETATION_REQUIRES_COACH');
  const grade = !observedPlayer || !calibration ? 'INSUFFICIENT'
    : subjective ? 'LIMITED'
      : observedBall ? 'MEDIUM' : 'LIMITED';
  return {
    grade,
    limitations,
    independent_ground_truth: false,
    claim_boundary: 'Geometric candidate only. It is not a verified football action, possession state, or player contribution.',
  };
}

function makeCandidate(scenario, frame, {
  entityId, category, patternLabel, observations, observedBall = false, subjective = false, limitations = [],
}) {
  const descriptor = identity(scenario, entityId);
  const identityKind = descriptor.identity_kind || 'tracker_identity';
  const calibration = frame.calibration_status === 'homography_present' || frame.calibration_status === 'valid';
  const quality = evidenceGrade({
    observedPlayer: observed(entityAt(frame, entityId)), observedBall, calibration,
    identityKnown: identityKind !== 'unknown', subjective,
  });
  quality.limitations = [...new Set([...quality.limitations, ...limitations])];
  return {
    schema_version: 'replay.tactical-event-candidate.v1',
    candidate_id: candidateId(scenario.scenario_id, category, entityId, frame.scenario_time_ms),
    scenario_id: scenario.scenario_id,
    scenario_timestamp_ms: frame.scenario_time_ms,
    source_frame_id: frame.frame_id,
    source_timestamp_ms: frame.source_timestamp_ms,
    player: {
      entity_id: entityId,
      identity_kind: identityKind,
      tracker_id: descriptor.tracker_id ?? descriptor.source_track_id ?? entityId,
      team_id: descriptor.team_id || descriptor.team_label || 'UNKNOWN',
      verified_physical_identity: false,
    },
    prediction: {
      category,
      pattern_label: patternLabel,
      tactical_polarity: 'UNASSESSED',
      automatic_score: null,
      is_verified_action: false,
      supporting_geometric_observations: observations,
    },
    evidence_quality: quality,
    source_video: frameReference(scenario, frame),
    review: { status: 'PROPOSED', coach_decision: null, reviewed_at: null },
  };
}

function nearestPlayers(scenario, frame, point, excludedId = null) {
  return (frame.entities || []).filter(sample => sample.entity_id !== excludedId && observed(sample))
    .map(sample => ({ sample, distance_m: distance(sample, point), team_id: teamOf(scenario, sample.entity_id) }))
    .filter(item => Number.isFinite(item.distance_m)).sort((a, b) => a.distance_m - b.distance_m);
}

function pushWithCooldown(collection, lastSeen, candidate, cooldownMs) {
  const key = `${candidate.prediction.category}:${candidate.player.entity_id}`;
  if (candidate.scenario_timestamp_ms - (lastSeen.get(key) ?? -Infinity) < cooldownMs) return false;
  lastSeen.set(key, candidate.scenario_timestamp_ms);
  collection.push(candidate);
  return true;
}

export function discoverTacticalEventCandidates(scenario, options = {}) {
  if (!scenario?.frames?.length) throw new Error('A scenario with timestamped frames is required.');
  const config = {
    sampleStride: 5, lookbackFrames: 10, cooldownMs: 1200,
    nearBallM: 3.2, farBallM: 6, pressureM: 3.2, movementM: 2.4,
    ...options,
  };
  const candidates = [], lastSeen = new Map();
  let suppressedByCooldown = 0, insufficientWindows = 0;
  for (let index = config.lookbackFrames; index < scenario.frames.length; index += config.sampleStride) {
    const frame = scenario.frames[index], prior = scenario.frames[index - config.lookbackFrames];
    const dt = (frame.scenario_time_ms - prior.scenario_time_ms) / 1000;
    if (!(dt > 0 && dt <= 2)) { insufficientWindows += 1; continue; }
    const ballNow = observed(frame.ball) ? frame.ball : null;
    const ballPrior = observed(prior.ball) ? prior.ball : null;

    for (const current of frame.entities || []) {
      if (!observed(current)) continue;
      const before = entityAt(prior, current.entity_id);
      if (!observed(before)) { insufficientWindows += 1; continue; }
      const moved = distance(before, current);
      const speed = moved / dt;
      const nowBallDistance = distance(current, ballNow);
      const priorBallDistance = distance(before, ballPrior);
      const descriptor = identity(scenario, current.entity_id);
      if (descriptor.role === 'referee') continue;

      if (ballNow && ballPrior && priorBallDistance > config.farBallM && nowBallDistance <= config.nearBallM) {
        const item = makeCandidate(scenario, frame, {
          entityId: current.entity_id, category: 'POTENTIAL_BALL_RECEPTION', observedBall: true,
          patternLabel: 'Observed ball-player distance crossed into a near-ball window.',
          observations: { prior_distance_to_ball_m: rounded(priorBallDistance), current_distance_to_ball_m: rounded(nowBallDistance), window_ms: Math.round(dt * 1000) },
          limitations: ['PROXIMITY_DOES_NOT_VERIFY_RECEPTION_OR_POSSESSION'],
        });
        if (!pushWithCooldown(candidates, lastSeen, item, config.cooldownMs)) suppressedByCooldown += 1;
      }
      if (ballNow && ballPrior && priorBallDistance <= config.nearBallM && nowBallDistance > config.farBallM) {
        const item = makeCandidate(scenario, frame, {
          entityId: current.entity_id, category: 'POTENTIAL_BALL_SEPARATION', observedBall: true,
          patternLabel: 'Observed ball-player distance moved out of a near-ball window.',
          observations: { prior_distance_to_ball_m: rounded(priorBallDistance), current_distance_to_ball_m: rounded(nowBallDistance), window_ms: Math.round(dt * 1000) },
          limitations: ['SEPARATION_DOES_NOT_VERIFY_A_BALL_LOSS_OR_INTENT'],
        });
        if (!pushWithCooldown(candidates, lastSeen, item, config.cooldownMs)) suppressedByCooldown += 1;
      }

      if (moved >= config.movementM && speed <= 12) {
        let category = 'POSITIONING_CHANGE_PATTERN';
        let label = 'Observed player displacement over a bounded time window.';
        const observations = { displacement_m: rounded(moved), mean_speed_mps: rounded(speed), window_ms: Math.round(dt * 1000) };
        if (ballNow && nowBallDistance > 8) {
          const towardBall = priorBallDistance - nowBallDistance;
          if (towardBall > 1.5 && speed >= 3) {
            category = 'SUPPORTING_RUN_PATTERN';
            label = 'Observed off-ball movement reduced distance to the observed ball.';
            observations.distance_closed_to_ball_m = rounded(towardBall);
          } else {
            category = 'OFF_BALL_MOVEMENT_PATTERN';
            label = 'Observed player movement occurred away from the immediate ball area.';
          }
        }
        const item = makeCandidate(scenario, frame, {
          entityId: current.entity_id, category, observedBall: Boolean(ballNow), patternLabel: label,
          observations, limitations: ['MOVEMENT_PURPOSE_AND_TACTICAL_VALUE_UNKNOWN'],
        });
        if (!pushWithCooldown(candidates, lastSeen, item, config.cooldownMs)) suppressedByCooldown += 1;
      }

      const otherPlayers = nearestPlayers(scenario, frame, current, current.entity_id);
      const opponent = otherPlayers.find(item => item.team_id !== 'UNKNOWN' && item.team_id !== teamOf(scenario, current.entity_id));
      if (opponent && opponent.distance_m <= config.pressureM && (!ballNow || nowBallDistance <= 12)) {
        const item = makeCandidate(scenario, frame, {
          entityId: current.entity_id, category: 'DEFENSIVE_PROXIMITY_PATTERN', observedBall: Boolean(ballNow),
          patternLabel: 'Opposing tracker entered a close spatial window.',
          observations: { nearest_opponent_id: opponent.sample.entity_id, opponent_distance_m: rounded(opponent.distance_m), distance_to_ball_m: rounded(nowBallDistance) },
          limitations: ['GEOMETRIC_PROXIMITY_DOES_NOT_VERIFY_DEFENSIVE_PRESSURE'],
        });
        if (!pushWithCooldown(candidates, lastSeen, item, config.cooldownMs)) suppressedByCooldown += 1;
      }

      if (ballNow && nowBallDistance <= 4) {
        const teammate = otherPlayers.find(item => item.team_id === teamOf(scenario, current.entity_id) && item.distance_m >= 7 && item.distance_m <= 25);
        if (teammate) {
          const teammateOpponents = nearestPlayers(scenario, frame, teammate.sample, teammate.sample.entity_id)
            .filter(item => item.team_id !== 'UNKNOWN' && item.team_id !== teammate.team_id);
          if ((teammateOpponents[0]?.distance_m ?? 0) >= 4.5) {
            const item = makeCandidate(scenario, frame, {
              entityId: current.entity_id, category: 'PASSING_WINDOW_HYPOTHESIS', observedBall: true, subjective: true,
              patternLabel: 'A teammate occupied a geometrically separated area while the focal tracker was near the observed ball.',
              observations: { teammate_id: teammate.sample.entity_id, teammate_distance_m: rounded(teammate.distance_m), teammate_nearest_opponent_m: rounded(teammateOpponents[0]?.distance_m), focal_distance_to_ball_m: rounded(nowBallDistance) },
              limitations: ['POSSIBLE_PASS_IS_NOT_A_MISSED_OPPORTUNITY', 'LINE_OF_SIGHT_ROLE_INTENT_AND_POSSESSION_UNVERIFIED'],
            });
            if (!pushWithCooldown(candidates, lastSeen, item, config.cooldownMs * 2)) suppressedByCooldown += 1;
          }
        }
      }
    }

    if (ballNow && ballPrior) {
      const ballMoved = distance(ballPrior, ballNow);
      const nearBefore = nearestPlayers(scenario, prior, ballPrior)[0];
      const nearNow = nearestPlayers(scenario, frame, ballNow)[0];
      if (ballMoved >= 4 && nearNow && nearBefore && nearNow.sample.entity_id !== nearBefore.sample.entity_id) {
        const item = makeCandidate(scenario, frame, {
          entityId: nearNow.sample.entity_id, category: 'POTENTIAL_BALL_TRANSFER', observedBall: true,
          patternLabel: 'Observed ball displacement coincided with a change in the nearest tracker.',
          observations: { ball_displacement_m: rounded(ballMoved), prior_nearest_player_id: nearBefore.sample.entity_id, current_nearest_player_id: nearNow.sample.entity_id, current_nearest_distance_m: rounded(nearNow.distance_m), window_ms: Math.round(dt * 1000) },
          limitations: ['NEAREST_TRACKER_CHANGE_DOES_NOT_VERIFY_A_PASS_OR_TRANSFER'],
        });
        if (!pushWithCooldown(candidates, lastSeen, item, config.cooldownMs)) suppressedByCooldown += 1;
      }
      if (ballMoved >= 6 && nearNow) {
        const item = makeCandidate(scenario, frame, {
          entityId: nearNow.sample.entity_id, category: 'POTENTIAL_BALL_PROGRESSION', observedBall: true,
          patternLabel: 'Observed ball moved materially along the calibrated pitch plane.',
          observations: { displacement_m: rounded(ballMoved), delta_x_m: rounded(ballNow.x_m - ballPrior.x_m), delta_y_m: rounded(ballNow.y_m - ballPrior.y_m), window_ms: Math.round(dt * 1000) },
          limitations: ['ATTACKING_DIRECTION_AND_POSSESSION_UNVERIFIED', 'DISPLACEMENT_IS_NOT_VERIFIED_PROGRESSIVE_PLAY'],
        });
        if (!pushWithCooldown(candidates, lastSeen, item, config.cooldownMs)) suppressedByCooldown += 1;
      }
    }
  }
  candidates.sort((a, b) => a.scenario_timestamp_ms - b.scenario_timestamp_ms || a.candidate_id.localeCompare(b.candidate_id));
  return {
    schema_version: 'replay.tactical-event-candidate-set.v1',
    scenario_id: scenario.scenario_id,
    generated_from: { data_kind: scenario.data_kind, duration_ms: scenario.duration_ms, frame_count: scenario.frames.length },
    policy: {
      possession_inference: 'DISABLED', automatic_player_rating: 'DISABLED', tactical_polarity: 'UNASSESSED',
      observed_samples_required: true, coach_review_required: true,
    },
    coach_interpretation_framework: {
      supported_labels: ['POSITIVE', 'NEGATIVE', 'NEUTRAL', 'LOW_INVOLVEMENT', 'MISSED_POTENTIAL_OPPORTUNITY', 'INSUFFICIENT_EVIDENCE'],
      automatic_assignment: 'DISABLED',
      required_context: ['tactical_role', 'coach_instruction', 'match_phase', 'available_teammates', 'opponents', 'tracking_completeness', 'ball_and_event_evidence'],
      inactivity_policy: 'Limited observed movement must not be labeled poor play or low involvement automatically.',
    },
    configuration: config,
    summary: {
      candidate_count: candidates.length,
      medium_evidence: candidates.filter(item => item.evidence_quality.grade === 'MEDIUM').length,
      limited_evidence: candidates.filter(item => item.evidence_quality.grade === 'LIMITED').length,
      insufficient_evidence: candidates.filter(item => item.evidence_quality.grade === 'INSUFFICIENT').length,
      suppressed_by_cooldown: suppressedByCooldown,
      insufficient_windows: insufficientWindows,
    },
    candidates,
  };
}

export function reviewTacticalEventCandidate(candidate, {
  status, reviewer, note = '', correctedCategory = null, tacticalInterpretation = null, reviewedAt,
} = {}) {
  if (!candidate || candidate.schema_version !== 'replay.tactical-event-candidate.v1') throw new Error('A tactical event candidate is required.');
  if (!CANDIDATE_REVIEW_STATUSES.includes(status) || status === 'PROPOSED') throw new Error('A valid coach review decision is required.');
  if (!String(reviewer || '').trim()) throw new Error('Reviewer identity is required.');
  if (status === 'CORRECTED' && !EVENT_CANDIDATE_CATEGORIES.includes(correctedCategory)) throw new Error('Corrected candidates require a valid corrected category.');
  return {
    schema_version: 'replay.tactical-event-candidate-review.v1',
    candidate_id: candidate.candidate_id,
    scenario_id: candidate.scenario_id,
    player_id: candidate.player.entity_id,
    scenario_timestamp_ms: candidate.scenario_timestamp_ms,
    prediction_snapshot: structuredClone(candidate.prediction),
    coach_review: {
      status,
      reviewer: String(reviewer).trim(),
      note: String(note || '').trim(),
      corrected_category: status === 'CORRECTED' ? correctedCategory : null,
      tactical_interpretation: tacticalInterpretation ? String(tacticalInterpretation).trim() : null,
      tactical_interpretation_is_observation: false,
      reviewed_at: reviewedAt || new Date().toISOString(),
    },
    training_eligible: status === 'ACCEPTED' || status === 'CORRECTED',
    claim_boundary: 'Coach decision stored separately from the automatic prediction. Acceptance does not create independent ground truth.',
  };
}

export function evaluateEventCandidates(candidateSet, references, { toleranceMs = 500 } = {}) {
  const candidates = candidateSet?.candidates || [];
  const labels = Array.isArray(references) ? references.filter(item => item?.independently_reviewed === true) : [];
  const unavailable = metric => ({ status: 'UNAVAILABLE', value: null, reason: 'No independently reviewed reference events were supplied.' });
  if (!labels.length) return {
    schema_version: 'replay.tactical-event-candidate-evaluation.v1',
    candidate_count: candidates.length, independently_reviewed_reference_count: 0,
    precision: unavailable('precision'), recall: unavailable('recall'), temporal_localization_ms: unavailable('temporal_localization_ms'),
    warning: 'Candidate volume and coverage are descriptive only; they are not accuracy metrics.',
  };
  const matchedCandidates = new Set(), matchedLabels = new Set(), errors = [];
  labels.forEach((label, labelIndex) => {
    let best = null;
    candidates.forEach((candidate, candidateIndex) => {
      if (matchedCandidates.has(candidateIndex)) return;
      const category = label.category;
      if (candidate.prediction.category !== category || candidate.player.entity_id !== label.player_id) return;
      const error = Math.abs(candidate.scenario_timestamp_ms - label.scenario_timestamp_ms);
      if (error <= toleranceMs && (!best || error < best.error)) best = { candidateIndex, error };
    });
    if (best) { matchedCandidates.add(best.candidateIndex); matchedLabels.add(labelIndex); errors.push(best.error); }
  });
  errors.sort((a, b) => a - b);
  const median = errors.length ? errors[Math.floor(errors.length / 2)] : null;
  return {
    schema_version: 'replay.tactical-event-candidate-evaluation.v1', candidate_count: candidates.length,
    independently_reviewed_reference_count: labels.length, temporal_tolerance_ms: toleranceMs,
    true_positive_matches: matchedCandidates.size,
    precision: { status: 'AVAILABLE', value: candidates.length ? matchedCandidates.size / candidates.length : null },
    recall: { status: 'AVAILABLE', value: labels.length ? matchedLabels.size / labels.length : null },
    temporal_localization_ms: { status: errors.length ? 'AVAILABLE' : 'UNAVAILABLE', median_absolute_error: median, matched_count: errors.length },
    warning: 'Metrics apply only to the supplied independently reviewed subset and must not be extrapolated to a match.',
  };
}
