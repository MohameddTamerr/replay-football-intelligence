const HALF_LENGTH_M = 52.5;
const HALF_WIDTH_M = 34;

export const CONTRIBUTION_CATEGORIES = Object.freeze([
  'POSITIVE_CONTRIBUTION',
  'NEGATIVE_CONTRIBUTION',
  'NEUTRAL_ACTION',
  'LOW_INVOLVEMENT',
  'MISSED_TACTICAL_OPPORTUNITY',
]);

export const TACTICAL_EVENT_CATEGORIES = Object.freeze([
  'SUCCESSFUL_CONTRIBUTION',
  'UNSUCCESSFUL_CONTRIBUTION',
  'SUPPORTING_MOVEMENT',
  'DEFENSIVE_POSITIONING',
  'OFF_BALL_CONTRIBUTION',
  'MISSED_POTENTIAL_OPPORTUNITY',
  'LOW_INVOLVEMENT',
  'NEUTRAL_ACTION',
  'INSUFFICIENT_EVIDENCE',
]);

export const CONTRIBUTION_LABELS = Object.freeze(['POSITIVE', 'NEGATIVE', 'NEUTRAL', 'UNCERTAIN']);
export const REVIEW_STATUSES = Object.freeze(['DRAFT', 'IN_REVIEW', 'VALIDATED', 'REJECTED', 'NEEDS_MORE_EVIDENCE']);

export const ORIENTATION_INPUT_SOURCES = Object.freeze([
  'DESKTOP_MOUSE',
  'OPENXR_HEADSET_FUTURE',
  'MR_SPATIAL_ANCHOR_FUTURE',
]);

function finitePosition(sample) {
  return sample && Number.isFinite(sample.x_m) && Number.isFinite(sample.y_m);
}

function stateOf(sample) {
  return String(sample?.observation_state || 'missing').toLowerCase();
}

function cellIndex(x, y, columns, rows) {
  if (!Number.isFinite(x) || !Number.isFinite(y) || Math.abs(x) > HALF_LENGTH_M || Math.abs(y) > HALF_WIDTH_M) return null;
  const column = Math.min(columns - 1, Math.max(0, Math.floor((x + HALF_LENGTH_M) / (HALF_LENGTH_M * 2) * columns)));
  const row = Math.min(rows - 1, Math.max(0, Math.floor((y + HALF_WIDTH_M) / (HALF_WIDTH_M * 2) * rows)));
  return row * columns + column;
}

function observedBall(ball) {
  return finitePosition(ball)
    && String(ball.reliability_state || ball.observation_state || '').toUpperCase() === 'OBSERVED';
}

export function buildPlayerAnalysis(scenario, entityId, { columns = 21, rows = 14, ballProximityM = 10 } = {}) {
  const cellCount = columns * rows;
  const occupancyObserved = Array(cellCount).fill(0);
  const occupancyInferred = Array(cellCount).fill(0);
  const movementObservedM = Array(cellCount).fill(0);
  const movementInferredM = Array(cellCount).fill(0);
  const ballProximityObserved = Array(cellCount).fill(0);
  const trajectory = [];
  let observedSamples = 0;
  let inferredSamples = 0;
  let observedBallPairSamples = 0;
  let proximitySamples = 0;
  let analyzedDurationMs = 0;
  let previous = null;
  const nominalStepMs = 1000 / Number(scenario.nominal_fps || 25);

  scenario.frames.forEach(frame => {
    const sample = frame.entities?.find(entity => entity.entity_id === entityId);
    if (!finitePosition(sample)) {
      previous = null;
      return;
    }
    const state = stateOf(sample);
    if (!['observed', 'inferred'].includes(state)) {
      previous = null;
      return;
    }
    const index = cellIndex(sample.x_m, sample.y_m, columns, rows);
    if (index == null) {
      previous = null;
      return;
    }
    if (state === 'observed') {
      occupancyObserved[index] += 1;
      observedSamples += 1;
    } else {
      occupancyInferred[index] += 1;
      inferredSamples += 1;
    }
    const point = {
      frame_id: frame.frame_id,
      scenario_time_ms: frame.scenario_time_ms,
      source_timestamp_ms: frame.source_timestamp_ms,
      x_m: sample.x_m,
      y_m: sample.y_m,
      speed_mps: Number.isFinite(sample.speed_mps) ? sample.speed_mps : null,
      observation_state: state,
      gap_from_previous: !previous,
    };
    if (previous) {
      const deltaMs = frame.scenario_time_ms - previous.scenario_time_ms;
      const consecutive = deltaMs > 0 && deltaMs <= nominalStepMs * 1.5;
      if (consecutive) {
        const distance = Math.hypot(sample.x_m - previous.x_m, sample.y_m - previous.y_m);
        const destination = state === 'observed' && previous.observation_state === 'observed'
          ? movementObservedM : movementInferredM;
        destination[index] += distance;
        analyzedDurationMs += deltaMs;
        point.gap_from_previous = false;
      }
    }
    if (state === 'observed' && observedBall(frame.ball)) {
      observedBallPairSamples += 1;
      if (Math.hypot(sample.x_m - frame.ball.x_m, sample.y_m - frame.ball.y_m) <= ballProximityM) {
        ballProximityObserved[index] += 1;
        proximitySamples += 1;
      }
    }
    trajectory.push(point);
    previous = point;
  });

  const supportedSamples = observedSamples + inferredSamples;
  const observedDistanceM = movementObservedM.reduce((sum, value) => sum + value, 0);
  const inferredSupportedDistanceM = movementInferredM.reduce((sum, value) => sum + value, 0);
  return {
    schema_version: 'replay.player-analysis-window.v1',
    scenario_id: scenario.scenario_id,
    entity_id: entityId,
    identity_kind: scenario.entities?.find(entity => entity.entity_id === entityId)?.identity_kind || 'tracker_identity',
    period: {
      label: `${(scenario.duration_ms / 1000).toFixed(2)}-second reconstructed clip`,
      scenario_start_ms: 0,
      scenario_end_ms: scenario.duration_ms,
      analyzed_duration_ms: analyzedDurationMs,
      full_match: false,
    },
    grid: { columns, rows, pitch_length_m: 105, pitch_width_m: 68 },
    coverage: {
      total_frames: scenario.frames.length,
      observed_samples: observedSamples,
      inferred_samples: inferredSamples,
      missing_samples: scenario.frames.length - supportedSamples,
      observed_fraction: scenario.frames.length ? observedSamples / scenario.frames.length : 0,
      supported_fraction: scenario.frames.length ? supportedSamples / scenario.frames.length : 0,
    },
    occupancy: { observed: occupancyObserved, inferred: occupancyInferred },
    movement_intensity_m: { observed: movementObservedM, inferred_supported: movementInferredM },
    observed_ball_proximity: {
      threshold_m: ballProximityM,
      eligible_observed_pair_samples: observedBallPairSamples,
      proximity_samples: proximitySamples,
      cells: ballProximityObserved,
      interpretation: 'Spatial proximity only; not verified possession or an on-ball action.',
    },
    involvement_measures: {
      observed_distance_m: observedDistanceM,
      inferred_supported_distance_m: inferredSupportedDistanceM,
      observed_occupied_cells: occupancyObserved.filter(value => value > 0).length,
      inferred_supported_occupied_cells: occupancyInferred.filter(value => value > 0).length,
      observed_ball_pair_samples: observedBallPairSamples,
      observed_ball_proximity_samples: proximitySamples,
      unavailable_measures: [
        'verified_possession',
        'verified_pass_availability',
        'supporting_run_classification',
        'defensive_action_classification',
      ],
      interpretation: 'Descriptive geometry only. Missing samples are excluded and low movement is not a performance judgment.',
    },
    trajectory,
  };
}

function frameNearest(scenario, scenarioTimeMs) {
  return scenario.frames.reduce((best, frame) => (
    !best || Math.abs(frame.scenario_time_ms - scenarioTimeMs) < Math.abs(best.scenario_time_ms - scenarioTimeMs)
      ? frame : best
  ), null);
}

function entitySummary(entity, sample, distanceM = null) {
  if (!entity || !sample) return null;
  return {
    entity_id: entity.entity_id,
    identity_kind: entity.identity_kind || 'tracker_identity',
    team_id: entity.team_id || 'UNKNOWN',
    role: entity.role || 'unknown',
    observation_state: stateOf(sample),
    x_m: sample.x_m,
    y_m: sample.y_m,
    distance_m: distanceM,
  };
}

export function buildContributionEvidence(scenario, entityId, scenarioTimeMs, { nearbyRadiusM = 20 } = {}) {
  const frame = frameNearest(scenario, scenarioTimeMs);
  const identity = scenario.entities?.find(entity => entity.entity_id === entityId) || null;
  const sample = frame?.entities?.find(entity => entity.entity_id === entityId) || null;
  const focalSupported = finitePosition(sample) && ['observed', 'inferred'].includes(stateOf(sample));
  const nearbyTeammates = [];
  const nearbyOpponents = [];
  if (focalSupported) {
    for (const other of frame.entities || []) {
      if (other.entity_id === entityId || !finitePosition(other)) continue;
      const otherIdentity = scenario.entities?.find(entity => entity.entity_id === other.entity_id);
      if (!otherIdentity || otherIdentity.role === 'referee') continue;
      const distanceM = Math.hypot(other.x_m - sample.x_m, other.y_m - sample.y_m);
      if (distanceM > nearbyRadiusM) continue;
      const summary = entitySummary(otherIdentity, other, distanceM);
      if (otherIdentity.team_id === identity?.team_id && identity?.team_id !== 'UNKNOWN') nearbyTeammates.push(summary);
      else nearbyOpponents.push(summary);
    }
  }
  nearbyTeammates.sort((a, b) => a.distance_m - b.distance_m);
  nearbyOpponents.sort((a, b) => a.distance_m - b.distance_m);
  const ballState = observedBall(frame?.ball)
    ? 'OBSERVED'
    : finitePosition(frame?.ball) && stateOf(frame.ball) === 'inferred' ? 'INFERRED' : 'UNKNOWN';
  const calibrationSupported = String(frame?.calibration_status || '').toLowerCase().includes('homography');
  const identityAmbiguous = !identity || String(identity.identity_kind || '').includes('tracker_identity');
  const evidenceGrade = !focalSupported || !calibrationSupported
    ? 'INSUFFICIENT'
    : stateOf(sample) === 'observed' && ballState === 'OBSERVED' ? 'MEDIUM' : 'LIMITED';
  const player = entitySummary(identity, sample);
  if (player) {
    player.source_frame_id = sample.source_frame_id ?? frame.frame_id;
    player.image_bbox = sample.image_bbox || null;
    player.projection_status = sample.projection_status || null;
  }
  return {
    schema_version: 'replay.contribution-evidence.v1',
    scenario_id: scenario.scenario_id,
    requested_scenario_timestamp_ms: Math.round(scenarioTimeMs),
    matched_scenario_timestamp_ms: frame?.scenario_time_ms ?? null,
    source_timestamp_ms: frame?.source_timestamp_ms ?? null,
    source_frame_id: frame?.frame_id ?? null,
    player,
    ball: {
      state: ballState,
      x_m: finitePosition(frame?.ball) ? frame.ball.x_m : null,
      y_m: finitePosition(frame?.ball) ? frame.ball.y_m : null,
      distance_to_player_m: focalSupported && finitePosition(frame?.ball)
        ? Math.hypot(frame.ball.x_m - sample.x_m, frame.ball.y_m - sample.y_m) : null,
      interpretation: 'Geometric proximity only; not possession or an on-ball action.',
    },
    nearby_geometry: {
      radius_m: nearbyRadiusM,
      teammates: nearbyTeammates,
      opponents: nearbyOpponents,
      nearest_opponent_distance_m: nearbyOpponents[0]?.distance_m ?? null,
      interpretation: 'Nearby-player geometry is observed context, not proof of pass availability, pressure, marking, or tactical intent.',
    },
    evidence_quality: {
      grade: evidenceGrade,
      focal_player_state: focalSupported ? stateOf(sample).toUpperCase() : 'MISSING',
      ball_state: ballState,
      calibration_status: frame?.calibration_status || 'UNKNOWN',
      pitch_dimensions_status: scenario.pitch?.dimensions_status || 'UNKNOWN',
      identity_ambiguous: identityAmbiguous,
      limitations: [
        ...(identityAmbiguous ? ['TRACKER_IDENTITY_NOT_VERIFIED_ROSTER_IDENTITY'] : []),
        ...(!calibrationSupported ? ['CALIBRATION_UNVERIFIED_OR_UNAVAILABLE'] : []),
        ...(!focalSupported ? ['FOCAL_PLAYER_MISSING'] : []),
        ...(ballState !== 'OBSERVED' ? [`BALL_${ballState}`] : []),
      ],
    },
  };
}

function validateHypothesis(alternativeMovement) {
  if (!alternativeMovement) return null;
  const description = String(alternativeMovement.description || '').trim();
  if (!description) throw new Error('A hypothetical alternative requires a description');
  const x = Number(alternativeMovement.target_x_m);
  const y = Number(alternativeMovement.target_y_m);
  if ((Number.isFinite(x) && Math.abs(x) > HALF_LENGTH_M) || (Number.isFinite(y) && Math.abs(y) > HALF_WIDTH_M)) {
    throw new Error('Hypothetical target must remain on the pitch');
  }
  return {
    description,
    target_x_m: Number.isFinite(x) ? x : null,
    target_y_m: Number.isFinite(y) ? y : null,
    provenance: 'COACH_HYPOTHESIS_NOT_RECONSTRUCTED_GROUND_TRUTH',
  };
}

export function createContributionEvent({
  scenario, entityId, scenarioTimeMs, category, label, description, evidence,
  tacticalRole = null, coachInstruction = null, formation = null, matchPhase = null,
  coachNote = '', alternativeMovement = null, author = 'coach', recordedAt, sourceCandidateId = null, sourceEventId = null,
}) {
  if (!TACTICAL_EVENT_CATEGORIES.includes(category)) throw new Error('Unsupported tactical event category');
  if (!CONTRIBUTION_LABELS.includes(label)) throw new Error('Unsupported contribution label');
  if (category === 'INSUFFICIENT_EVIDENCE' && label !== 'UNCERTAIN') throw new Error('Insufficient evidence must use an uncertain label');
  if (!String(description || '').trim()) throw new Error('Event description is required');
  const timestamp = Math.max(0, Math.min(scenario.duration_ms, Math.round(scenarioTimeMs)));
  const capturedEvidence = evidence || buildContributionEvidence(scenario, entityId, timestamp);
  const createdAt = recordedAt || new Date().toISOString();
  return {
    schema_version: 'replay.player-contribution-event.v1',
    event_id: `${scenario.scenario_id}:${entityId}:${timestamp}:${createdAt}`,
    scenario_id: scenario.scenario_id,
    source_candidate_id: sourceCandidateId || null,
    source_consolidated_event_id: sourceEventId || null,
    scenario_timestamp_ms: timestamp,
    source_timestamp_ms: capturedEvidence.source_timestamp_ms,
    source_frame_id: capturedEvidence.source_frame_id,
    player: {
      entity_id: entityId,
      identity_kind: scenario.entities?.find(entity => entity.entity_id === entityId)?.identity_kind || 'tracker_identity',
      provenance: 'TRACKER_IDENTITY_NOT_VERIFIED_ROSTER_IDENTITY',
    },
    observed_evidence: capturedEvidence,
    tactical_interpretation: {
      category,
      label,
      description: String(description).trim(),
      alternative_movement: validateHypothesis(alternativeMovement),
      is_observation: false,
    },
    role_context: {
      tactical_role: tacticalRole || null,
      coach_instruction: coachInstruction || null,
      team_formation: formation || null,
      match_phase: matchPhase || null,
      completeness: [tacticalRole, coachInstruction, formation, matchPhase]
        .filter(value => value && !/^unknown$/i.test(String(value).trim())).length === 4 ? 'COMPLETE' : 'PARTIAL',
    },
    evidence_quality: capturedEvidence.evidence_quality,
    coach_assessment: {
      note: String(coachNote || '').trim() || null,
      author,
      automatic_score: null,
    },
    review: {
      status: 'DRAFT',
      validated_label: null,
      reviewer: null,
      reviewed_at: null,
      note: null,
    },
    training_eligible: false,
    recorded_at: createdAt,
    claim_boundary: 'Observed tracking evidence is separated from coach-authored tactical interpretation. No player rating is generated.',
  };
}

export function reviewContributionEvent(event, { status, reviewer, note = '', reviewedAt } = {}) {
  if (!REVIEW_STATUSES.includes(status) || status === 'DRAFT') throw new Error('Unsupported review decision');
  if (!String(reviewer || '').trim()) throw new Error('Coach reviewer is required');
  const validated = status === 'VALIDATED';
  if (validated && event.evidence_quality?.grade === 'INSUFFICIENT' && event.tactical_interpretation?.label !== 'UNCERTAIN') {
    throw new Error('Insufficient evidence cannot validate a directional contribution label');
  }
  return {
    ...event,
    review: {
      status,
      validated_label: validated ? event.tactical_interpretation.label : null,
      reviewer: String(reviewer).trim(),
      reviewed_at: reviewedAt || new Date().toISOString(),
      note: String(note || '').trim() || null,
    },
    training_eligible: validated || status === 'NEEDS_MORE_EVIDENCE',
  };
}

export function coachContributionTag({
  scenarioId, entityId, scenarioTimeMs, category, note, tacticalRole = null,
  coachInstruction = null, matchContext = null, evidence = [], author = 'coach', recordedAt,
}) {
  if (!CONTRIBUTION_CATEGORIES.includes(category)) throw new Error('Unsupported contribution category');
  if (!String(note || '').trim()) throw new Error('Coach-authored contribution tags require a note');
  return {
    schema_version: 'replay.coach-contribution-tag.v1',
    scenario_id: scenarioId,
    entity_id: entityId,
    identity_provenance: 'tracker_identity_not_verified_roster_identity',
    scenario_timestamp_ms: Math.round(scenarioTimeMs),
    category,
    note: String(note).trim(),
    context: { tactical_role: tacticalRole, coach_instruction: coachInstruction, match_context: matchContext },
    evidence,
    author,
    automatic_score: null,
    claim_boundary: 'Coach-authored interpretation; not an automatic contribution score.',
    recorded_at: recordedAt || new Date().toISOString(),
  };
}

export function trainingLaunchContext({ scenario, entityId, scenarioTimeMs, warnings = [] }) {
  return {
    schema_version: 'replay.training-launch-context.v1',
    scenario_id: scenario.scenario_id,
    scenario_data_kind: scenario.data_kind,
    focal_player_id: entityId,
    scenario_timestamp_ms: Math.max(0, Math.min(scenario.duration_ms, Math.round(scenarioTimeMs))),
    scanning_mode: 'free_training',
    orientation_input: 'DESKTOP_MOUSE',
    data_quality_warnings: warnings,
    engine_neutral: true,
  };
}
