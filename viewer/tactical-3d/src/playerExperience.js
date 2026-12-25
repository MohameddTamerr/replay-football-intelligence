export const DEFAULT_EYE_HEIGHT_M = 1.72;
export const MIN_EYE_HEIGHT_M = 1.45;
export const MAX_EYE_HEIGHT_M = 2.05;
export const MAX_PITCH_RAD = Math.PI * 0.44;
export const GAZE_MODES = Object.freeze({
  ORIGINAL: 'original',
  FREE: 'free',
  ASSISTED: 'assisted',
  HEADING: 'heading',
});
export const DEFAULT_GAZE_CONFIG = Object.freeze({
  assistedAngularSpeedRadS: Math.PI * 32 / 180,
  headingAngularSpeedRadS: Math.PI * 24 / 180,
  deadZoneRad: Math.PI * 5 / 180,
  targetHysteresisMs: 650,
  manualOverrideMs: 4000,
  maximumValidSpeedMps: 10,
  minimumHeadingSpeedMps: .65,
  nearbyRadiusM: 28,
});

export function clamp(value, minimum, maximum) {
  return Math.min(maximum, Math.max(minimum, value));
}

export function initialHeadingFromVelocity(sample) {
  const vx = Number(sample?.velocity_x_mps);
  const vy = Number(sample?.velocity_y_mps);
  if (!Number.isFinite(vx) || !Number.isFinite(vy) || Math.hypot(vx, vy) < 0.1) return 0;
  // World mapping is (pitch x, height, -pitch y). Yaw zero looks down world -Z.
  return Math.atan2(vx, vy);
}

export function normalizeAngle(angle) {
  let normalized = (Number(angle) + Math.PI) % (Math.PI * 2);
  if (normalized < 0) normalized += Math.PI * 2;
  return normalized - Math.PI;
}

export function shortestAngleDelta(from, to) {
  return normalizeAngle(Number(to) - Number(from));
}

export function advanceGazeAngle(current, target, deltaSeconds, maximumSpeedRadS, deadZoneRad = 0) {
  if (![current, target, deltaSeconds, maximumSpeedRadS].every(Number.isFinite)) return Number(current) || 0;
  const delta = shortestAngleDelta(current, target);
  if (Math.abs(delta) <= Math.max(0, deadZoneRad)) return normalizeAngle(current);
  const maximumStep = Math.max(0, deltaSeconds) * Math.max(0, maximumSpeedRadS);
  return normalizeAngle(current + Math.sign(delta) * Math.min(Math.abs(delta), maximumStep));
}

export function supportedBallWeight(ball) {
  if (!ball || !Number.isFinite(ball.x_m) || !Number.isFinite(ball.y_m)) return 0;
  const state = String(ball.reliability_state || ball.observation_state || 'UNKNOWN').toUpperCase();
  if (state === 'OBSERVED') return 1;
  if (state === 'INFERRED' || state === 'INTERPOLATED_FROM_OBSERVED') return .28;
  return 0;
}

function directionFrom(focal, target) {
  const dx = Number(target.x_m) - Number(focal.x_m);
  const dy = Number(target.y_m) - Number(focal.y_m);
  const distance = Math.hypot(dx, dy);
  if (!Number.isFinite(distance) || distance < .75) return null;
  return { x: dx / distance, y: dy / distance, distance };
}

export function assistedLookSuggestion(focal, ball, nearbyEntities = [], config = DEFAULT_GAZE_CONFIG) {
  if (!focal) return null;
  const ballWeight = supportedBallWeight(ball);
  const ballDirection = ballWeight ? directionFrom(focal, ball) : null;
  const nearby = nearbyEntities
    .filter(item => item.entity_id !== focal.entity_id)
    .map(item => ({ item, direction: directionFrom(focal, item) }))
    .filter(value => value.direction && value.direction.distance <= config.nearbyRadiusM)
    .sort((a, b) => a.direction.distance - b.direction.distance)
    .slice(0, 6);
  let x = 0;
  let y = 0;
  let totalWeight = 0;
  if (ballDirection) {
    x += ballDirection.x * ballWeight;
    y += ballDirection.y * ballWeight;
    totalWeight += ballWeight;
  }
  nearby.forEach(({ direction }) => {
    const weight = .1 * (1 - direction.distance / config.nearbyRadiusM);
    x += direction.x * weight;
    y += direction.y * weight;
    totalWeight += weight;
  });
  if (totalWeight <= 0 || Math.hypot(x, y) < .02) return null;
  const ballState = String(ball?.reliability_state || ball?.observation_state || 'UNKNOWN').toUpperCase();
  return {
    yaw: Math.atan2(x, y),
    pitch: ballDirection && ballWeight >= 1 ? -.08 : -.035,
    source: ballDirection ? (ballWeight >= 1 ? 'observed_ball_context' : 'inferred_ball_reduced_weight') : 'nearby_player_context',
    ballState,
    ballWeight,
    nearbyCount: nearby.length,
  };
}

export function approximateHeadingSuggestion(sample, ball, previousYaw, config = DEFAULT_GAZE_CONFIG) {
  if (!sample) return null;
  const vx = Number(sample.velocity_x_mps);
  const vy = Number(sample.velocity_y_mps);
  const speed = Math.hypot(vx, vy);
  if (Number.isFinite(speed) && speed >= config.minimumHeadingSpeedMps && speed <= config.maximumValidSpeedMps) {
    const yaw = Math.atan2(vx, vy);
    const projectedX = sample.x_m + Math.sin(yaw) * 8;
    const projectedY = sample.y_m + Math.cos(yaw) * 8;
    if (Math.abs(projectedX) <= 52.5 && Math.abs(projectedY) <= 34) {
      return { yaw, pitch: -.035, source: 'valid_velocity_heading', speed };
    }
  }
  const ballWeight = supportedBallWeight(ball);
  const ballDirection = ballWeight === 1 ? directionFrom(sample, ball) : null;
  if (ballDirection) {
    return { yaw: Math.atan2(ballDirection.x, ballDirection.y), pitch: -.035, source: 'observed_play_context', speed: Number.isFinite(speed) ? speed : null };
  }
  return Number.isFinite(previousYaw)
    ? { yaw: normalizeAngle(previousYaw), pitch: -.035, source: 'stable_previous_heading', speed: Number.isFinite(speed) ? speed : null }
    : null;
}

export function automaticGazeAllowed(gazeMode, nowMs, manualOverrideUntilMs) {
  return gazeMode !== GAZE_MODES.FREE && Number(nowMs) >= Number(manualOverrideUntilMs || 0);
}

export function approximateInitialHeading(sample, ball = null) {
  if (!sample) return 0;
  const ballSupported = ball
    && Number.isFinite(ball.x_m) && Number.isFinite(ball.y_m)
    && !['UNKNOWN', 'MISSING', 'REJECTED_FALSE_POSITIVE'].includes(
      String(ball.reliability_state || ball.observation_state || '').toUpperCase(),
    );
  if (ballSupported) {
    const dx = ball.x_m - sample.x_m;
    const dy = ball.y_m - sample.y_m;
    if (Math.hypot(dx, dy) > 1) return Math.atan2(dx, dy);
  }
  const velocityHeading = initialHeadingFromVelocity(sample);
  const speed = Math.hypot(Number(sample.velocity_x_mps) || 0, Number(sample.velocity_y_mps) || 0);
  if (speed >= 0.1) {
    const projectedX = sample.x_m + Math.sin(velocityHeading) * 12;
    const projectedY = sample.y_m + Math.cos(velocityHeading) * 12;
    if (Math.abs(projectedX) <= 52.5 && Math.abs(projectedY) <= 34) return velocityHeading;
  }
  // Explicitly approximate fallback toward the pitch centre.
  const centreHeading = Math.atan2(-sample.x_m, -sample.y_m);
  return Math.abs(centreHeading) < Number.EPSILON ? 0 : centreHeading;
}

export function firstPersonPose(sample, eyeHeight, yaw, pitch) {
  if (!sample || !Number.isFinite(sample.x_m) || !Number.isFinite(sample.y_m)) return null;
  const height = clamp(Number(eyeHeight), MIN_EYE_HEIGHT_M, MAX_EYE_HEIGHT_M);
  const safePitch = clamp(Number(pitch) || 0, -MAX_PITCH_RAD, MAX_PITCH_RAD);
  const safeYaw = Number(yaw) || 0;
  const cosPitch = Math.cos(safePitch);
  return {
    position: [sample.x_m, height, -sample.y_m],
    direction: [
      Math.sin(safeYaw) * cosPitch,
      Math.sin(safePitch),
      -Math.cos(safeYaw) * cosPitch,
    ],
    eyeHeight: height,
    yaw: safeYaw,
    pitch: safePitch,
  };
}

export function crossedDecisionTimestamp(previousMs, currentMs, targetMs) {
  return Number.isFinite(targetMs) && previousMs < targetMs && currentMs >= targetMs;
}

export function recommendedFocalPlayer(scenario, targetMs) {
  if (!scenario?.frames?.length) return null;
  const frame = scenario.frames.reduce((best, candidate) =>
    Math.abs(candidate.scenario_time_ms - targetMs) < Math.abs(best.scenario_time_ms - targetMs) ? candidate : best,
  scenario.frames[0]);
  const start = Math.max(0, frame.frame_id - 25);
  const end = Math.min(scenario.frames.length, frame.frame_id + 26);
  const window = scenario.frames.slice(start, end);
  const entities = new Map(scenario.entities.map(entity => [entity.entity_id, entity]));
  const ranked = frame.entities.map(sample => {
    const entity = entities.get(sample.entity_id);
    if (!entity || entity.role === 'referee' || entity.team_id === 'UNKNOWN') return null;
    const localCoverage = window.filter(item => item.entities.some(value => value.entity_id === sample.entity_id)).length / window.length;
    const globalCoverage = scenario.frames.filter(item => item.entities.some(value => value.entity_id === sample.entity_id)).length / scenario.frames.length;
    const nearby = frame.entities.filter(value => value.entity_id !== sample.entity_id && Math.hypot(value.x_m - sample.x_m, value.y_m - sample.y_m) <= 25).length;
    const boundaryMargin = Math.min(52.5 - Math.abs(sample.x_m), 34 - Math.abs(sample.y_m));
    const score = 4 * localCoverage + 2 * globalCoverage + .12 * nearby + Math.min(10, Math.max(0, boundaryMargin)) / 10;
    return { entityId: sample.entity_id, frameId: frame.frame_id, scenarioTimeMs: frame.scenario_time_ms, score, localCoverage, globalCoverage, nearby, boundaryMargin };
  }).filter(Boolean).sort((a, b) => b.score - a.score);
  return ranked[0] || null;
}

export function scenarioQuality({
  scenario, frame, focalEntityId, focalSample, coverageRatio = 0,
  anomalyCount = 0, nearbyAvailable = 0,
}) {
  const ballState = frame?.ball
    ? (frame.ball.reliability_state || frame.ball.observation_state || 'unknown').toUpperCase()
    : (frame?.ball_reliability_state || 'MISSING').toUpperCase();
  const warnings = [];
  if (!focalEntityId) warnings.push({ code: 'NO_FOCAL_PLAYER', severity: 'BLOCKING', message: 'Select a reconstructed tracker identity.' });
  if (!focalSample) warnings.push({ code: 'FOCAL_SAMPLE_MISSING', severity: 'BLOCKING', message: 'Focal tracker is missing at this timestamp; no first-person position is fabricated.' });
  if (coverageRatio < 0.9) warnings.push({ code: 'FOCAL_IDENTITY_INCOMPLETE', severity: 'WARNING', message: `Focal tracker coverage is ${(coverageRatio * 100).toFixed(1)}%.` });
  if (anomalyCount > 0) warnings.push({ code: 'KNOWN_TRACK_ANOMALY', severity: 'WARNING', message: `${anomalyCount} known movement/identity anomaly record(s) involve this tracker.` });
  if (['UNKNOWN', 'MISSING', 'REJECTED_FALSE_POSITIVE'].includes(ballState)) warnings.push({ code: 'BALL_UNAVAILABLE', severity: 'WARNING', message: `Ball state is ${ballState}; no invented ball is shown.` });
  if (ballState === 'INFERRED') warnings.push({ code: 'BALL_INFERRED', severity: 'WARNING', message: 'Ball location is temporally inferred, not directly observed.' });
  if (!frame?.calibration_status || frame.calibration_status !== 'homography_present') warnings.push({ code: 'CALIBRATION_UNVERIFIED', severity: 'WARNING', message: 'Camera calibration is missing or independently unverified.' });
  else warnings.push({ code: 'CALIBRATION_NOT_GROUND_TRUTH', severity: 'NOTICE', message: 'Homography is present but has no independent spatial ground truth.' });
  if (nearbyAvailable < 2) warnings.push({ code: 'LOW_NEARBY_AVAILABILITY', severity: 'WARNING', message: `Only ${nearbyAvailable} nearby reconstructed player(s) are available.` });
  if (scenario?.data_kind?.includes('experimental')) warnings.push({ code: 'EXPERIMENTAL_RECONSTRUCTION', severity: 'NOTICE', message: 'Experimental reconstruction — not training-grade spatial ground truth.' });
  return { ballState, warnings, trainingGrade: false };
}

export function decisionRecord({
  scenario, frame, focalEntityId, action, responseTimeMs, quality, recordedAt,
}) {
  if (!action || !['PASS_TARGET', 'PITCH_DIRECTION'].includes(action.type)) throw new Error('Unsupported decision action');
  return {
    schema_version: 'replay.player-experience-decision.v1',
    scenario_id: scenario.scenario_id,
    scenario_data_kind: scenario.data_kind,
    focal_tracker_identity: focalEntityId,
    scenario_timestamp_ms: frame.scenario_time_ms,
    source_timestamp_ms: frame.source_timestamp_ms,
    source_frame_id: frame.frame_id,
    action,
    response_time_ms: Math.max(0, Math.round(responseTimeMs)),
    ball_state: quality.ballState,
    reconstruction_warnings: quality.warnings.map(item => item.code),
    correctness: null,
    correctness_reason: 'No automatic tactical scoring is implemented.',
    recorded_at: recordedAt || new Date().toISOString(),
  };
}
