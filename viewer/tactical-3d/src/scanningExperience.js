import { normalizeAngle, shortestAngleDelta } from './playerExperience.js';

export const SCANNING_MODES = Object.freeze({
  ORIGINAL: 'original_scanning',
  FREE_TRAINING: 'free_training',
});

export const HEAD_POSE_STATES = Object.freeze({
  OBSERVED: 'OBSERVED_HEAD_POSE',
  ESTIMATED: 'ESTIMATED_HEAD_POSE',
  COACH_AUTHORED: 'COACH_AUTHORED_ORIENTATION',
  USER_CONTROLLED: 'USER_CONTROLLED_VIEWING_DIRECTION',
  UNKNOWN: 'UNKNOWN',
});

export function historicalOrientationAt(orientationIndex, entityId, frameId) {
  const record = orientationIndex?.get?.(`${entityId}:${frameId}`) || null;
  if (!record || !Number.isFinite(record.head_yaw_rad) || !Number.isFinite(record.head_pitch_rad)) {
    return {
      available: false,
      state: HEAD_POSE_STATES.UNKNOWN,
      source: record?.provenance || 'no_historical_orientation_observation',
      confidence: Number(record?.confidence || 0),
    };
  }
  const provenance = String(record.provenance || '').toLowerCase();
  const state = provenance.includes('coach')
    ? HEAD_POSE_STATES.COACH_AUTHORED
    : provenance.includes('observed')
      ? HEAD_POSE_STATES.OBSERVED
      : HEAD_POSE_STATES.ESTIMATED;
  return {
    available: true,
    state,
    source: record.provenance,
    confidence: Number(record.confidence || 0),
    yaw: normalizeAngle(record.head_yaw_rad),
    pitch: Number(record.head_pitch_rad),
    roll: Number(record.head_roll_rad || 0),
  };
}

export function createScanningSession({ sessionId, scenarioId, focalPlayerId, startedAt }) {
  return {
    schema_version: 'replay.scanning-session.v1',
    session_id: sessionId,
    scenario_id: scenarioId,
    focal_player_id: focalPlayerId,
    scanning_mode: SCANNING_MODES.FREE_TRAINING,
    claim_boundary: 'Camera/head-orientation metrics only; object visibility does not prove attention or eye fixation.',
    started_at: startedAt || new Date().toISOString(),
    ended_at: null,
    samples: [],
    events: [],
    decision: null,
  };
}

export function scanningSample({
  scenarioTimeMs, sourceTimestampMs, frameId, yaw, pitch, quaternion, position,
  inputProvenance = 'desktop_mouse', decisionActive = false, sessionElapsedMs = null,
}) {
  return {
    scenario_timestamp_ms: Math.round(scenarioTimeMs),
    session_elapsed_ms: Number.isFinite(sessionElapsedMs) ? Math.round(sessionElapsedMs) : null,
    source_timestamp_ms: Math.round(sourceTimestampMs),
    source_frame_id: Number(frameId),
    camera_yaw_rad: Number(yaw),
    camera_pitch_rad: Number(pitch),
    camera_orientation_quaternion_xyzw: quaternion.map(Number),
    camera_position_xyz_m: position.map(Number),
    scanning_mode: SCANNING_MODES.FREE_TRAINING,
    orientation_state: HEAD_POSE_STATES.USER_CONTROLLED,
    user_input_provenance: inputProvenance,
    decision_active: Boolean(decisionActive),
  };
}

export function deriveScanningEvents(samples, { turnThresholdRad = Math.PI / 8 } = {}) {
  const events = [];
  let accumulated = 0;
  for (let index = 1; index < samples.length; index += 1) {
    const previous = samples[index - 1];
    const current = samples[index];
    const delta = shortestAngleDelta(previous.camera_yaw_rad, current.camera_yaw_rad);
    accumulated += Math.abs(delta);
    if (Math.abs(delta) >= turnThresholdRad) {
      events.push({
        type: delta < 0 ? 'RIGHT_HEAD_TURN' : 'LEFT_HEAD_TURN',
        scenario_timestamp_ms: current.scenario_timestamp_ms,
        angular_change_rad: delta,
        provenance: 'derived_from_user_controlled_camera_orientation',
      });
    }
    if (Math.abs(normalizeAngle(current.camera_yaw_rad)) >= Math.PI * .72
      && Math.abs(normalizeAngle(previous.camera_yaw_rad)) < Math.PI * .72) {
      events.push({
        type: 'BACKWARD_SCANNING',
        scenario_timestamp_ms: current.scenario_timestamp_ms,
        yaw_rad: current.camera_yaw_rad,
        provenance: 'derived_from_user_controlled_camera_orientation',
      });
    }
  }
  const bins = new Set(samples.map(sample => Math.floor((normalizeAngle(sample.camera_yaw_rad) + Math.PI) / (Math.PI / 6))));
  return {
    events,
    metrics: {
      sample_count: samples.length,
      head_turn_count: events.filter(event => event.type.endsWith('HEAD_TURN')).length,
      backward_scan_count: events.filter(event => event.type === 'BACKWARD_SCANNING').length,
      angular_movement_rad: accumulated,
      horizontal_coverage_fraction: bins.size / 12,
      scan_before_receiving: null,
      scan_before_receiving_reason: 'No independently verified receiving event is available in this scenario.',
    },
  };
}

export function finishScanningSession(session, { endedAt, decision = null } = {}) {
  const derived = deriveScanningEvents(session.samples);
  return {
    ...session,
    ended_at: endedAt || new Date().toISOString(),
    decision,
    events: derived.events,
    metrics: derived.metrics,
  };
}

export function scanningComparison(originalOrientation, trainingSession) {
  const originalSupported = (originalOrientation?.orientations || []).filter(item =>
    Number.isFinite(item.head_yaw_rad) && Number.isFinite(item.head_pitch_rad));
  return {
    original_supported_samples: originalSupported.length,
    original_available: originalSupported.length > 0,
    training_samples: trainingSession?.samples?.length || 0,
    training_metrics: trainingSession?.metrics || null,
    compatible_metrics: originalSupported.length ? ['head_turn_timing', 'scanning_direction', 'angular_movement'] : [],
    unavailable_reason: originalSupported.length ? null : 'Historical head orientation is UNKNOWN; no original scanning timeline is fabricated.',
  };
}
