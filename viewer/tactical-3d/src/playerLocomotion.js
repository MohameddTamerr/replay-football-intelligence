export const MOTION_STATES = Object.freeze({
  UNKNOWN: 'UNKNOWN',
  IDLE: 'IDLE',
  WALK: 'WALK',
  JOG: 'JOG',
  RUN: 'RUN',
  SPRINT: 'SPRINT',
  TURN: 'TURN',
  STRAFE: 'STRAFE',
  BACKPEDAL: 'BACKPEDAL',
});

export const DEFAULT_LOCOMOTION_CONFIG = Object.freeze({
  idleMaximumMps: 0.25,
  walkMaximumMps: 2.0,
  jogMaximumMps: 4.0,
  runMaximumMps: 7.0,
  plausibleMaximumMps: 12.0,
  plausibleAccelerationMaximumMps2: 18.0,
  maximumHeadingRateRadS: Math.PI * 1.5,
  reliableMaximumGapMs: 240,
  transitionHalfLifeSeconds: 0.12,
  unknownDecayHalfLifeSeconds: 0.18,
});

const finite = value => Number.isFinite(Number(value));
export const normalizeAngle = angle => Math.atan2(Math.sin(angle), Math.cos(angle));

export function motionStateForSpeed(speedMps, reliable = true, config = DEFAULT_LOCOMOTION_CONFIG) {
  const speed = Number(speedMps);
  if (!reliable || !Number.isFinite(speed) || speed < 0 || speed > config.plausibleMaximumMps) return MOTION_STATES.UNKNOWN;
  if (speed <= config.idleMaximumMps) return MOTION_STATES.IDLE;
  if (speed <= config.walkMaximumMps) return MOTION_STATES.WALK;
  if (speed <= config.jogMaximumMps) return MOTION_STATES.JOG;
  if (speed <= config.runMaximumMps) return MOTION_STATES.RUN;
  return MOTION_STATES.SPRINT;
}

export function sampleVelocity(sample, previousSample = null, timestampMs = null, previousTimestampMs = null) {
  if (finite(sample?.velocity_x_mps) && finite(sample?.velocity_y_mps)) {
    return { x: Number(sample.velocity_x_mps), y: Number(sample.velocity_y_mps), source: 'exported_world_velocity' };
  }
  const deltaSeconds = (Number(timestampMs) - Number(previousTimestampMs)) / 1000;
  if (!previousSample || !finite(sample?.x_m) || !finite(sample?.y_m) || !finite(previousSample.x_m)
    || !finite(previousSample.y_m) || !Number.isFinite(deltaSeconds) || deltaSeconds <= 0) return null;
  return {
    x: (Number(sample.x_m) - Number(previousSample.x_m)) / deltaSeconds,
    y: (Number(sample.y_m) - Number(previousSample.y_m)) / deltaSeconds,
    source: 'timestamped_world_difference',
  };
}

export function estimateLocomotion(sample, context = {}, config = DEFAULT_LOCOMOTION_CONFIG) {
  if (!sample) {
    return Object.freeze({
      entity_id: context.entityId ?? null,
      timestamp_ms: finite(context.timestampMs) ? Number(context.timestampMs) : null,
      position: null,
      movement_speed_mps: null,
      movement_heading_rad: null,
      acceleration_mps2: null,
      turning_rate_rad_s: null,
      approximate_body_heading_rad: null,
      motion_state: MOTION_STATES.UNKNOWN,
      tracking_provenance: 'missing',
      animation_provenance: 'no_animation_missing_root',
      uncertainty: 'HIGH',
      reliable: false,
      velocity_source: 'unavailable',
      unknown_causes: ['MISSING_TRACKING_OBSERVATION'],
      primary_unknown_cause: 'MISSING_TRACKING_OBSERVATION',
      limitations: ['No root position is rendered or fabricated for a missing observation.'],
    });
  }
  const timestampMs = Number(context.timestampMs);
  const previousTimestampMs = Number(context.previousTimestampMs);
  const deltaSeconds = (timestampMs - previousTimestampMs) / 1000;
  const velocity = sampleVelocity(sample, context.previousSample, timestampMs, previousTimestampMs);
  const speed = velocity ? Math.hypot(velocity.x, velocity.y) : null;
  const provenanceReliable = ['observed', 'interpolated_from_observed'].includes(String(sample?.render_state || sample?.observation_state));
  const sameTimestamp = context.previousSample && deltaSeconds === 0;
  const gapReliable = !context.previousSample || sameTimestamp
    || (deltaSeconds > 0 && deltaSeconds * 1000 <= config.reliableMaximumGapMs);
  const previousSpeed = finite(context.previousEstimate?.movement_speed_mps)
    ? Number(context.previousEstimate.movement_speed_mps) : null;
  const acceleration = previousSpeed != null && deltaSeconds > 0 ? (speed - previousSpeed) / deltaSeconds : null;
  const speedReliable = speed != null && speed <= config.plausibleMaximumMps;
  const accelerationReliable = acceleration == null || Math.abs(acceleration) <= config.plausibleAccelerationMaximumMps2;
  const calibrationReliable = context.calibrationReliable !== false;
  const identityReliable = context.identityAmbiguous !== true;
  const reliable = Boolean(velocity && provenanceReliable && gapReliable && speedReliable && accelerationReliable && calibrationReliable && identityReliable);
  const movementHeading = velocity && speed > config.idleMaximumMps ? Math.atan2(velocity.x, velocity.y) : null;
  const previousHeading = finite(context.previousEstimate?.movement_heading_rad)
    ? Number(context.previousEstimate.movement_heading_rad) : null;
  const turningRate = movementHeading != null && previousHeading != null && deltaSeconds > 0
    ? normalizeAngle(movementHeading - previousHeading) / deltaSeconds : null;
  const uncertainty = reliable ? (sample?.render_state === 'interpolated_from_observed' ? 'MEDIUM' : 'LOW') : 'HIGH';
  const unknownCauses = [];
  if (!velocity || !speedReliable) unknownCauses.push('UNRELIABLE_VELOCITY');
  if (!gapReliable) unknownCauses.push('INSUFFICIENT_TEMPORAL_CONTEXT');
  if (!calibrationReliable) unknownCauses.push('CALIBRATION_INSTABILITY');
  if (!identityReliable) unknownCauses.push('IDENTITY_AMBIGUITY');
  if (!provenanceReliable || !accelerationReliable) unknownCauses.push('MOVEMENT_STATE_CLASSIFICATION_LIMITATION');
  const causePriority = [
    'UNRELIABLE_VELOCITY', 'CALIBRATION_INSTABILITY', 'IDENTITY_AMBIGUITY',
    'INSUFFICIENT_TEMPORAL_CONTEXT', 'MOVEMENT_STATE_CLASSIFICATION_LIMITATION',
  ];
  const primaryUnknownCause = causePriority.find(cause => unknownCauses.includes(cause)) || null;

  return Object.freeze({
    entity_id: sample?.entity_id ?? null,
    timestamp_ms: Number.isFinite(timestampMs) ? timestampMs : null,
    position: finite(sample?.x_m) && finite(sample?.y_m) ? Object.freeze({ x_m: Number(sample.x_m), y_m: Number(sample.y_m) }) : null,
    movement_speed_mps: speed,
    movement_heading_rad: reliable ? movementHeading : null,
    acceleration_mps2: reliable ? acceleration : null,
    turning_rate_rad_s: reliable ? turningRate : null,
    approximate_body_heading_rad: reliable ? movementHeading : null,
    motion_state: motionStateForSpeed(speed, reliable, config),
    tracking_provenance: sample?.render_state || sample?.observation_state || 'missing',
    animation_provenance: reliable ? 'procedural_in_place_from_world_speed' : 'procedural_safe_idle',
    uncertainty,
    reliable,
    velocity_source: velocity?.source || 'unavailable',
    unknown_causes: reliable ? [] : unknownCauses,
    primary_unknown_cause: reliable ? null : primaryUnknownCause,
    limitations: reliable
      ? ['Body orientation and limb motion are synthesized, not historically observed.']
      : ['Movement state is UNKNOWN; tracking evidence is missing, inferred, gapped, or implausible.'],
  });
}

export function advanceBodyHeading(currentHeading, targetHeading, deltaSeconds, maximumRateRadS = DEFAULT_LOCOMOTION_CONFIG.maximumHeadingRateRadS) {
  if (!finite(targetHeading)) return finite(currentHeading) ? normalizeAngle(Number(currentHeading)) : 0;
  if (!finite(currentHeading)) return normalizeAngle(Number(targetHeading));
  const maximumStep = Math.max(0, Number(deltaSeconds) || 0) * maximumRateRadS;
  const difference = normalizeAngle(Number(targetHeading) - Number(currentHeading));
  if (Math.abs(difference) <= maximumStep) return normalizeAngle(Number(targetHeading));
  return normalizeAngle(Number(currentHeading) + Math.sign(difference) * maximumStep);
}

export function gaitParameters(estimate) {
  const speed = estimate?.reliable ? Math.max(0, Number(estimate.movement_speed_mps) || 0) : 0;
  const state = estimate?.motion_state || MOTION_STATES.UNKNOWN;
  const strideLength = { IDLE: 1, WALK: 1.15, JOG: 1.55, RUN: 1.9, SPRINT: 2.2, UNKNOWN: 1 }[state] || 1;
  const cadenceHz = state === MOTION_STATES.IDLE || state === MOTION_STATES.UNKNOWN ? 0 : Math.min(3.2, speed / strideLength);
  const amplitude = { IDLE: 0, WALK: .42, JOG: .62, RUN: .82, SPRINT: 1.0, UNKNOWN: 0 }[state] || 0;
  return Object.freeze({ cadence_hz: cadenceHz, limb_amplitude_rad: amplitude, stride_length_m: strideLength });
}

export function blendLocomotionPresentation(previous, estimate, deltaSeconds, config = DEFAULT_LOCOMOTION_CONFIG) {
  const reliable = estimate?.reliable === true;
  const targetSpeed = reliable ? Math.max(0, Number(estimate.movement_speed_mps) || 0) : 0;
  const previousSpeed = finite(previous?.visual_speed_mps) ? Number(previous.visual_speed_mps) : targetSpeed;
  const halfLife = reliable ? config.transitionHalfLifeSeconds : config.unknownDecayHalfLifeSeconds;
  const blend = 1 - Math.pow(.5, Math.max(0, Number(deltaSeconds) || 0) / Math.max(.001, halfLife));
  const visualSpeed = previousSpeed + (targetSpeed - previousSpeed) * blend;
  const visualState = motionStateForSpeed(visualSpeed, reliable || visualSpeed > config.idleMaximumMps, config);
  const targetGait = gaitParameters(estimate);
  const previousAmplitude = finite(previous?.visual_limb_amplitude_rad) ? Number(previous.visual_limb_amplitude_rad) : targetGait.limb_amplitude_rad;
  const previousCadence = finite(previous?.visual_cadence_hz) ? Number(previous.visual_cadence_hz) : targetGait.cadence_hz;
  const previousStride = finite(previous?.visual_stride_length_m) ? Number(previous.visual_stride_length_m) : targetGait.stride_length_m;
  return Object.freeze({
    visual_speed_mps: visualSpeed,
    visual_motion_state: reliable ? visualState : MOTION_STATES.UNKNOWN,
    source_motion_state: estimate?.motion_state || MOTION_STATES.UNKNOWN,
    transition_blend: blend,
    reliability: reliable ? 'SUPPORTED' : 'DECAYING_UNCERTAIN_POSE',
    visual_limb_amplitude_rad: previousAmplitude + (targetGait.limb_amplitude_rad - previousAmplitude) * blend,
    visual_cadence_hz: previousCadence + (targetGait.cadence_hz - previousCadence) * blend,
    visual_stride_length_m: previousStride + (targetGait.stride_length_m - previousStride) * blend,
  });
}

export function advanceGaitPhase(phaseRad, groundDistanceM, gait) {
  const stride = Math.max(.25, Number(gait?.stride_length_m) || 1);
  const distance = Math.max(0, Number(groundDistanceM) || 0);
  return normalizeAngle((Number(phaseRad) || 0) + distance / stride * Math.PI * 2);
}

function plantedFootOffset(phaseRad, strideLengthM) {
  const phase = ((phaseRad % (Math.PI * 2)) + Math.PI * 2) % (Math.PI * 2);
  if (phase >= Math.PI) return { contact: false, z: 0 };
  const progress = phase / Math.PI;
  return { contact: true, z: (0.5 - progress) * Math.min(.42, strideLengthM * .24) };
}

export function proceduralPose(estimate, phaseRad = 0, gaitOverride = null) {
  const gait = gaitOverride || gaitParameters(estimate);
  const cycle = Math.sin(phaseRad);
  const lift = Math.max(0, Math.sin(phaseRad + Math.PI / 2));
  const moving = gait.cadence_hz > 0;
  const leftFoot = plantedFootOffset(phaseRad, gait.stride_length_m);
  const rightFoot = plantedFootOffset(phaseRad + Math.PI, gait.stride_length_m);
  return Object.freeze({
    left_hip_rad: cycle * gait.limb_amplitude_rad,
    right_hip_rad: -cycle * gait.limb_amplitude_rad,
    left_knee_rad: moving ? Math.max(0, -cycle) * gait.limb_amplitude_rad * .72 : 0,
    right_knee_rad: moving ? Math.max(0, cycle) * gait.limb_amplitude_rad * .72 : 0,
    left_shoulder_rad: -cycle * gait.limb_amplitude_rad * .62,
    right_shoulder_rad: cycle * gait.limb_amplitude_rad * .62,
    left_ankle_rad: -cycle * gait.limb_amplitude_rad * .24,
    right_ankle_rad: cycle * gait.limb_amplitude_rad * .24,
    left_foot_offset_z_m: moving ? leftFoot.z : 0,
    right_foot_offset_z_m: moving ? rightFoot.z : 0,
    left_foot_contact: moving && leftFoot.contact,
    right_foot_contact: moving && rightFoot.contact,
    torso_lean_rad: moving ? Math.min(.16, (estimate.movement_speed_mps || 0) * .018) : 0,
    body_bob_m: moving ? lift * Math.min(.055, gait.limb_amplitude_rad * .055) : 0,
    cadence_hz: gait.cadence_hz,
  });
}

export function engineNeutralAnimationState(estimate, bodyHeadingRad, presentation = null, pose = null) {
  return Object.freeze({
    schema_version: 'replay.animation-state.v1',
    entity_identity: estimate.entity_id,
    timestamp_ms: estimate.timestamp_ms,
    position: estimate.position,
    approximate_heading_rad: finite(bodyHeadingRad) ? normalizeAngle(Number(bodyHeadingRad)) : null,
    movement_direction_rad: estimate.movement_heading_rad,
    motion_state: estimate.motion_state,
    movement_speed_mps: estimate.movement_speed_mps,
    acceleration_mps2: estimate.acceleration_mps2,
    turning_rate_rad_s: estimate.turning_rate_rad_s,
    tracking_provenance: estimate.tracking_provenance,
    animation_provenance: estimate.animation_provenance,
    uncertainty: estimate.uncertainty,
    unknown_causes: estimate.unknown_causes || [],
    primary_unknown_cause: estimate.primary_unknown_cause || null,
    historically_verified_body_motion: false,
    visual_motion_state: presentation?.visual_motion_state || estimate.motion_state,
    transition_reliability: presentation?.reliability || (estimate.reliable ? 'SUPPORTED' : 'UNKNOWN'),
    foot_contacts: pose ? {
      left: Boolean(pose.left_foot_contact),
      right: Boolean(pose.right_foot_contact),
      provenance: 'procedural_phase_estimate_not_observed_contact',
    } : null,
  });
}
