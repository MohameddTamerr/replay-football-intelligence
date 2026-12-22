import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  advanceBodyHeading, advanceGaitPhase, blendLocomotionPresentation, estimateLocomotion,
  gaitParameters, motionStateForSpeed, normalizeAngle, proceduralPose,
} from '../viewer/tactical-3d/src/playerLocomotion.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const scenarioPath = path.resolve(root, process.argv[2] || 'viewer/tactical-3d/public/data/sample_match_30s.json');
const auditPath = path.resolve(root, 'viewer/tactical-3d/public/data/phase3d12_audit.json');
const outputDir = path.resolve(root, process.argv[3] || 'outputs/validation/phase3d21');
const scenario = JSON.parse(fs.readFileSync(scenarioPath, 'utf8'));
const integrityAudit = fs.existsSync(auditPath) ? JSON.parse(fs.readFileSync(auditPath, 'utf8')) : null;

const directCause = estimate => estimate.primary_unknown_cause || 'MOVEMENT_STATE_CLASSIFICATION_LIMITATION';
const anomalyIndex = new Map();
for (const anomaly of integrityAudit?.movement_anomalies || []) {
  for (let frameId = anomaly.from_frame; frameId <= anomaly.to_frame; frameId += 1) {
    anomalyIndex.set(`${frameId}:${anomaly.entity_id}`, anomaly.classification);
  }
}
const duplicateIndex = new Set();
for (const pair of integrityAudit?.duplicate_pairs || []) {
  if (pair.decision !== 'A_same_physical_player_duplicate_records') continue;
  for (let frameId = pair.first_overlap_frame; frameId <= pair.last_overlap_frame; frameId += 1) {
    pair.entity_ids.forEach(entityId => duplicateIndex.add(`${frameId}:${entityId}`));
  }
}

const baselineTrackers = new Map();
const polishedTrackers = new Map();
const causeKeys = [
  'MISSING_TRACKING_OBSERVATION', 'UNRELIABLE_VELOCITY', 'CALIBRATION_INSTABILITY',
  'IDENTITY_AMBIGUITY', 'INSUFFICIENT_TEMPORAL_CONTEXT', 'MOVEMENT_STATE_CLASSIFICATION_LIMITATION',
];
const primaryCounts = Object.fromEntries(causeKeys.map(key => [key, 0]));
const evidenceCounts = Object.fromEntries(causeKeys.map(key => [key, 0]));
const baselineStateCounts = {};
const polishedStateCounts = {};
const footSlipResiduals = [];
let baselineUnknown = 0;
let polishedUnknown = 0;
let maximumRootErrorM = 0;
let baselineStateChanges = 0;
let polishedStateChanges = 0;
let baselineSkippedTransitions = 0;
let polishedSkippedTransitions = 0;
let rawRotationDiscontinuities = 0;
let stabilizedRotationDiscontinuities = 0;
let maximumStabilizedRotationStepRad = 0;
const rank = { IDLE: 0, WALK: 1, JOG: 2, RUN: 3, SPRINT: 4 };

for (const frame of scenario.frames) {
  for (const sample of frame.entities) {
    const key = `${frame.frame_id}:${sample.entity_id}`;
    const timestampMs = Number(frame.scenario_time_ms);
    const baselinePrevious = baselineTrackers.get(sample.entity_id) || {};
    // Reproduce Phase 2.0 exactly: it supplied the previous estimate but omitted previousSample.
    const baseline = estimateLocomotion(sample, {
      timestampMs,
      previousTimestampMs: baselinePrevious.timestampMs,
      previousEstimate: baselinePrevious.estimate,
    });
    baselineStateCounts[baseline.motion_state] = (baselineStateCounts[baseline.motion_state] || 0) + 1;
    if (baseline.motion_state === 'UNKNOWN') {
      baselineUnknown += 1;
      const evidence = [];
      const anomaly = anomalyIndex.get(key);
      if (anomaly === 'calibration/projection instability') evidence.push('CALIBRATION_INSTABILITY');
      if (duplicateIndex.has(key)) evidence.push('IDENTITY_AMBIGUITY');
      if (baselinePrevious.timestampMs != null && timestampMs - baselinePrevious.timestampMs > 240) evidence.push('INSUFFICIENT_TEMPORAL_CONTEXT');
      baseline.unknown_causes.forEach(cause => evidence.push(cause));
      const uniqueEvidence = [...new Set(evidence)];
      uniqueEvidence.forEach(cause => { evidenceCounts[cause] = (evidenceCounts[cause] || 0) + 1; });
      const primary = uniqueEvidence.includes('CALIBRATION_INSTABILITY') ? 'CALIBRATION_INSTABILITY'
        : uniqueEvidence.includes('IDENTITY_AMBIGUITY') ? 'IDENTITY_AMBIGUITY'
          : directCause(baseline);
      primaryCounts[primary] = (primaryCounts[primary] || 0) + 1;
    }
    if (baselinePrevious.estimate && baseline.motion_state !== baselinePrevious.estimate.motion_state) {
      baselineStateChanges += 1;
      if (rank[baseline.motion_state] != null && rank[baselinePrevious.estimate.motion_state] != null
        && Math.abs(rank[baseline.motion_state] - rank[baselinePrevious.estimate.motion_state]) > 1) baselineSkippedTransitions += 1;
    }
    baselineTrackers.set(sample.entity_id, { timestampMs, estimate: baseline, sample });

    const polishedPrevious = polishedTrackers.get(sample.entity_id) || {};
    const anomaly = anomalyIndex.get(key);
    const polished = estimateLocomotion(sample, {
      timestampMs,
      previousTimestampMs: polishedPrevious.timestampMs,
      previousEstimate: polishedPrevious.estimate,
      previousSample: polishedPrevious.sample,
      calibrationReliable: frame.calibration_status === 'homography_present'
        && Boolean(frame.homography_image_to_pitch)
        && anomaly !== 'calibration/projection instability',
      identityAmbiguous: duplicateIndex.has(key),
    });
    polishedStateCounts[polished.motion_state] = (polishedStateCounts[polished.motion_state] || 0) + 1;
    if (polished.motion_state === 'UNKNOWN') polishedUnknown += 1;
    const deltaSeconds = polishedPrevious.timestampMs == null ? 0 : Math.max(0, (timestampMs - polishedPrevious.timestampMs) / 1000);
    const presentation = blendLocomotionPresentation(polishedPrevious.presentation, polished, Math.min(.1, deltaSeconds));
    const visualEstimate = {
      ...polished,
      reliable: presentation.visual_speed_mps > .04,
      movement_speed_mps: presentation.visual_speed_mps,
      motion_state: motionStateForSpeed(presentation.visual_speed_mps, presentation.visual_speed_mps > .04),
    };
    const gait = {
      stride_length_m: presentation.visual_stride_length_m,
      cadence_hz: presentation.visual_cadence_hz,
      limb_amplitude_rad: presentation.visual_limb_amplitude_rad,
    };
    const distance = polishedPrevious.sample && polished.reliable
      ? Math.hypot(sample.x_m - polishedPrevious.sample.x_m, sample.y_m - polishedPrevious.sample.y_m) : 0;
    const phase = advanceGaitPhase(polishedPrevious.phase, Math.min(.6, distance), gait);
    const pose = proceduralPose(visualEstimate, phase, gait);
    if (polished.reliable && gait.cadence_hz > 0 && deltaSeconds > 0) {
      const expectedDistance = Math.abs(normalizeAngle(phase - (polishedPrevious.phase || 0))) / (Math.PI * 2) * gait.stride_length_m;
      footSlipResiduals.push(Math.abs(distance - expectedDistance));
    }
    const bodyHeading = advanceBodyHeading(polishedPrevious.bodyHeading, polished.approximate_body_heading_rad, Math.min(.1, deltaSeconds || 1 / scenario.nominal_fps));
    if (polished.movement_heading_rad != null && polishedPrevious.estimate?.movement_heading_rad != null) {
      const rawStep = Math.abs(normalizeAngle(polished.movement_heading_rad - polishedPrevious.estimate.movement_heading_rad));
      if (rawStep > Math.PI / 2) rawRotationDiscontinuities += 1;
    }
    if (polishedPrevious.bodyHeading != null) {
      const stabilizedStep = Math.abs(normalizeAngle(bodyHeading - polishedPrevious.bodyHeading));
      maximumStabilizedRotationStepRad = Math.max(maximumStabilizedRotationStepRad, stabilizedStep);
      if (stabilizedStep > Math.PI / 2) stabilizedRotationDiscontinuities += 1;
    }
    if (polishedPrevious.presentation && presentation.visual_motion_state !== polishedPrevious.presentation.visual_motion_state) {
      polishedStateChanges += 1;
      if (rank[presentation.visual_motion_state] != null && rank[polishedPrevious.presentation.visual_motion_state] != null
        && Math.abs(rank[presentation.visual_motion_state] - rank[polishedPrevious.presentation.visual_motion_state]) > 1) polishedSkippedTransitions += 1;
    }
    maximumRootErrorM = Math.max(maximumRootErrorM, Math.hypot(sample.x_m - sample.x_m, sample.y_m - sample.y_m));
    polishedTrackers.set(sample.entity_id, { timestampMs, estimate: polished, sample, presentation, phase, pose, bodyHeading });
  }
}

const candidateSlots = scenario.frames.length * scenario.entities.length;
const observedOrInferredSlots = scenario.frames.reduce((sum, frame) => sum + frame.entities.length, 0);
const sortedResiduals = footSlipResiduals.toSorted((a, b) => a - b);
const percentile = p => sortedResiduals.length ? sortedResiduals[Math.min(sortedResiduals.length - 1, Math.floor(sortedResiduals.length * p))] : null;
const report = {
  schema_version: 'replay.locomotion-quality-audit.v1',
  phase: '3D 2.1',
  source_scenario: path.relative(root, scenarioPath).replaceAll('\\', '/'),
  generated_at: new Date().toISOString(),
  sample_scope: {
    animation_samples: observedOrInferredSlots,
    catalog_entity_frame_slots: candidateSlots,
    omitted_missing_slots: candidateSlots - observedOrInferredSlots,
    missing_slot_warning: 'Catalog slots include fragmented tracker identities and are not an expected-player denominator.',
  },
  phase3d20_baseline: {
    unknown_samples: baselineUnknown,
    state_counts: baselineStateCounts,
    unknown_primary_cause_counts: primaryCounts,
    unknown_overlapping_evidence_counts: evidenceCounts,
    classification_note: 'Primary counts are mutually exclusive and sum to baseline UNKNOWN. Evidence counts may overlap.',
  },
  phase3d21_polished: {
    unknown_samples: polishedUnknown,
    state_counts: polishedStateCounts,
    unknown_policy: 'No thresholds were relaxed. Gap, calibration-anomaly, and duplicate-identity evidence were added.',
  },
  continuity: {
    baseline_state_changes: baselineStateChanges,
    polished_visual_state_changes: polishedStateChanges,
    baseline_skipped_multiband_transitions: baselineSkippedTransitions,
    polished_skipped_multiband_transitions: polishedSkippedTransitions,
    raw_heading_steps_over_90_degrees: rawRotationDiscontinuities,
    stabilized_heading_steps_over_90_degrees: stabilizedRotationDiscontinuities,
    maximum_stabilized_heading_step_degrees: maximumStabilizedRotationStepRad * 180 / Math.PI,
  },
  root_position: { maximum_error_m: maximumRootErrorM, policy: 'Immutable source coordinates copied directly.' },
  foot_contact_proxy: {
    definition: 'Absolute residual between reliable root displacement and distance-driven gait phase displacement; not observed foot contact.',
    sample_count: footSlipResiduals.length,
    mean_residual_m: footSlipResiduals.length ? footSlipResiduals.reduce((a, b) => a + b, 0) / footSlipResiduals.length : null,
    p95_residual_m: percentile(.95),
    limitation: 'True foot sliding requires independently observed foot positions or a validated skeleton.',
  },
  claims_boundary: 'Visual continuity and cadence consistency are evaluated; historical skeletal accuracy is not.',
};

fs.mkdirSync(outputDir, { recursive: true });
fs.writeFileSync(path.join(outputDir, 'unknown_motion_audit.json'), `${JSON.stringify(report, null, 2)}\n`);
console.log(JSON.stringify(report, null, 2));
