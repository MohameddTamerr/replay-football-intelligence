import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { advanceBodyHeading, engineNeutralAnimationState, estimateLocomotion } from '../viewer/tactical-3d/src/playerLocomotion.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const input = path.resolve(root, process.argv[2] || 'viewer/tactical-3d/public/data/sample_match_30s.json');
const outputDir = path.resolve(root, process.argv[3] || 'outputs/validation/phase3d20');
const scenario = JSON.parse(fs.readFileSync(input, 'utf8'));
const trackers = new Map();
const states = [];
const counts = {};
let maximumRootErrorM = 0;

for (const frame of scenario.frames) {
  const timestampMs = Number(frame.scenario_time_ms);
  for (const sample of frame.entities) {
    const previous = trackers.get(sample.entity_id) || {};
    const estimate = estimateLocomotion(sample, {
      timestampMs,
      previousTimestampMs: previous.timestampMs,
      previousEstimate: previous.estimate,
    });
    const deltaSeconds = previous.timestampMs == null ? 0 : Math.max(0, (timestampMs - previous.timestampMs) / 1000);
    const bodyHeading = advanceBodyHeading(previous.bodyHeading, estimate.approximate_body_heading_rad, deltaSeconds || 1 / scenario.nominal_fps);
    const state = engineNeutralAnimationState(estimate, bodyHeading);
    states.push(state);
    counts[state.motion_state] = (counts[state.motion_state] || 0) + 1;
    // The renderer copies x_m to world x and y_m to -world z without filtering.
    maximumRootErrorM = Math.max(maximumRootErrorM, Math.hypot(state.position.x_m - sample.x_m, state.position.y_m - sample.y_m));
    trackers.set(sample.entity_id, { timestampMs, estimate, bodyHeading });
  }
}

const report = {
  phase: '3D 2.0',
  generated_at: new Date().toISOString(),
  source_scenario: path.relative(root, input).replaceAll('\\', '/'),
  scenario_id: scenario.scenario_id,
  duration_ms: scenario.duration_ms,
  frame_count: scenario.frames.length,
  catalog_entity_count: scenario.entities.length,
  animation_sample_count: states.length,
  motion_state_counts: counts,
  maximum_world_root_error_m: maximumRootErrorM,
  implementation: 'Procedural articulated in-place animation; not motion capture.',
  historical_accuracy: {
    root_positions: 'Preserved from source scenario.',
    body_orientation: 'Approximate visualization from reliable movement direction.',
    limb_motion: 'Synthesized from speed-dependent procedural gait.',
    head_orientation: 'Not estimated by this locomotion layer.',
  },
};

fs.mkdirSync(outputDir, { recursive: true });
fs.writeFileSync(path.join(outputDir, 'locomotion_validation.json'), `${JSON.stringify(report, null, 2)}\n`);
fs.writeFileSync(path.join(outputDir, 'animation_states.json'), `${JSON.stringify({ schema_version: 'replay.animation-state-collection.v1', states }, null, 2)}\n`);
console.log(JSON.stringify(report, null, 2));
