import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { discoverTacticalEventCandidates } from '../viewer/tactical-3d/src/eventCandidateDiscovery.js';
import { consolidateEventCandidates, selectBalancedReviewSample } from '../viewer/tactical-3d/src/eventConsolidation.js';

function parseArguments(argv) {
  const result = {};
  for (let index = 0; index < argv.length; index += 1) {
    if (!argv[index].startsWith('--')) continue;
    result[argv[index].slice(2)] = argv[index + 1];
    index += 1;
  }
  return result;
}

const args = parseArguments(process.argv.slice(2));
const scenarioPath = resolve(args.scenario || 'viewer/tactical-3d/public/data/sample_match_10s.json');
const outputDir = resolve(args['output-dir'] || 'outputs/validation/phase3d18/baseline_10s');
const scenario = JSON.parse(await readFile(scenarioPath, 'utf8'));
const candidateSet = args.candidates
  ? JSON.parse(await readFile(resolve(args.candidates), 'utf8'))
  : discoverTacticalEventCandidates(scenario);
const consolidated = consolidateEventCandidates(candidateSet, scenario);
const reviewSample = selectBalancedReviewSample(consolidated, { size: Number(args['review-size'] || 15) });
const beforeAfter = {
  schema_version: 'replay.event-consolidation-comparison.v1',
  scenario_id: scenario.scenario_id,
  duration_ms: scenario.duration_ms,
  before: candidateSet.summary,
  after: consolidated.summary,
  reduction: {
    absolute: consolidated.summary.redundant_candidate_count,
    ratio: candidateSet.candidates.length ? consolidated.summary.redundant_candidate_count / candidateSet.candidates.length : 0,
  },
  warning: 'Reduction is measured only against the generated geometric candidate set; it is not an accuracy improvement.',
};

await mkdir(outputDir, { recursive: true });
await Promise.all([
  writeFile(resolve(outputDir, 'raw_candidates.json'), `${JSON.stringify(candidateSet, null, 2)}\n`, 'utf8'),
  writeFile(resolve(outputDir, 'consolidated_events.json'), `${JSON.stringify(consolidated, null, 2)}\n`, 'utf8'),
  writeFile(resolve(outputDir, 'human_review_sample.json'), `${JSON.stringify(reviewSample, null, 2)}\n`, 'utf8'),
  writeFile(resolve(outputDir, 'before_after_comparison.json'), `${JSON.stringify(beforeAfter, null, 2)}\n`, 'utf8'),
]);

process.stdout.write(`${JSON.stringify({
  scenario_id: scenario.scenario_id,
  duration_ms: scenario.duration_ms,
  output_dir: outputDir,
  before_after: beforeAfter,
  review_sample_size: reviewSample.selected_size,
  independently_reviewed: reviewSample.independently_reviewed_count,
}, null, 2)}\n`);
