import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { discoverTacticalEventCandidates, evaluateEventCandidates } from '../viewer/tactical-3d/src/eventCandidateDiscovery.js';

function argumentsFrom(argv) {
  const result = {};
  for (let index = 0; index < argv.length; index += 1) {
    if (!argv[index].startsWith('--')) continue;
    result[argv[index].slice(2)] = argv[index + 1];
    index += 1;
  }
  return result;
}

const args = argumentsFrom(process.argv.slice(2));
const scenarioPath = resolve(args.scenario || 'viewer/tactical-3d/public/data/sample_match_10s.json');
const outputPath = resolve(args.output || 'outputs/validation/phase3d17/candidates_sample_match_10s.json');
const evaluationPath = resolve(args.evaluation || 'outputs/validation/phase3d17/evaluation.json');
const referencePath = args.references ? resolve(args.references) : null;

const scenario = JSON.parse(await readFile(scenarioPath, 'utf8'));
const candidateSet = discoverTacticalEventCandidates(scenario);
let references = [];
if (referencePath) references = JSON.parse(await readFile(referencePath, 'utf8'));
const evaluation = evaluateEventCandidates(candidateSet, references);

await mkdir(dirname(outputPath), { recursive: true });
await mkdir(dirname(evaluationPath), { recursive: true });
await writeFile(outputPath, `${JSON.stringify(candidateSet, null, 2)}\n`, 'utf8');
await writeFile(evaluationPath, `${JSON.stringify(evaluation, null, 2)}\n`, 'utf8');

process.stdout.write(`${JSON.stringify({
  scenario: scenario.scenario_id,
  candidates: candidateSet.summary,
  evaluation: {
    independently_reviewed_references: evaluation.independently_reviewed_reference_count,
    precision: evaluation.precision.status,
    recall: evaluation.recall.status,
    temporal_localization: evaluation.temporal_localization_ms.status,
  },
  output: outputPath,
  evaluation_output: evaluationPath,
}, null, 2)}\n`);
