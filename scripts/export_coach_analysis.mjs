import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { buildPlayerAnalysis } from '../viewer/tactical-3d/src/coachAnalytics.js';

function argument(name) {
  const index = process.argv.indexOf(name);
  return index >= 0 ? process.argv[index + 1] : null;
}

const scenarioPath = argument('--scenario');
const entityId = argument('--entity-id');
const outputPath = argument('--output');
if (!scenarioPath || !entityId || !outputPath) {
  throw new Error('Usage: node scripts/export_coach_analysis.mjs --scenario <json> --entity-id <id> --output <json>');
}

const scenario = JSON.parse(await readFile(resolve(scenarioPath), 'utf8'));
const analysis = buildPlayerAnalysis(scenario, entityId);
await mkdir(dirname(resolve(outputPath)), { recursive: true });
await writeFile(resolve(outputPath), `${JSON.stringify(analysis, null, 2)}\n`, 'utf8');
console.log(JSON.stringify({
  entity_id: entityId,
  observed_samples: analysis.coverage.observed_samples,
  inferred_samples: analysis.coverage.inferred_samples,
  missing_samples: analysis.coverage.missing_samples,
  analyzed_duration_ms: analysis.period.analyzed_duration_ms,
  output: resolve(outputPath),
}, null, 2));
