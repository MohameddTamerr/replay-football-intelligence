import fs from 'node:fs';
import path from 'node:path';
import { buildContributionEvidence, buildPlayerAnalysis } from '../viewer/tactical-3d/src/coachAnalytics.js';

function argument(name, fallback = null) {
  const index = process.argv.indexOf(name);
  return index >= 0 ? process.argv[index + 1] : fallback;
}

const scenarioPath = argument('--scenario', 'viewer/tactical-3d/public/data/sample_match_10s.json');
const entityId = argument('--player', 'track:8');
const scenarioTimeMs = Number(argument('--time-ms', '4800'));
const outputPath = argument('--output', 'outputs/validation/phase3d16/contribution_evidence_track8_4800ms.json');

if (!Number.isFinite(scenarioTimeMs)) throw new Error('--time-ms must be numeric');
const scenario = JSON.parse(fs.readFileSync(scenarioPath, 'utf8'));
if (!scenario.entities?.some(entity => entity.entity_id === entityId)) throw new Error(`Unknown entity: ${entityId}`);

const payload = {
  schema_version: 'replay.explainable-coach-export.v1',
  generated_at: new Date().toISOString(),
  source_scenario: scenarioPath,
  claim_boundary: 'Observed geometry only. No tactical event, contribution label, or player rating is generated.',
  player_analysis: buildPlayerAnalysis(scenario, entityId),
  selected_moment_evidence: buildContributionEvidence(scenario, entityId, scenarioTimeMs),
  contribution_events: [],
};

fs.mkdirSync(path.dirname(outputPath), { recursive: true });
fs.writeFileSync(outputPath, `${JSON.stringify(payload, null, 2)}\n`);
console.log(outputPath);
