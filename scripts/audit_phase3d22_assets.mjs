import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { AUTHORED_CLIP_BINDINGS, UNSUPPORTED_AUTHORED_STATES } from '../viewer/tactical-3d/src/riggedLocomotion.js';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const assetDir = path.join(root, 'viewer', 'tactical-3d', 'public', 'assets', 'phase3d22');
const outputDir = path.join(root, 'outputs', 'validation', 'phase3d22');

function glbJson(filePath) {
  const buffer = fs.readFileSync(filePath);
  if (buffer.toString('ascii', 0, 4) !== 'glTF') throw new Error(`${filePath} is not a GLB`);
  const jsonLength = buffer.readUInt32LE(12);
  return JSON.parse(buffer.toString('utf8', 20, 20 + jsonLength).replace(/\0+$/, ''));
}

function sha256(filePath) {
  return crypto.createHash('sha256').update(fs.readFileSync(filePath)).digest('hex');
}

const characterPath = path.join(assetDir, 'replay-player.gltf');
const animationPath = path.join(assetDir, 'ual1-standard-in-place.glb');
const character = JSON.parse(fs.readFileSync(characterPath, 'utf8'));
const animations = glbJson(animationPath);
const characterNodes = new Set(character.nodes.map(node => node.name).filter(Boolean));
const animationNodes = new Set(animations.nodes.map(node => node.name).filter(Boolean));
const animatedBoneNames = new Set();
let rootTranslationChannels = 0;
for (const animation of animations.animations || []) {
  for (const channel of animation.channels || []) {
    const nodeName = animations.nodes[channel.target.node]?.name;
    if (nodeName) animatedBoneNames.add(nodeName);
    if (channel.target.path === 'translation' && ['root', 'Armature'].includes(nodeName)) rootTranslationChannels += 1;
  }
}
const missingBones = [...animatedBoneNames].filter(name => !characterNodes.has(name));
const triangleCount = (character.meshes || []).flatMap(mesh => mesh.primitives || []).reduce((sum, primitive) => {
  const accessor = character.accessors?.[primitive.indices];
  return sum + (accessor ? accessor.count / 3 : 0);
}, 0);
const clipNames = (animations.animations || []).map(animation => animation.name);
const requestedStates = [
  'IDLE','WALK','JOG','RUN','SPRINT','TURN_LEFT','TURN_RIGHT','STRAFE_LEFT','STRAFE_RIGHT','BACKPEDAL','STOP',
];
const coverage = Object.fromEntries(requestedStates.map(state => {
  const clip = AUTHORED_CLIP_BINDINGS[state] || null;
  return [state, { authored_clip: clip, available: clip ? clipNames.includes(clip) : false }];
}));
const assetFiles = fs.readdirSync(assetDir).filter(name => fs.statSync(path.join(assetDir, name)).isFile()).map(name => ({
  name,
  bytes: fs.statSync(path.join(assetDir, name)).size,
  sha256: sha256(path.join(assetDir, name)),
}));

const report = {
  schema_version: 'replay.phase3d22.asset-audit.v1',
  generated_at_utc: new Date().toISOString(),
  asset_source: {
    author: 'Quaternius',
    character_pack: 'Universal Base Characters Standard',
    animation_pack: 'Universal Animation Library Standard',
    license: 'CC0-1.0',
    animation_variant: 'in-place / non-root-motion',
  },
  character: {
    nodes: character.nodes.length,
    meshes: character.meshes.length,
    skins: character.skins.length,
    triangles: triangleCount,
  },
  animation: {
    clip_count: clipNames.length,
    clip_names: clipNames,
    animated_bone_count: animatedBoneNames.size,
    matching_animated_bones: animatedBoneNames.size - missingBones.length,
    missing_animated_bones: missingBones,
    imported_root_translation_channels: rootTranslationChannels,
    runtime_root_translation_tracks_are_stripped: true,
  },
  required_state_coverage: coverage,
  unsupported_authored_states: UNSUPPORTED_AUTHORED_STATES,
  quality_gate: {
    exact_rig_binding: missingBones.length === 0,
    license_verified_from_bundled_files: assetFiles.some(file => file.name === 'LICENSE-ANIMATIONS.txt') && assetFiles.some(file => file.name === 'LICENSE-CHARACTER.txt'),
    full_requested_clip_set_available: requestedStates.every(state => coverage[state].available),
    production_renderer_replaced: false,
    decision: 'EXPERIMENTAL_INTEGRATION_ONLY',
  },
  files: assetFiles,
};

fs.mkdirSync(outputDir, { recursive: true });
fs.writeFileSync(path.join(outputDir, 'asset_and_clip_audit.json'), `${JSON.stringify(report, null, 2)}\n`);
console.log(JSON.stringify({
  clips: report.animation.clip_count,
  animated_bones: report.animation.animated_bone_count,
  missing_bones: missingBones.length,
  triangles: triangleCount,
  full_requested_clip_set_available: report.quality_gate.full_requested_clip_set_available,
  output: path.join(outputDir, 'asset_and_clip_audit.json'),
}, null, 2));
