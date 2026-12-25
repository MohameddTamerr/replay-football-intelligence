import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import * as SkeletonUtils from 'three/addons/utils/SkeletonUtils.js';
import { QUALITY_UPDATE_INTERVAL } from './avatarQuality.js';
export { AVATAR_QUALITY_LEVELS, QUALITY_UPDATE_INTERVAL, avatarQualityForDistance } from './avatarQuality.js';

export const RIGGED_ASSET_PATHS = Object.freeze({
  character: '/assets/phase3d22/replay-player.gltf',
  animations: '/assets/phase3d22/ual1-standard-in-place.glb',
});

export const AUTHORED_CLIP_BINDINGS = Object.freeze({
  IDLE: 'Idle_Loop',
  WALK: 'Walk_Loop',
  JOG: 'Jog_Fwd_Loop',
  RUN: 'Jog_Fwd_Loop',
  SPRINT: 'Sprint_Loop',
  STOP: 'Idle_Loop',
});

export const UNSUPPORTED_AUTHORED_STATES = Object.freeze([
  'TURN_LEFT', 'TURN_RIGHT', 'STRAFE_LEFT', 'STRAFE_RIGHT', 'BACKPEDAL',
]);

export const DIRECTIONAL_VISUAL_FALLBACKS = Object.freeze({
  TURN_LEFT: Object.freeze({ clip: 'Idle_Loop', yaw_offset_rad: Math.PI / 2, kind: 'ORIENTATION_ONLY' }),
  TURN_RIGHT: Object.freeze({ clip: 'Idle_Loop', yaw_offset_rad: -Math.PI / 2, kind: 'ORIENTATION_ONLY' }),
  STRAFE_LEFT: Object.freeze({ clip: 'Walk_Loop', yaw_offset_rad: -Math.PI / 2, kind: 'ROTATED_FORWARD_GAIT' }),
  STRAFE_RIGHT: Object.freeze({ clip: 'Walk_Loop', yaw_offset_rad: Math.PI / 2, kind: 'ROTATED_FORWARD_GAIT' }),
  BACKPEDAL: Object.freeze({ clip: 'Walk_Loop', yaw_offset_rad: Math.PI, kind: 'ROTATED_FORWARD_GAIT' }),
});

const REFERENCE_SPEED_MPS = Object.freeze({ IDLE: 0, WALK: 1.35, JOG: 3.2, RUN: 5.4, SPRINT: 7.8, STOP: 0 });
const finite = value => value !== null && value !== '' && Number.isFinite(Number(value));

export function stripRootTranslationTracks(clip) {
  const clone = clip.clone();
  clone.tracks = clone.tracks.filter(track => {
    const normalized = track.name.toLowerCase();
    return !(normalized.endsWith('root.position') || normalized.endsWith('armature.position'));
  });
  clone.resetDuration();
  return clone;
}

export function clipForMotionState(state, availableNames = Object.values(AUTHORED_CLIP_BINDINGS)) {
  const requested = String(state || 'UNKNOWN').toUpperCase();
  const mapped = AUTHORED_CLIP_BINDINGS[requested] || AUTHORED_CLIP_BINDINGS.IDLE;
  return availableNames.includes(mapped) ? mapped : null;
}

export function playbackRateForMotion(state, speedMps) {
  const requested = String(state || 'UNKNOWN').toUpperCase();
  const reference = REFERENCE_SPEED_MPS[requested] || 0;
  if (!reference || !finite(speedMps)) return 1;
  return THREE.MathUtils.clamp(Number(speedMps) / reference, .72, 1.38);
}

export function directionalPresentation(state, availableNames, allowApproximate = false) {
  const requested = String(state || 'UNKNOWN').toUpperCase();
  const authored = clipForMotionState(requested, availableNames);
  if (Object.hasOwn(AUTHORED_CLIP_BINDINGS, requested) && authored) {
    return Object.freeze({ clip: authored, yaw_offset_rad: 0, provenance: 'AUTHORED', limitation: null });
  }
  const fallback = allowApproximate ? DIRECTIONAL_VISUAL_FALLBACKS[requested] : null;
  if (fallback && availableNames.includes(fallback.clip)) {
    return Object.freeze({
      clip: fallback.clip,
      yaw_offset_rad: fallback.yaw_offset_rad,
      provenance: `APPROXIMATE_${fallback.kind}`,
      limitation: 'Visual fallback only; not reconstructed historical body orientation or directional gait.',
    });
  }
  return Object.freeze({
    clip: availableNames.includes(AUTHORED_CLIP_BINDINGS.IDLE) ? AUTHORED_CLIP_BINDINGS.IDLE : null,
    yaw_offset_rad: 0,
    provenance: 'SAFE_IDLE_FALLBACK',
    limitation: 'No supported authored directional clip is available.',
  });
}

export function contactFromFootSample(sample, previous, deltaSeconds, { contactHeightM = .085, maxVerticalSpeedMps = .5 } = {}) {
  if (!sample || !finite(deltaSeconds) || Number(deltaSeconds) <= 0) return Object.freeze({ stance: false, drift_m: 0, vertical_speed_mps: null });
  const verticalSpeed = previous ? Math.abs(sample.y_m - previous.y_m) / Number(deltaSeconds) : null;
  const stance = sample.y_m <= contactHeightM && (verticalSpeed == null || verticalSpeed <= maxVerticalSpeedMps);
  const drift = stance && previous?.stance
    ? Math.hypot(sample.x_m - previous.x_m, sample.z_m - previous.z_m) : 0;
  return Object.freeze({ stance, drift_m: drift, vertical_speed_mps: verticalSpeed });
}

export function riggedAnimationState(estimate, presentation, clipName, playbackPhase = null, playbackRate = 1, runtime = {}) {
  const supported = Boolean(clipName) && estimate?.reliable === true;
  const approximateDirection = String(runtime.directionProvenance || '').startsWith('APPROXIMATE_');
  return Object.freeze({
    schema_version: 'replay.rigged-animation-state.v1',
    entity_identity: estimate?.entity_id ?? null,
    timestamp_ms: estimate?.timestamp_ms ?? null,
    source_position: estimate?.position ?? null,
    render_root_position: estimate?.position ?? null,
    world_position: estimate?.position ?? null,
    body_heading_rad: estimate?.approximate_body_heading_rad ?? null,
    requested_motion_state: estimate?.motion_state || 'UNKNOWN',
    presentation_motion_state: presentation?.visual_motion_state || estimate?.motion_state || 'UNKNOWN',
    motion_state: estimate?.motion_state || 'UNKNOWN',
    visual_motion_state: presentation?.visual_motion_state || estimate?.motion_state || 'UNKNOWN',
    movement_speed_mps: estimate?.movement_speed_mps ?? null,
    approximate_heading_rad: estimate?.approximate_body_heading_rad ?? null,
    uncertainty: estimate?.uncertainty || 'HIGH',
    unknown_causes: estimate?.unknown_causes || [],
    authored_clip: clipName || AUTHORED_CLIP_BINDINGS.IDLE,
    animation_clip_identifier: clipName || AUTHORED_CLIP_BINDINGS.IDLE,
    playback_phase_0_1: finite(playbackPhase) ? THREE.MathUtils.euclideanModulo(Number(playbackPhase), 1) : null,
    playback_rate: finite(playbackRate) ? Number(playbackRate) : 1,
    motion_speed_mps: estimate?.movement_speed_mps ?? null,
    motion_confidence: estimate?.reliable === true ? 'SUPPORTED' : 'UNCERTAIN',
    tracking_provenance: estimate?.tracking_provenance || 'unknown',
    animation_provenance: approximateDirection
      ? 'licensed_authored_clip_used_as_approximate_directional_visual_fallback'
      : supported ? 'licensed_authored_clip_selected_from_reconstructed_motion' : 'safe_idle_fallback',
    animation_source: 'Quaternius Universal Animation Library Standard · CC0',
    body_motion_provenance: approximateDirection
      ? 'APPROXIMATE_DIRECTIONAL_PRESENTATION_NOT_HISTORICAL_POSE'
      : supported ? 'AUTHORED_CLIP_DRIVEN_BY_RECONSTRUCTED_SPEED' : 'SAFE_IDLE_UNSUPPORTED_OR_UNCERTAIN',
    historical_body_pose_verified: false,
    root_motion_policy: 'SOURCE_TRACKING_OWNS_WORLD_ROOT',
    avatar_quality_level: runtime.qualityLevel || 'HIGH',
    animation_update_interval_frames: runtime.updateIntervalFrames || 1,
    animation_direction_provenance: runtime.directionProvenance || 'AUTHORED_OR_FORWARD_ONLY',
    foot_contact_policy: 'GEOMETRIC_STANCE_DETECTION_WITH_VISUAL_HEIGHT_CORRECTION_NOT_HISTORICAL_CONTACT',
    foot_contact_metrics: runtime.footMetrics || null,
    ik_policy: 'TWO_BONE_IK_NOT_APPLIED',
    limitations: supported
      ? ['Authored body motion is selected from reconstructed speed; it is not recovered historical pose.']
      : ['No supported authored directional motion is asserted; a safe idle presentation is used.'],
  });
}

const materialVariants = new Map();

function sharedMaterial(source, { color = null, opacity = 1 } = {}) {
  const key = `${source.uuid}:${color ?? 'source'}:${opacity}`;
  if (materialVariants.has(key)) return materialVariants.get(key);
  const material = source.clone();
  if (color != null) {
    material.color.setHex(color);
    if (material.emissive) material.emissive.setHex(color).multiplyScalar(.08);
    material.roughness = .66;
    material.metalness = 0;
  }
  material.transparent = opacity < 1;
  material.opacity = opacity;
  material.depthWrite = opacity >= 1;
  materialVariants.set(key, material);
  return material;
}

function prepareCharacter(scene, teamColor) {
  const riggedMeshes = [];
  scene.traverse(object => {
    if (!object.isMesh) return;
    object.castShadow = false;
    object.receiveShadow = true;
    object.userData.avatarPart = true;
    object.userData.riggedMesh = true;
    const sources = Array.isArray(object.material) ? object.material : [object.material];
    const color = /superhero/i.test(object.name) ? teamColor : null;
    const observed = sources.map(material => sharedMaterial(material, { color, opacity: 1 }));
    const inferred = sources.map(material => sharedMaterial(material, { color, opacity: .35 }));
    object.userData.riggedMaterials = { observed, inferred };
    object.material = Array.isArray(object.material) ? observed : observed[0];
    riggedMeshes.push(object);
  });
  const bounds = new THREE.Box3().setFromObject(scene);
  const height = Math.max(.001, bounds.max.y - bounds.min.y);
  const scale = 1.82 / height;
  scene.scale.setScalar(scale);
  const scaledBounds = new THREE.Box3().setFromObject(scene);
  scene.position.y -= scaledBounds.min.y;
  return { scale, initialGroundOffset: scene.position.y, riggedMeshes };
}

export async function loadRiggedLocomotionAssets(paths = RIGGED_ASSET_PATHS) {
  const loader = new GLTFLoader();
  const [character, animationSource] = await Promise.all([
    loader.loadAsync(paths.character),
    loader.loadAsync(paths.animations),
  ]);
  const clips = new Map(animationSource.animations.map(clip => [clip.name, stripRootTranslationTracks(clip)]));
  return Object.freeze({
    characterScene: character.scene,
    clips,
    clipNames: Object.freeze([...clips.keys()]),
    metadata: Object.freeze({
      character_asset: paths.character,
      animation_asset: paths.animations,
      license: 'CC0-1.0',
      source: 'Quaternius',
      root_motion_imported: false,
    }),
  });
}

export function createRiggedCharacter(assets, { teamColor = 0x35a8ff, crossFadeSeconds = .22, allowDirectionalFallback = false } = {}) {
  const root = new THREE.Group();
  root.name = 'rigged-avatar-root';
  root.userData.avatarPart = true;
  const visual = SkeletonUtils.clone(assets.characterScene);
  visual.name = 'rigged-avatar-visual';
  const prepared = prepareCharacter(visual, teamColor);
  root.add(visual);
  const mixer = new THREE.AnimationMixer(visual);
  const actions = new Map();
  for (const [name, clip] of assets.clips) actions.set(name, mixer.clipAction(clip));
  const footBones = [visual.getObjectByName('ball_l'), visual.getObjectByName('ball_r')].filter(Boolean);
  const tmp = new THREE.Vector3();
  const footWorld = [new THREE.Vector3(), new THREE.Vector3()];
  const previousFootSamples = [null, null];
  const footAnchors = [null, null];
  const rootWorldQuaternion = new THREE.Quaternion();
  const correctionWorld = new THREE.Vector3();
  const correctionLocal = new THREE.Vector3();
  let currentAction = null;
  let currentClipName = null;
  let animationState = null;
  let visualGroundCorrection = 0;
  const visualPlanarCorrection = new THREE.Vector2();
  let lastEstimate = null;
  let lastPresentation = null;
  let directionProvenance = 'AUTHORED_OR_FORWARD_ONLY';
  let qualityLevel = 'MEDIUM';
  let inferred = false;
  const footTotals = { frames: 0, stance_frames: 0, drift_m: 0, penetration_m: 0, hover_m: 0 };

  function transitionTo(state, speedMps, estimate = null, presentation = null) {
    const requested = estimate?.reliable === false ? 'UNKNOWN' : state;
    const selection = directionalPresentation(requested, assets.clipNames, allowDirectionalFallback);
    const clipName = selection.clip || AUTHORED_CLIP_BINDINGS.IDLE;
    const nextAction = actions.get(clipName);
    if (!nextAction) return null;
    lastEstimate = estimate;
    lastPresentation = presentation;
    directionProvenance = selection.provenance;
    visual.rotation.y = selection.yaw_offset_rad;
    nextAction.enabled = true;
    nextAction.setEffectiveTimeScale(playbackRateForMotion(requested, speedMps));
    nextAction.setEffectiveWeight(1);
    if (nextAction !== currentAction) {
      nextAction.reset().play();
      if (currentAction) currentAction.crossFadeTo(nextAction, crossFadeSeconds, true);
      currentAction = nextAction;
      currentClipName = clipName;
    }
    animationState = riggedAnimationState(estimate, presentation, clipName, 0, nextAction.getEffectiveTimeScale(), runtimeState());
    return animationState;
  }

  function footMetrics() {
    const n = Math.max(1, footTotals.frames * Math.max(1, footBones.length));
    return Object.freeze({
      stance_frames: footTotals.stance_frames,
      mean_stance_drift_m: footTotals.stance_frames ? footTotals.drift_m / footTotals.stance_frames : 0,
      mean_penetration_m: footTotals.penetration_m / n,
      mean_hover_m: footTotals.hover_m / n,
      correction_y_m: visualGroundCorrection,
      correction_xz_m: { x_m: visualPlanarCorrection.x, z_m: visualPlanarCorrection.y },
      provenance: 'runtime_geometric_diagnostic_not_historical_contact',
    });
  }

  function runtimeState() {
    const interval = QUALITY_UPDATE_INTERVAL[qualityLevel];
    return {
      qualityLevel,
      updateIntervalFrames: Number.isFinite(interval) ? interval : null,
      directionProvenance,
      footMetrics: footMetrics(),
    };
  }

  function update(deltaSeconds, stabilizeFeet = true) {
    mixer.update(Math.max(0, Number(deltaSeconds) || 0));
    if (currentAction) {
      const duration = currentAction.getClip().duration || 1;
      animationState = riggedAnimationState(
        lastEstimate,
        lastPresentation,
        currentClipName,
        currentAction.time / duration,
        currentAction.getEffectiveTimeScale(),
        runtimeState(),
      );
    }
    if (footBones.length < 2) return;
    root.updateMatrixWorld(true);
    const rootWorldY = root.getWorldPosition(tmp).y;
    let lowestFootY = Infinity;
    let contactIndex = -1;
    let contactHeight = Infinity;
    footTotals.frames += 1;
    for (let index = 0; index < footBones.length; index += 1) {
      const position = footBones[index].getWorldPosition(footWorld[index]);
      const sample = { x_m: position.x, y_m: position.y - rootWorldY, z_m: position.z };
      const contact = contactFromFootSample(sample, previousFootSamples[index], deltaSeconds);
      if (contact.stance) {
        footTotals.stance_frames += 1;
        footTotals.drift_m += contact.drift_m;
        if (!previousFootSamples[index]?.stance) footAnchors[index] = position.clone();
        if (sample.y_m < contactHeight) { contactIndex = index; contactHeight = sample.y_m; }
      } else {
        footAnchors[index] = null;
      }
      footTotals.penetration_m += Math.max(0, -sample.y_m);
      footTotals.hover_m += Math.max(0, sample.y_m - .035);
      previousFootSamples[index] = { ...sample, stance: contact.stance };
      lowestFootY = Math.min(lowestFootY, sample.y_m);
    }
    if (!Number.isFinite(lowestFootY)) return;
    const applyContactCorrection = stabilizeFeet && qualityLevel === 'HIGH';
    const desired = applyContactCorrection
      ? THREE.MathUtils.clamp(.005 - lowestFootY, -.07, .07) : 0;
    visualGroundCorrection = THREE.MathUtils.damp(visualGroundCorrection, desired, 18, Math.max(0, deltaSeconds));
    let desiredX = 0;
    let desiredZ = 0;
    const anchor = contactIndex >= 0 ? footAnchors[contactIndex] : null;
    if (applyContactCorrection && anchor) {
      correctionWorld.copy(anchor).sub(footWorld[contactIndex]);
      root.getWorldQuaternion(rootWorldQuaternion).invert();
      correctionLocal.copy(correctionWorld).applyQuaternion(rootWorldQuaternion);
      desiredX = THREE.MathUtils.clamp(visualPlanarCorrection.x + correctionLocal.x, -.08, .08);
      desiredZ = THREE.MathUtils.clamp(visualPlanarCorrection.y + correctionLocal.z, -.08, .08);
    }
    visualPlanarCorrection.x = THREE.MathUtils.damp(visualPlanarCorrection.x, desiredX, 24, Math.max(0, deltaSeconds));
    visualPlanarCorrection.y = THREE.MathUtils.damp(visualPlanarCorrection.y, desiredZ, 24, Math.max(0, deltaSeconds));
    visual.position.x = visualPlanarCorrection.x;
    visual.position.y = prepared.initialGroundOffset + visualGroundCorrection;
    visual.position.z = visualPlanarCorrection.y;
  }

  function setQualityLevel(level) {
    const nextLevel = ['HIGH', 'MEDIUM', 'LOW'].includes(level) ? level : 'LOW';
    if (nextLevel === qualityLevel) return;
    qualityLevel = nextLevel;
    for (const mesh of prepared.riggedMeshes) {
      mesh.castShadow = qualityLevel === 'HIGH';
      mesh.receiveShadow = qualityLevel !== 'LOW';
    }
  }

  function setInferred(next) {
    const nextInferred = Boolean(next);
    if (nextInferred === inferred) return;
    inferred = nextInferred;
    for (const mesh of prepared.riggedMeshes) {
      const variants = mesh.userData.riggedMaterials;
      const selected = inferred ? variants.inferred : variants.observed;
      mesh.material = Array.isArray(mesh.material) ? selected : selected[0];
    }
  }

  function resetFootMetrics() {
    Object.assign(footTotals, { frames: 0, stance_frames: 0, drift_m: 0, penetration_m: 0, hover_m: 0 });
    previousFootSamples.fill(null);
    footAnchors.fill(null);
  }

  transitionTo('IDLE', 0);
  function dispose() {
    mixer.stopAllAction();
    for (const clip of assets.clips.values()) mixer.uncacheClip(clip);
    mixer.uncacheRoot(visual);
  }
  return Object.freeze({
    root,
    visual,
    mixer,
    transitionTo,
    update,
    setQualityLevel,
    setInferred,
    resetFootMetrics,
    dispose,
    get currentClipName() { return currentClipName; },
    get animationState() { return animationState; },
    get footGroundCorrectionM() { return visualGroundCorrection; },
    get footMetrics() { return footMetrics(); },
    get qualityLevel() { return qualityLevel; },
    get inferred() { return inferred; },
  });
}

