import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import {
  advanceGazeAngle, approximateHeadingSuggestion, approximateInitialHeading, assistedLookSuggestion,
  automaticGazeAllowed, crossedDecisionTimestamp, decisionRecord, DEFAULT_EYE_HEIGHT_M,
  DEFAULT_GAZE_CONFIG, firstPersonPose, GAZE_MODES, recommendedFocalPlayer, scenarioQuality,
} from './playerExperience.js';
import {
  createScanningSession, finishScanningSession, historicalOrientationAt, scanningComparison,
  scanningSample, SCANNING_MODES,
} from './scanningExperience.js';
import {
  buildContributionEvidence, buildPlayerAnalysis, createContributionEvent, reviewContributionEvent,
  trainingLaunchContext,
} from './coachAnalytics.js';
import {
  discoverTacticalEventCandidates,
} from './eventCandidateDiscovery.js';
import {
  consolidateEventCandidates, reviewConsolidatedEvent,
} from './eventConsolidation.js';
import {
  advanceBodyHeading, advanceGaitPhase, blendLocomotionPresentation, engineNeutralAnimationState,
  estimateLocomotion, motionStateForSpeed, proceduralPose,
} from './playerLocomotion.js';
import { QUALITY_UPDATE_INTERVAL, avatarQualityForDistance } from './avatarQuality.js';
import { loadFootballAvatars } from './footballAvatar.js';
import { angleDelta, buildFootballMotion, touchPose } from './footballMotion.js';
import { addNet, addStadium, footballMaterial, grassMaterial, shadowMaterial } from './footballStadium.js';
import './cinematic.css';

const ids = [
  'viewport','videoViewport','videoOverlay','sourceVideo','videoLoading','loading','dataBadge','scenarioTitle',
  'syncReadout','mappingReadout','timeReadout','sourceTimeReadout','frameReadout','sourceFrameReadout',
  'visibleVideoReadout','visibleReadout','observedReadout','inferredReadout','missingReadout','rejectedReadout',
  'calibrationReadout','continuityReadout','ballReadout','playButton','prevButton','nextButton','resetButton',
  'speedSelect','timeline','durationReadout','playerSelect','fileInput','inspectName','inspectIdentity','inspectTeam',
  'inspectState','inspectImage','inspectPosition','inspectVelocity','inspectMotion','inspectHeading','inspectUncertainty','inspectCoverage','inspectWarning','sourceNote',
  'toggleIds','toggleCoords','toggleTrails','toggleVelocity','toggleAnimationState','toggleUncertainty','toggleRejected','issueButton','issueCount','issuePanel',
  'closeIssues','issueSummary','issueList','diagnosticChart','scenarioVariant',
  'experienceButton','experiencePanel','closeExperience','experiencePlayerSelect','eyeHeight','eyeHeightReadout',
  'decisionTime','decisionTimeReadout','jumpDecision','resetLook','armDecision','trainingStatus','trainingWarnings',
  'decisionOptions','passTargets','directionTargets','decisionStatus','decisionCount','downloadDecisions','clearDecisions',
  'firstPersonHud','viewModeReadout','gazeModeReadout','gazeModeControls','gazeModeDisclosure','headLookReadout',
  'ballPerspectiveReadout','decisionBanner','decisionBannerText',
  'scanRecordState','lookSensitivity','lookSensitivityReadout','allowPostPauseScan','startScanRecording',
  'stopScanRecording','downloadScanSession','scanRecordSummary','originalScanSummary','trainingScanSummary',
  'scanTimelineChart','scanComparisonBoundary',
  'immersiveButton','exitImmersive','coachButton','coachMode','closeCoach','coachScenario','coachPlayer',
  'coachMapMetric','coachTrajectory','launchTraining','coachWindow','coachObserved','coachInferred',
  'coachMissing','coachDuration','coachBallPairs','coachMapTitle','coachMapSubtitle','coachMoment',
  'coachHeatmap','coachMovementTimeline','coachEvidenceNote','coachScanFile','coachScanChart','coachScanSummary',
  'coachDistance','coachOccupiedCells','coachContributionTimeline','coachContributionSummary','coachEventFilters',
  'coachEvidenceSnapshot','openEvidenceVideo','launchEvidenceTraining','coachTagCategory','coachTagLabel',
  'coachRole','coachInstruction','coachFormation','coachMatchPhase','coachEventDescription','coachTagNote',
  'coachAlternativeDescription','coachAlternativeX','coachAlternativeY','saveCoachTag','coachTagStatus','coachTagList',
  'candidateFilters','candidateTimeline','candidateCorrectionCategory','candidateReviewNote','candidateSummary','candidateList',
  'eventOccurred','eventRelevance','eventEvidenceSufficient','eventCategoryCorrect',
  'continuousVerified','continuousChunks','continuousBall','continuousEvents','continuousReview','continuousTargets','continuousStatusNote',
  'immersiveWarningBadge','locomotionCompare','legacyPanel','legacyViewport','riggedAvatarToggle','avatarStatus','avatarQuality',
];
const ui = Object.fromEntries(ids.map(id => [id, document.getElementById(id)]));
const initialQuery = new URLSearchParams(location.search);
const cinematic = initialQuery.get('cinematic') === '1';
document.body.classList.toggle('cinematic-mode', cinematic);
const debugFacing = initialQuery.has('debug-facing');
let lastFacingLog = -Infinity;
let riggedAvatarsEnabled = initialQuery.has('rigged');
const footballAvatarsEnabled = initialQuery.get('avatars') !== 'simple';
let footballAssets;
let footballRefreshPending = false;
let avatarQualityMode = String(initialQuery.get('avatar-quality') || 'AUTO').toUpperCase();
if (!['AUTO', 'HIGH', 'MEDIUM', 'LOW'].includes(avatarQualityMode)) avatarQualityMode = 'AUTO';
let riggedAssetsPromise = null;
let riggedModulePromise = null;
const riggedControllers = new Map();
const riggedUpdateBudget = new Map();
let riggedAssetLoadMs = null;
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x07110d);
scene.fog = cinematic ? new THREE.FogExp2(0xb5a1a6, .0053) : null;
const camera = new THREE.PerspectiveCamera(48, 1, .05, 400);
camera.position.set(48, 50, 60);
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.outputColorSpace = THREE.SRGBColorSpace;
ui.viewport.prepend(renderer.domElement);
const legacyScene = new THREE.Scene();
legacyScene.background = new THREE.Color(0x07110d);
const legacyRenderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
legacyRenderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
legacyRenderer.outputColorSpace = THREE.SRGBColorSpace;
ui.legacyViewport.append(legacyRenderer.domElement);
legacyScene.add(new THREE.HemisphereLight(0xe8fff6, 0x274a34, 3));
const legacyTurf = new THREE.Mesh(new THREE.PlaneGeometry(105, 68), new THREE.MeshStandardMaterial({ color: 0x287c4b, roughness: 1 }));
legacyTurf.rotation.x = -Math.PI / 2;
legacyScene.add(legacyTurf);
const legacyGrid = new THREE.GridHelper(105, 21, 0xe8fff6, 0x326b4d);
legacyGrid.scale.z = 68 / 105;
legacyGrid.position.y = .015;
legacyScene.add(legacyGrid);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.target.set(0, 0, 0);
controls.maxPolarAngle = Math.PI / 2 - .04;
controls.minDistance = 12;
controls.maxDistance = 150;
scene.add(new THREE.HemisphereLight(0xbdcfff, 0x566040, 1.75));
const sun = new THREE.DirectionalLight(0xffd1a0, 2.6);
sun.position.set(-32, 46, 38);
sun.castShadow = true;
sun.shadow.mapSize.set(1024, 1024);
Object.assign(sun.shadow.camera,{left:-62,right:62,bottom:-47,top:47,far:172});
sun.shadow.normalBias = .035;
scene.add(sun);
addStadium(scene, cinematic);
const softShadow = shadowMaterial();

let scenario = null;
let footballMotion = null;
let scenarioFrameIndices = null;
let originalScenario = null;
let fullScenario = null;
let continuousStatus = null;
let correctedScenario = null;
let cvReliabilityScenario = null;
let audit = null;
let issueTab = 'duplicates';
let playing = false;
let currentMs = 0;
let speed = 1;
let cameraMode = 'tactical';
let selectedId = null;
let eyeHeight = DEFAULT_EYE_HEIGHT_M;
let headYaw = 0;
let headPitch = 0;
let gazeMode = GAZE_MODES.FREE;
let gazeSource = 'manual_free_look';
let manualOverrideUntilMs = 0;
let gazeModeExplicitlyChosen = false;
let gazeStaticCapture = false;
let acceptedGazeSuggestion = null;
let pendingGazeSource = null;
let pendingGazeSinceMs = 0;
let lastGazeUiUpdateAtMs = 0;
let firstPersonHeadingInitializedFor = null;
let lastFirstPersonPosition = null;
let lastThirdPersonTarget = null;
let decisionTimestampMs = 5000;
let decisionArmed = false;
let decisionActive = false;
let decisionStartedAt = null;
let decisionTargetId = null;
let lookDrag = null;
let decisionRecords = [];
let historicalHeadData = null;
let historicalOrientationIndex = new Map();
let scanningSession = null;
let completedScanningSession = null;
let lastScanningSampleAtMs = -Infinity;
let lookSensitivity = 1;
let scanningRecordingStartedAtMs = 0;
let coachAnalysis = null;
let coachSelectedTimeMs = 4800;
let coachScanningSession = null;
let coachTags = [];
let coachEventFilter = 'ALL';
const COACH_EVENTS_STORAGE_KEY = 'replay-coach-contribution-events-v1';
let tacticalCandidateSet = null;
let consolidatedEventSet = null;
let consolidatedEventReviews = [];
let tacticalCandidateFilter = 'ALL';
let pendingSourceEventId = null;
const CONSOLIDATED_REVIEWS_STORAGE_KEY = 'replay-consolidated-event-reviews-v1';
let immersiveDebugState = null;
let videoReady = false;
let lastClock = performance.now();
let performanceWindowStartedAt = performance.now();
let performanceFrameCount = 0;
let performanceFrameTimeTotalMs = 0;
let performanceFrameWorkTotalMs = 0;
let rendererSubmitTotalMs = 0;
let animationUpdateTotalMs = 0;
let animationUpdateSamples = 0;
let renderFrameOrdinal = 0;
let lastOverlayBoxes = [];
const meshes = new Map();
const legacyMeshes = new Map();
const catalog = new Map();
const coverage = new Map();
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
const decisionGuides = new THREE.Group();
const cameraLookMatrix = new THREE.Matrix4();
const desiredCameraQuaternion = new THREE.Quaternion();
scene.add(decisionGuides);
const COLORS = { TEAM_A: 0x27a7ff, TEAM_B: 0xff405b, REFEREE: 0xf4d03f, UNKNOWN: 0x9ba7a1 };
const CSS_COLORS = { TEAM_A: '#35a8ff', TEAM_B: '#ff4e67', REFEREE: '#f4d03f', UNKNOWN: '#b6c1bc' };
const toWorld = (x, y, z = 0) => new THREE.Vector3(x, z, -y);
const formatTime = ms => `00:${(ms / 1000).toFixed(3).padStart(6, '0')}`;
const sourceStartMs = () => Number(scenario?.source?.source_start_timestamp_ms || 0);

function line(points, color = 0xf0fff4, opacity = .92) {
  const finite = points.filter(p => p.length >= 2 && Number.isFinite(p[0]) && Number.isFinite(p[1]));
  const geometry = new THREE.BufferGeometry().setFromPoints(finite.map(p => toWorld(p[0], p[1], .035)));
  return new THREE.Line(geometry, new THREE.LineBasicMaterial({ color, transparent: true, opacity }));
}
const rect = (x1, y1, x2, y2) => [[x1, y1], [x2, y1], [x2, y2], [x1, y2], [x1, y1]];
const arc = (cx, cy, r, a1 = 0, a2 = Math.PI * 2, n = 64) => Array.from({ length: n + 1 }, (_, i) => {
  const angle = a1 + (a2 - a1) * i / n;
  return [cx + Math.cos(angle) * r, cy + Math.sin(angle) * r];
});

let pitchTurf = null;
function buildGoal(x, rotationY) {
  const group = new THREE.Group();
  const material = new THREE.MeshBasicMaterial({ color: 0xf4fff8 });
  const postGeometry = new THREE.CylinderGeometry(.07, .07, 2.44, 10);
  [-3.66, 3.66].forEach(z => {
    const post = new THREE.Mesh(postGeometry, material);
    post.position.set(0, 1.22, z);
    group.add(post);
  });
  const bar = new THREE.Mesh(new THREE.CylinderGeometry(.07, .07, 7.32, 10), material);
  bar.rotation.x = Math.PI / 2;
  bar.position.set(0, 2.44, 0);
  group.add(bar);
  addNet(group, rotationY ? 1 : -1);
  group.position.x = x;
  scene.add(group);
}

function buildPitch() {
  const turf = new THREE.Mesh(new THREE.BoxGeometry(109, .18, 72), grassMaterial());
  pitchTurf = turf;
  turf.position.y = -.11;
  turf.receiveShadow = true;
  scene.add(turf);
  [rect(-52.5, -34, 52.5, 34), [[0, -34], [0, 34]], ...[-1, 1].flatMap(sign => [rect(sign * 52.5, -20.16, sign * 36, 20.16), rect(sign * 52.5, -9.16, sign * 47, 9.16)])].forEach(points => scene.add(line(points)));
  scene.add(line(arc(0, 0, 9.15)));
  scene.add(line(arc(-41.5, 0, 9.15, -.92, .92, 30)));
  scene.add(line(arc(41.5, 0, 9.15, Math.PI - .92, Math.PI + .92, 30)));
  for (const x of [-41.5,0,41.5]) scene.add(line(arc(x,0,.11)));
  for (const x of [-52.5,52.5]) for (const y of [-34,34]) {
    const start = x < 0 ? (y < 0 ? 0 : -Math.PI/2) : (y < 0 ? Math.PI/2 : Math.PI);
    scene.add(line(arc(x,y,1,start,start+Math.PI/2,12)));
  }
  buildGoal(-52.5, 0);
  buildGoal(52.5, Math.PI);
}
buildPitch();

function labelSprite(text, color) {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 64;
  const context = canvas.getContext('2d');
  context.fillStyle = 'rgba(4,10,7,.82)';
  context.fillRect(0, 0, 256, 64);
  context.strokeStyle = color;
  context.lineWidth = 3;
  context.strokeRect(1.5, 1.5, 253, 61);
  context.fillStyle = '#f4fff8';
  context.font = '700 28px ui-monospace, monospace';
  context.textAlign = 'center';
  context.textBaseline = 'middle';
  context.fillText(text, 128, 33);
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(canvas), transparent: true, depthTest: false }));
  sprite.scale.set(3.8, .95, 1);
  sprite.position.y = 3.05;
  sprite.name = 'identity-label';
  return sprite;
}

function updateLabelSprite(sprite, text, color = '#b8ff3d') {
  if (!sprite || sprite.userData.labelText === text) return;
  const canvas = sprite.material.map.image;
  const context = canvas.getContext('2d');
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = 'rgba(4,10,7,.86)'; context.fillRect(0, 0, canvas.width, canvas.height);
  context.strokeStyle = color; context.lineWidth = 3; context.strokeRect(1.5, 1.5, 253, 61);
  context.fillStyle = '#f4fff8'; context.font = '700 25px ui-monospace, monospace';
  context.textAlign = 'center'; context.textBaseline = 'middle'; context.fillText(text, 128, 33);
  sprite.material.map.needsUpdate = true;
  sprite.userData.labelText = text;
}

function limbSegment(name, length, radius, material) {
  const pivot = new THREE.Group();
  pivot.name = `${name}-joint`;
  pivot.userData.avatarPart = true;
  const mesh = new THREE.Mesh(new THREE.CapsuleGeometry(radius, Math.max(.05, length - radius * 2), 5, 8), material);
  mesh.name = name;
  mesh.userData.avatarPart = true;
  mesh.position.y = -length / 2;
  mesh.castShadow = true;
  pivot.add(mesh);
  return pivot;
}

function playerMesh(entity) {
  const group = new THREE.Group();
  const contactShadow = new THREE.Mesh(new THREE.PlaneGeometry(1.38,.95),softShadow);
  contactShadow.rotation.x = -Math.PI/2;
  contactShadow.position.y = .008;
  contactShadow.userData.riggedMesh = true;
  group.add(contactShadow);
  const color = COLORS[entity.team_id] ?? COLORS.UNKNOWN;
  const kit = new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: .12, roughness: .5 });
  const shortsMaterial = new THREE.MeshStandardMaterial({ color: new THREE.Color(color).multiplyScalar(.45), roughness: .65 });
  const skin = new THREE.MeshStandardMaterial({ color: 0xe7b98f, roughness: .72 });
  const sock = new THREE.MeshStandardMaterial({ color: 0xf1f4ee, roughness: .7 });
  const boot = new THREE.MeshStandardMaterial({ color: 0x101714, roughness: .48 });
  const visualRoot = new THREE.Group();
  visualRoot.name = 'articulated-avatar';
  visualRoot.userData.avatarPart = true;
  group.add(visualRoot);
  const pelvis = new THREE.Group();
  pelvis.name = 'pelvis';
  pelvis.userData.avatarPart = true;
  visualRoot.add(pelvis);
  const body = new THREE.Mesh(new THREE.CylinderGeometry(.34, .46, .82, 16), kit);
  body.name = 'avatar-body';
  body.userData.avatarPart = true;
  body.position.y = 1.29;
  body.castShadow = true;
  pelvis.add(body);
  const shorts = new THREE.Mesh(new THREE.BoxGeometry(.72, .28, .42), shortsMaterial);
  shorts.name = 'avatar-shorts'; shorts.userData.avatarPart = true; shorts.position.y = .92; shorts.castShadow = true; pelvis.add(shorts);
  [-.2, .2].forEach((x, index) => {
    const side = index ? 'right' : 'left';
    const hip = limbSegment(`avatar-${side}-thigh`, .42, .105, skin);
    hip.position.set(x, .88, 0);
    const knee = limbSegment(`avatar-${side}-shin`, .42, .09, sock);
    knee.position.y = -.42;
    const foot = new THREE.Mesh(new THREE.BoxGeometry(.18, .12, .34), boot);
    foot.name = `avatar-${side}-foot`;
    foot.userData.avatarPart = true;
    foot.position.set(0, -.42, -.09);
    foot.castShadow = true;
    knee.add(foot);
    hip.add(knee);
    pelvis.add(hip);
    group.userData[`${side}Hip`] = hip;
    group.userData[`${side}Knee`] = knee;
    group.userData[`${side}Foot`] = foot;
  });
  [-.48, .48].forEach((x, index) => {
    const side = index ? 'right' : 'left';
    const shoulder = limbSegment(`avatar-${side}-upper-arm`, .39, .08, kit);
    shoulder.position.set(x, 1.5, 0);
    shoulder.rotation.z = index ? -.12 : .12;
    const elbow = limbSegment(`avatar-${side}-forearm`, .36, .065, skin);
    elbow.position.y = -.39;
    shoulder.add(elbow);
    pelvis.add(shoulder);
    group.userData[`${side}Shoulder`] = shoulder;
  });
  const head = new THREE.Mesh(new THREE.SphereGeometry(.21, 16, 12), skin);
  head.name = 'avatar-head';
  head.userData.avatarPart = true;
  head.position.y = 1.78;
  head.castShadow = true;
  pelvis.add(head);
  const ring = new THREE.Mesh(new THREE.RingGeometry(.7, .86, 32), new THREE.MeshBasicMaterial({ color: 0xb8ff3d, side: THREE.DoubleSide, transparent: true, opacity: 0 }));
  ring.rotation.x = -Math.PI / 2;
  ring.position.y = .03;
  ring.name = 'selection-ring';
  group.add(ring);
  group.add(labelSprite(entity.display_name, CSS_COLORS[entity.team_id] || CSS_COLORS.UNKNOWN));
  const animationLabel = labelSprite('UNKNOWN', '#ffb84d');
  animationLabel.name = 'animation-label';
  animationLabel.position.y = 2.22;
  animationLabel.scale.set(3.1, .78, 1);
  animationLabel.visible = false;
  group.add(animationLabel);
  const uncertaintyRing = new THREE.Mesh(
    new THREE.RingGeometry(.93, 1.05, 32),
    new THREE.MeshBasicMaterial({ color: 0xffb84d, side: THREE.DoubleSide, transparent: true, opacity: .85 }),
  );
  uncertaintyRing.name = 'uncertainty-ring';
  uncertaintyRing.rotation.x = -Math.PI / 2;
  uncertaintyRing.position.y = .035;
  uncertaintyRing.visible = false;
  group.add(uncertaintyRing);
  const velocity = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 2.4, 0), 2, 0xb8ff3d, .35, .2);
  velocity.name = 'velocity-arrow';
  group.add(velocity);
  group.userData.entityId = entity.entity_id;
  group.userData.visualRoot = visualRoot;
  group.userData.pelvis = pelvis;
  group.userData.bodyHeading = null;
  group.userData.gaitPhase = 0;
  group.userData.lastScenarioMs = null;
  group.userData.lastEstimate = null;
  group.userData.presentation = null;
  group.userData.lastRootPosition = null;
  group.userData.animationState = null;
  group.visible = false;
  scene.add(group);
  if (riggedAvatarsEnabled) ensureRiggedAvatar(group, entity);
  if (footballAvatarsEnabled) {
    footballAssets ??= loadFootballAvatars().catch(error => {
      console.error('Football avatar load failed', error);
      return null;
    });
    footballAssets.then(createAvatar => {
      if (!createAvatar || meshes.get(entity.entity_id) !== group) return;
      const avatar = createAvatar(entity.team_id);
      avatar.root.visible = false;
      group.userData.footballAvatar = avatar;
      group.add(avatar.root);
      if (!footballRefreshPending) {
        footballRefreshPending = true;
        requestAnimationFrame(() => {
          footballRefreshPending = false;
          updateScene();
        });
      }
    });
  }
  return group;
}

async function ensureRiggedAvatar(host, entity) {
  if (!entity || riggedControllers.has(entity.entity_id)) return riggedControllers.get(entity?.entity_id) || null;
  ui.avatarStatus.textContent = 'RIG LOADING';
  ui.avatarStatus.dataset.state = 'loading';
  try {
    riggedModulePromise ||= import('./riggedLocomotion.js');
    const riggedModule = await riggedModulePromise;
    if (!riggedAssetsPromise) {
      const loadStartedAt = performance.now();
      riggedAssetsPromise = riggedModule.loadRiggedLocomotionAssets().then(assets => {
        riggedAssetLoadMs = performance.now() - loadStartedAt;
        return assets;
      });
    }
    const assets = await riggedAssetsPromise;
    if (meshes.get(entity.entity_id) !== host) return null;
    const controller = riggedModule.createRiggedCharacter(assets, { teamColor: COLORS[entity.team_id] ?? COLORS.UNKNOWN });
    controller.root.visible = false;
    host.add(controller.root);
    riggedControllers.set(entity.entity_id, controller);
    riggedUpdateBudget.set(entity.entity_id, { elapsedSeconds: 0 });
    ui.avatarStatus.textContent = `AUTHORED RIG · ${assets.clipNames.length} CLIPS`;
    ui.avatarStatus.dataset.state = 'ready';
    updateScene();
    return controller;
  } catch (error) {
    ui.avatarStatus.textContent = 'RIG LOAD FAILED';
    ui.avatarStatus.dataset.state = 'error';
    console.error('Rigged avatar load failed', error);
    return null;
  }
}

function setRiggedAvatarsEnabled(enabled) {
  riggedAvatarsEnabled = Boolean(enabled);
  ui.riggedAvatarToggle.classList.toggle('active', riggedAvatarsEnabled);
  ui.riggedAvatarToggle.setAttribute('aria-pressed', String(riggedAvatarsEnabled));
  ui.riggedAvatarToggle.textContent = riggedAvatarsEnabled ? 'Rigged avatars on' : 'Rigged avatars off';
  if (riggedAvatarsEnabled) meshes.forEach((host, id) => ensureRiggedAvatar(host, catalog.get(id)));
  else ui.avatarStatus.textContent = 'PROCEDURAL BASELINE';
  updateScene();
}

function legacyPlayerMesh(entity) {
  const color = COLORS[entity.team_id] ?? COLORS.UNKNOWN;
  const mesh = new THREE.Mesh(
    new THREE.CylinderGeometry(.34, .44, 1.75, 10),
    new THREE.MeshStandardMaterial({ color, roughness: .62 }),
  );
  mesh.position.y = .875;
  mesh.visible = false;
  legacyScene.add(mesh);
  return mesh;
}

let ballMesh = null;
let ballHalo = null;
let pitchTrail = null;
let ballTrajectory = null;
const rejectedBallMarkers = new THREE.Group();
scene.add(rejectedBallMarkers);
function createEntities() {
  meshes.forEach(mesh => {
    mesh.userData.footballAvatar?.dispose();
    scene.remove(mesh);
  });
  meshes.clear();
  riggedControllers.forEach(controller => controller.dispose());
  riggedControllers.clear();
  riggedUpdateBudget.clear();
  legacyMeshes.forEach(mesh => legacyScene.remove(mesh));
  legacyMeshes.clear();
  catalog.clear();
  coverage.clear();
  ui.playerSelect.innerHTML = '<option value="">Select tracker…</option>';
  ui.experiencePlayerSelect.innerHTML = '<option value="">Select tracker…</option>';
  ui.coachPlayer.innerHTML = '<option value="">Select tracker…</option>';
  scenario.entities.forEach(entity => {
    catalog.set(entity.entity_id, entity);
    meshes.set(entity.entity_id, playerMesh(entity));
    legacyMeshes.set(entity.entity_id, legacyPlayerMesh(entity));
    const count = scenario.frames.filter(frame => frame.entities.some(sample => sample.entity_id === entity.entity_id)).length;
    coverage.set(entity.entity_id, count);
    const option = document.createElement('option');
    option.value = entity.entity_id;
    option.textContent = `${entity.display_name} · ${entity.team_id}`;
    ui.playerSelect.appendChild(option);
    ui.experiencePlayerSelect.appendChild(option.cloneNode(true));
    if (entity.role !== 'referee') ui.coachPlayer.appendChild(option.cloneNode(true));
  });
  if (!ballMesh) {
  ballMesh = new THREE.Mesh(
    new THREE.SphereGeometry(.13, 28, 20), footballMaterial(),
  );
  ballMesh.castShadow = true;
  ballMesh.visible = false;
  scene.add(ballMesh);
  ballHalo = new THREE.Mesh(
    new THREE.PlaneGeometry(.66,.56), softShadow.clone(),
  );
  ballHalo.rotation.x = -Math.PI / 2;
  ballHalo.visible = false;
  scene.add(ballHalo);
  }
  if (pitchTrail) scene.remove(pitchTrail);
  pitchTrail = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0xb8ff3d, transparent: true, opacity: .9 }));
  scene.add(pitchTrail);
  if (ballTrajectory) scene.remove(ballTrajectory);
  ballTrajectory = new THREE.LineSegments(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: 0x42e8ff, transparent: true, opacity: .85 }));
  scene.add(ballTrajectory);
}

const sampleMap = frame => new Map(frame.entities.map(sample => [sample.entity_id, sample]));
function framePair(ms) {
  const frames = scenario.frames;
  if (ms <= frames[0].scenario_time_ms) return [frames[0], frames[0], 0];
  if (ms >= frames.at(-1).scenario_time_ms) return [frames.at(-1), frames.at(-1), 0];
  let low = 0;
  let high = frames.length - 1;
  while (low + 1 < high) {
    const middle = (low + high) >> 1;
    if (frames[middle].scenario_time_ms <= ms) low = middle;
    else high = middle;
  }
  const a = frames[low];
  const b = frames[high];
  return [a, b, (ms - a.scenario_time_ms) / (b.scenario_time_ms - a.scenario_time_ms)];
}

function resolvedSample(id, a, b, alpha) {
  const sa = a.get(id);
  const sb = b.get(id);
  if (alpha < 1e-6 && sa) return { ...sa, render_state: sa.observation_state };
  if (1 - alpha < 1e-6 && sb) return { ...sb, render_state: sb.observation_state };
  const maximumGap = scenario.interpolation_policy.maximum_gap_ms;
  if (!sa || !sb || sa.observation_state !== 'observed' || sb.observation_state !== 'observed' || Math.abs(sb.source_frame_id - sa.source_frame_id) * 1000 / scenario.nominal_fps > maximumGap) return null;
  const mix = (u, v) => u + (v - u) * alpha;
  return { ...sa, x_m: mix(sa.x_m, sb.x_m), y_m: mix(sa.y_m, sb.y_m), velocity_x_mps: sa.velocity_x_mps ?? sb.velocity_x_mps, velocity_y_mps: sa.velocity_y_mps ?? sb.velocity_y_mps, render_state: 'interpolated_from_observed' };
}

function nearestFrame(a, b, alpha) {
  return alpha < .5 ? a : b;
}

function suspiciousEntities(frameId) {
  const ids = new Set();
  if (!audit) return ids;
  audit.movement_anomalies.forEach(issue => {
    if (frameId >= issue.from_frame && frameId <= issue.to_frame) ids.add(issue.entity_id);
  });
  audit.duplicate_pairs.forEach(issue => {
    if (frameId >= issue.first_overlap_frame && frameId <= issue.last_overlap_frame) issue.entity_ids.forEach(id => ids.add(id));
  });
  return ids;
}

function identityAmbiguousEntities(frameId) {
  const ids = new Set();
  if (!audit) return ids;
  audit.duplicate_pairs
    .filter(issue => issue.decision === 'A_same_physical_player_duplicate_records'
      && frameId >= issue.first_overlap_frame && frameId <= issue.last_overlap_frame)
    .forEach(issue => issue.entity_ids.forEach(id => ids.add(id)));
  return ids;
}

function updatePitchTrail(frame) {
  if (!selectedId || !ui.toggleTrails.checked) {
    pitchTrail.visible = false;
    return;
  }
  const segments = [];
  let previous = null;
  for (const candidate of scenario.frames) {
    if (candidate.frame_id > frame.frame_id || candidate.source_timestamp_ms < frame.source_timestamp_ms - 2500) continue;
    const sample = candidate.entities.find(item => item.entity_id === selectedId && item.observation_state === 'observed');
    if (sample && previous && candidate.source_timestamp_ms - previous.timestamp <= scenario.interpolation_policy.maximum_gap_ms) {
      segments.push(toWorld(previous.sample.x_m, previous.sample.y_m, .08), toWorld(sample.x_m, sample.y_m, .08));
    }
    previous = sample ? { sample, timestamp: candidate.source_timestamp_ms } : null;
  }
  pitchTrail.geometry.dispose();
  pitchTrail.geometry = new THREE.BufferGeometry().setFromPoints(segments);
  pitchTrail.visible = segments.length > 0;
}

function updateBallTrajectory(frame) {
  const segments = [];
  let previous = null;
  for (const candidate of scenario.frames) {
    if (candidate.frame_id > frame.frame_id || candidate.source_timestamp_ms < frame.source_timestamp_ms - 2000) continue;
    const state = String(candidate.ball?.reliability_state || candidate.ball?.observation_state || candidate.ball_reliability_state || 'MISSING').toUpperCase();
    const ball = ['UNKNOWN', 'MISSING', 'REJECTED_FALSE_POSITIVE'].includes(state) ? null : candidate.ball;
    if (ball && previous && candidate.source_timestamp_ms - previous.timestamp <= scenario.interpolation_policy.maximum_gap_ms) {
      segments.push(toWorld(previous.ball.x_m, previous.ball.y_m, .25), toWorld(ball.x_m, ball.y_m, .25));
    }
    previous = ball ? { ball, timestamp: candidate.source_timestamp_ms } : null;
  }
  ballTrajectory.geometry.dispose();
  ballTrajectory.geometry = new THREE.BufferGeometry().setFromPoints(segments);
  ballTrajectory.visible = segments.length > 0;
}

function updateScene() {
  if (!scenario) return;
  const [frameA, frameB, alpha] = framePair(currentMs);
  const mapA = sampleMap(frameA);
  const mapB = sampleMap(frameB);
  const frame = nearestFrame(frameA, frameB, alpha);
  const suspicious = suspiciousEntities(frame.frame_id);
  const identityAmbiguous = identityAmbiguousEntities(frame.frame_id);
  const touch = footballMotion?.touchAt(currentMs);
  const facingErrors = [];
  let visible = 0;
  meshes.forEach((mesh, id) => {
    const sample = resolvedSample(id, mapA, mapB, alpha);
    const legacyMesh = legacyMeshes.get(id);
    mesh.userData.sample = sample;
    mesh.visible = Boolean(sample);
    legacyMesh.visible = Boolean(sample);
    if (!sample) return;
    visible += 1;
    mesh.position.copy(toWorld(sample.x_m, sample.y_m));
    const inferred = sample.render_state === 'inferred';
    mesh.traverse(child => {
      if (child.userData.avatarPart) child.visible = !(cameraMode === 'first' && id === selectedId);
      if (child.material && !child.userData.riggedMesh && !['selection-ring', 'identity-label', 'animation-label', 'uncertainty-ring'].includes(child.name)) {
        child.material.transparent = inferred;
        child.material.opacity = inferred ? .35 : 1;
      }
    });
    const riggedController = riggedControllers.get(id);
    const selectedMesh = meshes.get(selectedId);
    const priorityAnchor = selectedMesh?.visible ? selectedMesh.position : camera.position;
    const focal = id === selectedId;
    const priorityDistance = Math.hypot(mesh.position.x - priorityAnchor.x, mesh.position.z - priorityAnchor.z);
    const quality = riggedController
      ? avatarQualityForDistance(priorityDistance, riggedController.qualityLevel, { mode: avatarQualityMode, focal })
      : 'LOW';
    riggedController?.setQualityLevel(quality);
    riggedController?.setInferred(inferred);
    const focalHidden = cameraMode === 'first' && id === selectedId;
    const showRigged = riggedAvatarsEnabled && !focalHidden;
    const footballAvatar = mesh.userData.footballAvatar;
    const showFootballAvatar = Boolean(footballAvatar) && !riggedAvatarsEnabled && !focalHidden;
    mesh.userData.visualRoot.visible = !riggedAvatarsEnabled && !showFootballAvatar && !focalHidden;
    if (footballAvatar) footballAvatar.root.visible = showFootballAvatar;
    if (riggedController) riggedController.root.visible = showRigged;
    const ring = mesh.getObjectByName('selection-ring');
    ring.material.color.setHex(id === decisionTargetId ? 0x42e8ff : (id === selectedId ? 0xb8ff3d : 0xffb84d));
    ring.material.opacity = cinematic ? 0 : id === decisionTargetId || id === selectedId ? 1 : (suspicious.has(id) ? .8 : 0);
    mesh.getObjectByName('identity-label').visible = !cinematic && ui.toggleIds.checked;
    const arrow = mesh.getObjectByName('velocity-arrow');
    const vx = sample.velocity_x_mps;
    const vy = sample.velocity_y_mps;
    const magnitude = vx == null || vy == null ? 0 : Math.hypot(vx, vy);
    const previousMs = mesh.userData.lastScenarioMs;
    const elapsedSeconds = previousMs == null ? 0 : Math.max(0, (currentMs - previousMs) / 1000);
    const timelineReset = previousMs != null && (currentMs < previousMs || elapsedSeconds > .5);
    if (timelineReset) {
      mesh.userData.gaitPhase = 0;
      mesh.userData.lastEstimate = null;
      mesh.userData.presentation = null;
      mesh.userData.lastRootPosition = null;
    }
    const estimate = estimateLocomotion(sample, {
      timestampMs: currentMs,
      previousTimestampMs: timelineReset ? null : previousMs,
      previousEstimate: timelineReset ? null : mesh.userData.lastEstimate,
      previousSample: timelineReset ? null : mesh.userData.previousSample,
      calibrationReliable: frame.calibration_status === 'homography_present' && Boolean(frame.homography_image_to_pitch),
      identityAmbiguous: identityAmbiguous.has(id),
    });
    const headingDelta = Math.min(.1, elapsedSeconds || 1 / 60);
    const movement = footballMotion.sampleHeading(id, scenarioFrameIndices.get(frame), sample, mesh.userData.bodyHeading);
    const action = touch?.id === id && !inferred ? touch : null;
    const contactHeading = action && movement.rawSpeed < 1
      ? currentMs < action.at ? action.approach : action.exitHeading
      : movement.heading;
    let heading = advanceBodyHeading(timelineReset ? null : mesh.userData.bodyHeading,
      contactHeading, headingDelta, 12);
    if (movement.rawSpeed > 1) {
      const difference = angleDelta(heading, movement.raw);
      heading = movement.raw + THREE.MathUtils.clamp(difference, -.50, .50);
      if (debugFacing && !inferred) facingErrors.push({ id, degrees: Math.abs(angleDelta(heading, movement.raw))*180/Math.PI, speed: movement.rawSpeed });
    }
    mesh.userData.bodyHeading = heading;
    mesh.rotation.y = mesh.userData.bodyHeading;
    const presentation = blendLocomotionPresentation(mesh.userData.presentation, estimate, Math.min(.1, elapsedSeconds));
    const contactScale = action?.kind === 'receive' ? .62 : 1;
    const travelSpeed = movement.rawSpeed >= .3 ? (estimate.reliable ? movement.rawSpeed : presentation.visual_speed_mps) * contactScale : 0;
    const visualEstimate = {
      ...estimate,
      reliable: travelSpeed >= .3,
      movement_speed_mps: travelSpeed,
      motion_state: motionStateForSpeed(travelSpeed, true),
    };
    const gait = {
      stride_length_m: presentation.visual_stride_length_m,
      cadence_hz: travelSpeed < .3 ? 0 : Math.min(3.2, travelSpeed / Math.max(.9, presentation.visual_stride_length_m)),
      limb_amplitude_rad: travelSpeed < .3 ? 0 : THREE.MathUtils.clamp(.22 + travelSpeed * .11,.22,.94),
    };
    const groundDistance = gait.cadence_hz * gait.stride_length_m * Math.min(.10, elapsedSeconds);
    mesh.userData.gaitPhase = advanceGaitPhase(mesh.userData.gaitPhase, groundDistance, gait);
    const running = proceduralPose(visualEstimate, mesh.userData.gaitPhase, gait);
    const cycle = { ...running, left_knee_rad: -running.left_knee_rad,
      right_knee_rad: -running.right_knee_rad, torso_lean_rad: -running.torso_lean_rad };
    const body = action ? touchPose(cycle, action, currentMs) : cycle;
    const pose = { ...body, spine_rad: body.torso_lean_rad * .15,
      left_elbow_rad: gait.cadence_hz ? -.28 + body.left_shoulder_rad * .34 : -.10,
      right_elbow_rad: gait.cadence_hz ? -.28 + body.right_shoulder_rad * .34 : -.10 };
    if (showFootballAvatar) {
      footballAvatar.root.traverse(child => {
        if (child.isSkinnedMesh) child.castShadow = !inferred && focal && cameraMode !== 'tactical';
      });
      footballAvatar.applyPose(pose, inferred);
    }
    mesh.userData.leftHip.rotation.x = pose.left_hip_rad;
    mesh.userData.rightHip.rotation.x = pose.right_hip_rad;
    mesh.userData.leftKnee.rotation.x = pose.left_knee_rad;
    mesh.userData.rightKnee.rotation.x = pose.right_knee_rad;
    mesh.userData.leftShoulder.rotation.x = pose.left_shoulder_rad;
    mesh.userData.rightShoulder.rotation.x = pose.right_shoulder_rad;
    mesh.userData.leftFoot.rotation.x = pose.left_ankle_rad;
    mesh.userData.rightFoot.rotation.x = pose.right_ankle_rad;
    mesh.userData.leftFoot.position.z = -.09 + pose.left_foot_offset_z_m;
    mesh.userData.rightFoot.position.z = -.09 + pose.right_foot_offset_z_m;
    mesh.userData.pelvis.rotation.x = pose.torso_lean_rad;
    mesh.userData.visualRoot.position.y = .025 + pose.body_bob_m;
    mesh.userData.animationState = engineNeutralAnimationState(estimate, mesh.userData.bodyHeading, presentation, pose);
    if (riggedController && riggedAvatarsEnabled) {
      mesh.userData.animationState = riggedController.transitionTo(
        presentation.visual_motion_state,
        presentation.visual_speed_mps,
        estimate,
        presentation,
      );
    }
    const animationLabel = mesh.getObjectByName('animation-label');
    const animationStateText = presentation.visual_motion_state === estimate.motion_state
      ? estimate.motion_state : `${estimate.motion_state} → ${presentation.visual_motion_state}`;
    updateLabelSprite(animationLabel, animationStateText, estimate.reliable ? '#b8ff3d' : '#ffb84d');
    animationLabel.visible = !cinematic && ui.toggleAnimationState.checked && !(cameraMode === 'first' && id === selectedId);
    const uncertaintyRing = mesh.getObjectByName('uncertainty-ring');
    uncertaintyRing.visible = !cinematic && ui.toggleUncertainty.checked && estimate.uncertainty !== 'LOW';
    uncertaintyRing.material.color.setHex(estimate.uncertainty === 'HIGH' ? 0xff4e67 : 0xffb84d);
    mesh.userData.lastEstimate = estimate;
    mesh.userData.presentation = presentation;
    mesh.userData.previousSample = sample;
    mesh.userData.lastScenarioMs = currentMs;
    mesh.userData.rootPositionErrorM = Math.hypot(mesh.position.x - sample.x_m, -mesh.position.z - sample.y_m);
    legacyMesh.position.set(sample.x_m, .875, -sample.y_m);
    legacyMesh.rotation.y = heading;
    arrow.visible = !cinematic && ui.toggleVelocity.checked && magnitude > .05;
    if (arrow.visible) {
      arrow.setDirection(new THREE.Vector3(vx, 0, -vy).normalize());
      arrow.setLength(Math.min(5, .5 + magnitude * .3), .35, .2);
    }
  });
  if (facingErrors.length) {
    const max = Math.max(...facingErrors.map(entry => entry.degrees));
    ui.viewport.dataset.maxFacingErrorDeg = max.toFixed(2);
    if (performance.now() - lastFacingLog >= 1000) {
      console.info('[football facing]', { scenarioMs: currentMs, maxDegrees: max, samples: facingErrors });
      lastFacingLog = performance.now();
    }
  }
  ui.viewport.dataset.riggedAvatarCount = String([...riggedControllers.values()].filter(controller => controller.root.visible).length);
  const qualityCounts = { HIGH: 0, MEDIUM: 0, LOW: 0 };
  riggedControllers.forEach(controller => { qualityCounts[controller.qualityLevel] += 1; });
  ui.viewport.dataset.avatarQualityMode = avatarQualityMode;
  ui.viewport.dataset.avatarQualityHigh = String(qualityCounts.HIGH);
  ui.viewport.dataset.avatarQualityMedium = String(qualityCounts.MEDIUM);
  ui.viewport.dataset.avatarQualityLow = String(qualityCounts.LOW);
  ui.viewport.dataset.maxRootErrorM = Math.max(0, ...[...meshes.values()].map(mesh => Number(mesh.userData.rootPositionErrorM) || 0)).toFixed(6);
  const ballA = frameA.ball;
  const ballB = frameB.ball;
  let ball = null;
  if (alpha < 1e-6) ball = ballA;
  else if (1 - alpha < 1e-6) ball = ballB;
  else if (ballA && ballB && ballA.observation_state === 'observed' && ballB.observation_state === 'observed' && frameB.scenario_time_ms - frameA.scenario_time_ms <= scenario.interpolation_policy.maximum_gap_ms) {
    const mix = (u, v) => u + (v - u) * alpha;
    ball = { ...ballA, x_m: mix(ballA.x_m, ballB.x_m), y_m: mix(ballA.y_m, ballB.y_m), z_m: mix(ballA.z_m, ballB.z_m), observation_state: 'interpolated_from_observed' };
  }
  const ballState = String(ball?.reliability_state || ball?.observation_state || frame.ball_reliability_state || 'MISSING').toUpperCase();
  const supportedBall = Boolean(ball) && !['UNKNOWN', 'MISSING', 'REJECTED_FALSE_POSITIVE'].includes(ballState);
  ballMesh.visible = supportedBall;
  ballHalo.visible = supportedBall;
  if (supportedBall) {
    // Ground-plane projections do not independently establish airborne ball height.
    const height = ball.height_verified === true && Number.isFinite(ball.z_m)
      ? Math.max(0, ball.z_m) : footballMotion.heightAt(currentMs);
    ballMesh.position.copy(toWorld(ball.x_m, ball.y_m, .135 + height));
    if (touch?.kind === 'receive' && currentMs >= touch.at && currentMs < touch.at + 300) {
      const owner = meshes.get(touch.id);
      const toe = owner?.visible && owner.userData.footballAvatar?.footPosition(touch.foot, new THREE.Vector3());
      if (toe && toe.distanceTo(ballMesh.position) < 1.8) {
        toe.y = .135;
        const phase = (currentMs - touch.at) / 300;
        const weight = THREE.MathUtils.smoothstep(phase, 0, .2) * (1 - THREE.MathUtils.smoothstep(phase, .66, 1));
        ballMesh.position.lerp(toe, weight);
      }
    }
    ballHalo.position.set(ballMesh.position.x,.016,ballMesh.position.z);
    ballHalo.scale.setScalar(1 + height * .24);
    ballHalo.material.opacity = .72 / (1 + height * .33);
    const [rollX,rollZ] = footballMotion.rollAt(scenarioFrameIndices.get(frameA),scenarioFrameIndices.get(frameB),alpha);
    ballMesh.rotation.set(rollX, 0, rollZ);
  }
  rejectedBallMarkers.children.forEach(marker => { marker.geometry.dispose(); marker.material.dispose(); });
  rejectedBallMarkers.clear();
  if (!cinematic && ui.toggleRejected.checked) {
    (frame.rejected_ball_candidates || []).forEach(candidate => {
      if (candidate.projected_x_m == null || candidate.projected_y_m == null) return;
      const marker = new THREE.Mesh(
        new THREE.RingGeometry(.28, .48, 24),
        new THREE.MeshBasicMaterial({ color: 0xff3e51, side: THREE.DoubleSide, transparent: true, opacity: .9 }),
      );
      marker.rotation.x = -Math.PI / 2;
      marker.position.copy(toWorld(candidate.projected_x_m, candidate.projected_y_m, .06));
      rejectedBallMarkers.add(marker);
    });
  }
  if (!cinematic) {
    updatePitchTrail(frame);
    updateBallTrajectory(frame);
  }
  updateDashboard(frame, visible, ball);
  drawVideoOverlay(frame);
  updateInspector();
  updatePlayerExperience(frame);
}

function updateDashboard(frame, visible, ball) {
  const observed = frame.entities.filter(sample => sample.observation_state === 'observed').length;
  const inferred = frame.entities.length - observed;
  const visibleInVideo = frame.entities.filter(sample => sample.image_bbox).length + (frame.rejected_observations || []).filter(item => item.image_bbox).length;
  const totalSlots = scenario.frames.length * scenario.entities.length;
  const presentSlots = scenario.frames.reduce((sum, item) => sum + item.entities.length, 0);
  ui.visibleVideoReadout.textContent = `${visibleInVideo} DETECTIONS`;
  ui.visibleReadout.textContent = `${visible}/${scenario.entities.length}`;
  ui.observedReadout.textContent = observed;
  ui.inferredReadout.textContent = inferred;
  ui.missingReadout.textContent = frame.missing_entity_ids.length;
  ui.rejectedReadout.textContent = frame.rejected_source_entities + (frame.rejected_ball_candidates || []).length;
  ui.calibrationReadout.textContent = frame.calibration_status === 'homography_present' ? 'H PRESENT' : 'MISSING';
  ui.continuityReadout.textContent = `${(100 * presentSlots / totalSlots).toFixed(1)}%`;
  ui.ballReadout.textContent = ball
    ? (ball.reliability_state || ball.observation_state).toUpperCase()
    : (frame.ball_reliability_state || 'MISSING').toUpperCase();
  ui.timeReadout.textContent = formatTime(currentMs);
  ui.sourceTimeReadout.textContent = `source ${formatTime(sourceStartMs() + currentMs)}`;
  ui.frameReadout.textContent = `FRAME ${frame.frame_id}`;
  ui.sourceFrameReadout.textContent = `FRAME ${frame.frame_id}`;
  ui.timeline.value = currentMs / 1000;
}

function overlayTransform() {
  const width = ui.videoViewport.clientWidth;
  const height = ui.videoViewport.clientHeight;
  const source = scenario.source.video || {};
  const sourceWidth = source.width || 1920;
  const sourceHeight = source.height || 1080;
  const scale = Math.min(width / sourceWidth, height / sourceHeight);
  return { width, height, sourceWidth, sourceHeight, scale, offsetX: (width - sourceWidth * scale) / 2, offsetY: (height - sourceHeight * scale) / 2 };
}

function drawVideoOverlay(frame) {
  const canvas = ui.videoOverlay;
  const transform = overlayTransform();
  const dpr = Math.min(devicePixelRatio, 2);
  if (canvas.width !== Math.round(transform.width * dpr) || canvas.height !== Math.round(transform.height * dpr)) {
    canvas.width = Math.round(transform.width * dpr);
    canvas.height = Math.round(transform.height * dpr);
  }
  const context = canvas.getContext('2d');
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
  context.clearRect(0, 0, transform.width, transform.height);
  lastOverlayBoxes = [];
  const sx = value => transform.offsetX + value * transform.scale;
  const sy = value => transform.offsetY + value * transform.scale;
  const suspicious = suspiciousEntities(frame.frame_id);

  const ballTrail = scenario.frames
    .filter(candidate => candidate.frame_id <= frame.frame_id && candidate.source_timestamp_ms >= frame.source_timestamp_ms - 2000)
    .map(candidate => candidate.ball?.image_center || null);
  context.strokeStyle = '#42e8ff';
  context.lineWidth = 2;
  context.beginPath();
  let ballTrailActive = false;
  ballTrail.forEach(point => {
    if (!point) { ballTrailActive = false; return; }
    if (!ballTrailActive) context.moveTo(sx(point[0]), sy(point[1]));
    else context.lineTo(sx(point[0]), sy(point[1]));
    ballTrailActive = true;
  });
  context.stroke();

  if (selectedId && ui.toggleTrails.checked) {
    const trail = [];
    for (const candidate of scenario.frames) {
      if (candidate.frame_id > frame.frame_id || candidate.source_timestamp_ms < frame.source_timestamp_ms - 2500) continue;
      const sample = candidate.entities.find(item => item.entity_id === selectedId && item.observation_state === 'observed' && item.image_anchor_point);
      trail.push(sample ? sample.image_anchor_point : null);
    }
    context.strokeStyle = '#b8ff3d';
    context.lineWidth = 2;
    context.beginPath();
    let active = false;
    trail.forEach(point => {
      if (!point) { active = false; return; }
      if (!active) context.moveTo(sx(point[0]), sy(point[1]));
      else context.lineTo(sx(point[0]), sy(point[1]));
      active = true;
    });
    context.stroke();
  }

  frame.entities.forEach(sample => {
    if (!sample.image_bbox) return;
    const entity = catalog.get(sample.entity_id);
    const box = sample.image_bbox;
    const x = sx(box.x1);
    const y = sy(box.y1);
    const width = (box.x2 - box.x1) * transform.scale;
    const height = (box.y2 - box.y1) * transform.scale;
    const selected = sample.entity_id === selectedId;
    context.strokeStyle = selected ? '#b8ff3d' : (suspicious.has(sample.entity_id) ? '#ffb84d' : (CSS_COLORS[entity?.team_id] || '#dce9e2'));
    context.lineWidth = selected ? 3 : 1.5;
    context.setLineDash(sample.observation_state === 'inferred' ? [6, 4] : []);
    context.strokeRect(x, y, width, height);
    context.setLineDash([]);
    if (ui.toggleIds.checked || selected) {
      const label = [entity?.display_name || sample.entity_id];
      if (ui.toggleCoords.checked) label.push(`${sample.x_m.toFixed(1)}, ${sample.y_m.toFixed(1)}m`);
      context.font = '600 10px ui-monospace, monospace';
      const text = label.join(' · ');
      const textWidth = context.measureText(text).width + 8;
      context.fillStyle = selected ? '#b8ff3d' : 'rgba(4,10,7,.86)';
      context.fillRect(x, Math.max(0, y - 16), textWidth, 15);
      context.fillStyle = selected ? '#071008' : '#f2fff7';
      context.fillText(text, x + 4, Math.max(11, y - 5));
    }
    if (ui.toggleVelocity.checked && sample.image_anchor_point && sample.velocity_x_mps != null) {
      context.fillStyle = '#b8ff3d';
      context.beginPath();
      context.arc(sx(sample.image_anchor_point[0]), sy(sample.image_anchor_point[1]), 2.5, 0, Math.PI * 2);
      context.fill();
    }
    lastOverlayBoxes.push({ entityId: sample.entity_id, x, y, width, height });
  });

  if (ui.toggleRejected.checked) {
    (frame.rejected_observations || []).forEach(item => {
      if (!item.image_bbox) return;
      const box = item.image_bbox;
      const x = sx(box.x1);
      const y = sy(box.y1);
      const width = (box.x2 - box.x1) * transform.scale;
      const height = (box.y2 - box.y1) * transform.scale;
      context.strokeStyle = '#ffb84d';
      context.lineWidth = 1.5;
      context.setLineDash([5, 4]);
      context.strokeRect(x, y, width, height);
      context.setLineDash([]);
      context.fillStyle = '#ffb84d';
      context.font = '600 9px ui-monospace, monospace';
      context.fillText(`${item.entity_id || 'unlinked'} · ${item.projection_status}`, x, Math.max(10, y - 4));
    });
    (frame.rejected_ball_candidates || []).forEach(item => {
      if (!item.image_bbox) return;
      const box = item.image_bbox;
      const x = sx(box.x1);
      const y = sy(box.y1);
      const width = (box.x2 - box.x1) * transform.scale;
      const height = (box.y2 - box.y1) * transform.scale;
      context.strokeStyle = '#ff3e51';
      context.lineWidth = 2;
      context.setLineDash([4, 3]);
      context.strokeRect(x, y, width, height);
      context.setLineDash([]);
      context.fillStyle = '#ff3e51';
      context.font = '700 9px ui-monospace, monospace';
      context.fillText('REJECTED BALL CANDIDATE', x, Math.max(10, y - 4));
    });
  }
}

function updateInspector() {
  const entity = catalog.get(selectedId);
  const mesh = meshes.get(selectedId);
  const sample = mesh?.userData.sample;
  if (!entity) {
    ui.inspectName.textContent = 'Select a tracked entity';
    ui.inspectState.textContent = '—';
    ['inspectTeam','inspectImage','inspectPosition','inspectVelocity','inspectMotion','inspectHeading','inspectUncertainty','inspectCoverage'].forEach(key => { ui[key].textContent = '—'; });
    return;
  }
  ui.inspectName.textContent = `${entity.display_name} / ${entity.entity_id}`;
  ui.inspectIdentity.textContent = entity.identity_kind.replaceAll('_', ' ');
  ui.inspectTeam.textContent = `${entity.team_id} (${entity.team_provenance})`;
  ui.inspectState.textContent = (sample?.render_state || 'missing').toUpperCase();
  ui.inspectImage.textContent = sample?.image_anchor_point ? `${sample.image_anchor_point[0].toFixed(1)}, ${sample.image_anchor_point[1].toFixed(1)} px` : 'not available at this time';
  ui.inspectPosition.textContent = sample ? `${sample.x_m.toFixed(2)}, ${sample.y_m.toFixed(2)} m` : 'missing — no avatar rendered';
  ui.inspectVelocity.textContent = sample?.velocity_x_mps != null ? `${sample.velocity_x_mps.toFixed(2)}, ${sample.velocity_y_mps.toFixed(2)} m/s` : 'not calculated';
  const animation = mesh?.userData.animationState;
  ui.inspectMotion.textContent = animation
    ? `${animation.motion_state}${animation.visual_motion_state !== animation.motion_state ? ` → ${animation.visual_motion_state}` : ''} · ${animation.movement_speed_mps?.toFixed(2) ?? '—'} m/s`
    : 'UNKNOWN';
  ui.inspectHeading.textContent = animation?.approximate_heading_rad == null
    ? 'UNKNOWN / preserved'
    : `${(animation.approximate_heading_rad * 180 / Math.PI).toFixed(1)}° · synthesized`;
  ui.inspectUncertainty.textContent = animation
    ? `${animation.uncertainty}${animation.primary_unknown_cause ? ` · ${animation.primary_unknown_cause.replaceAll('_', ' ')}` : ''}`
    : '—';
  ui.inspectCoverage.textContent = `${coverage.get(selectedId)}/${scenario.frames.length} frames (${(100 * coverage.get(selectedId) / scenario.frames.length).toFixed(1)}%)`;
  ui.inspectWarning.textContent = sample ? 'The same tracker key is highlighted in source and 3D. This does not verify the physical identity.' : 'This tracker is missing at the selected time; no position is fabricated.';
}

function currentFrame() {
  if (!scenario) return null;
  return nearestFrame(...framePair(currentMs));
}

function focalSampleAt(frame) {
  return frame?.entities.find(sample => sample.entity_id === selectedId) || null;
}

function clearDecisionGuide() {
  decisionGuides.children.forEach(child => {
    child.geometry?.dispose();
    child.material?.dispose();
  });
  decisionGuides.clear();
  decisionTargetId = null;
}

function showDecisionGuide(targetWorld, color = 0x42e8ff) {
  clearDecisionGuide();
  const focal = meshes.get(selectedId)?.userData.sample;
  if (!focal) return;
  const start = toWorld(focal.x_m, focal.y_m, .08);
  const end = targetWorld.clone();
  end.y = .08;
  const guide = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([start, end]),
    new THREE.LineDashedMaterial({ color, dashSize: .55, gapSize: .3, transparent: true, opacity: .95 }),
  );
  guide.computeLineDistances();
  decisionGuides.add(guide);
}

function anomalyCountFor(entityId) {
  if (!audit || !entityId) return 0;
  const ids = entityId === 'proposal:physical:31-32' ? new Set([entityId, 'track:31', 'track:32']) : new Set([entityId]);
  return audit.movement_anomalies.filter(item => ids.has(item.entity_id)).length
    + audit.duplicate_pairs.filter(item => item.entity_ids?.some(id => ids.has(id)) && !item.decision?.startsWith('B_')).length;
}

function qualityAt(frame) {
  const focal = focalSampleAt(frame);
  const focalEntity = catalog.get(selectedId);
  const nearby = focal ? frame.entities.filter(sample => {
    if (sample.entity_id === selectedId) return false;
    return Math.hypot(sample.x_m - focal.x_m, sample.y_m - focal.y_m) <= 25;
  }).length : 0;
  return scenarioQuality({
    scenario, frame, focalEntityId: selectedId, focalSample: focal,
    coverageRatio: selectedId ? (coverage.get(selectedId) || 0) / scenario.frames.length : 0,
    anomalyCount: anomalyCountFor(selectedId), nearbyAvailable: nearby,
    focalTeam: focalEntity?.team_id,
  });
}

function updateQualityPanel(frame) {
  const quality = qualityAt(frame);
  const blocking = quality.warnings.some(item => item.severity === 'BLOCKING');
  ui.trainingStatus.textContent = blocking ? 'LIMITED' : 'EXPERIMENTAL';
  ui.trainingWarnings.innerHTML = quality.warnings.length ? quality.warnings.map(item =>
    `<div class="quality-warning ${item.severity === 'NOTICE' ? 'notice' : ''}"><b>${item.severity}</b><span>${item.message}</span></div>`
  ).join('') : '<div class="quality-warning notice"><b>NOTICE</b><span>No structural warning at this frame; spatial accuracy is still unverified.</span></div>';
  ui.immersiveWarningBadge.textContent = `QUALITY WARNINGS · ${quality.warnings.length}`;
  ui.immersiveWarningBadge.classList.toggle('blocking', blocking);
  ui.viewport.classList.toggle('focal-missing', cameraMode === 'first' && !focalSampleAt(frame));
  return quality;
}

function renderPassTargets(frame) {
  const focalEntity = catalog.get(selectedId);
  const focal = focalSampleAt(frame);
  if (!decisionActive || !focal || !focalEntity || focalEntity.team_id === 'UNKNOWN') {
    ui.passTargets.innerHTML = '<small>No verified same-team targets available for this focal tracker.</small>';
    return;
  }
  const targets = frame.entities
    .filter(sample => sample.entity_id !== selectedId && catalog.get(sample.entity_id)?.team_id === focalEntity.team_id)
    .map(sample => ({ sample, entity: catalog.get(sample.entity_id), distance: Math.hypot(sample.x_m - focal.x_m, sample.y_m - focal.y_m) }))
    .sort((a, b) => a.distance - b.distance);
  ui.passTargets.innerHTML = targets.length ? targets.map(({ sample, entity, distance }) =>
    `<button data-pass-target="${sample.entity_id}" title="${sample.observation_state} sample">${entity.display_name} · ${distance.toFixed(1)}m · ${sample.observation_state}</button>`
  ).join('') : '<small>No same-team reconstructed sample is present at this frame.</small>';
  ui.passTargets.querySelectorAll('[data-pass-target]').forEach(button => {
    button.onclick = () => choosePassTarget(button.dataset.passTarget);
  });
}

function updatePlayerExperience(frame) {
  if (!frame) return;
  updateQualityPanel(frame);
  ui.decisionOptions.classList.toggle('active', decisionActive);
  ui.decisionBanner.classList.toggle('active', decisionActive);
  document.body.classList.toggle('immersive-decision', document.body.classList.contains('immersive-mode') && decisionActive);
  if (decisionActive) renderPassTargets(frame);
  ui.viewModeReadout.textContent = `${cameraMode === 'first' ? 'FIRST-PERSON' : cameraMode === 'third' ? 'THIRD-PERSON' : 'TACTICAL'} VIEW`;
  ui.firstPersonHud.classList.toggle('active', cameraMode === 'first');
  updateGazeReadout(frame);
  const ballState = String(frame.ball?.reliability_state || frame.ball?.observation_state || frame.ball_reliability_state || 'MISSING').toUpperCase();
  const groundPlaneNote = frame.ball?.ground_plane_assumption ? ' · GROUND-PLANE POSITION' : '';
  ui.ballPerspectiveReadout.textContent = `BALL ${ballState}${groundPlaneNote}`;
  ui.ballPerspectiveReadout.classList.toggle('uncertain', ['UNKNOWN', 'MISSING', 'REJECTED_FALSE_POSITIVE'].includes(ballState));
}

const GAZE_MODE_COPY = {
  [GAZE_MODES.ORIGINAL]: {
    label: 'ORIGINAL SCANNING REPLAY',
    disclosure: 'Historical orientation is used only where supported; UNKNOWN never falls back to ball-directed motion.',
  },
  [GAZE_MODES.FREE]: {
    label: 'FREE SCANNING TRAINING',
    disclosure: 'Independent mouse-controlled training view. Automatic assistance is disabled.',
  },
  [GAZE_MODES.ASSISTED]: {
    label: 'ASSISTED LOOK · SIMULATED',
    disclosure: 'Slowly uses supported ball and nearby-player context. This is camera assistance, not historical gaze.',
  },
  [GAZE_MODES.HEADING]: {
    label: 'APPROX. HEADING · SIMULATED',
    disclosure: 'Coarse body direction from valid motion and play context. Movement direction is not gaze.',
  },
};

function updateGazeReadout(frame = currentFrame()) {
  const copy = GAZE_MODE_COPY[gazeMode];
  const overridden = cameraMode === 'first' && gazeMode !== GAZE_MODES.FREE && performance.now() < manualOverrideUntilMs;
  ui.gazeModeReadout.textContent = overridden ? `GAZE · MANUAL OVERRIDE (${copy.label})` : `GAZE · ${copy.label}`;
  ui.gazeModeReadout.classList.toggle('manual-override', overridden);
  ui.gazeModeReadout.dataset.mode = gazeMode;
  ui.gazeModeReadout.dataset.source = gazeSource;
  ui.gazeModeReadout.dataset.yawRad = headYaw.toFixed(6);
  ui.gazeModeReadout.dataset.pitchRad = headPitch.toFixed(6);
  ui.gazeModeReadout.dataset.manualOverride = String(overridden);
  ui.gazeModeDisclosure.textContent = copy.disclosure;
  ui.gazeModeControls.querySelectorAll('[data-gaze-mode]').forEach(button => button.classList.toggle('active', button.dataset.gazeMode === gazeMode));
  ui.headLookReadout.textContent = cameraMode === 'first'
    ? (focalSampleAt(frame)
      ? (overridden
        ? 'Manual look has priority · automatic assistance is temporarily paused'
        : `Drag to look around · orientation source: ${gazeSource.replaceAll('_', ' ')}`)
      : (lastFirstPersonPosition ? 'Tracking missing · camera held at last supported position' : 'Tracking missing · overview shown; no focal position fabricated'))
    : 'Select First-Person View to enter the reconstructed viewpoint';
}

function setGazeMode(mode, { explicit = true } = {}) {
  if (!Object.values(GAZE_MODES).includes(mode)) return;
  gazeMode = mode;
  gazeStaticCapture = false;
  if (explicit) gazeModeExplicitlyChosen = true;
  manualOverrideUntilMs = 0;
  acceptedGazeSuggestion = null;
  pendingGazeSource = null;
  gazeSource = mode === GAZE_MODES.FREE
    ? 'manual_free_look'
    : mode === GAZE_MODES.ORIGINAL
      ? 'unknown_historical_orientation'
      : 'awaiting_supported_context';
  updateGazeReadout();
}

function hystereticGazeSuggestion(rawSuggestion, nowMs) {
  if (!rawSuggestion) {
    acceptedGazeSuggestion = null;
    pendingGazeSource = null;
    return null;
  }
  if (!acceptedGazeSuggestion || acceptedGazeSuggestion.source === rawSuggestion.source) {
    acceptedGazeSuggestion = rawSuggestion;
    pendingGazeSource = null;
    return acceptedGazeSuggestion;
  }
  // Reliability changes take effect immediately so stale observed-ball trust is never retained.
  const ballReliabilityTransition = acceptedGazeSuggestion.source.includes('ball') || rawSuggestion.source.includes('ball');
  if (ballReliabilityTransition) {
    acceptedGazeSuggestion = rawSuggestion;
    pendingGazeSource = null;
    return acceptedGazeSuggestion;
  }
  if (pendingGazeSource !== rawSuggestion.source) {
    pendingGazeSource = rawSuggestion.source;
    pendingGazeSinceMs = nowMs;
    return acceptedGazeSuggestion;
  }
  if (nowMs - pendingGazeSinceMs >= DEFAULT_GAZE_CONFIG.targetHysteresisMs) {
    acceptedGazeSuggestion = rawSuggestion;
    pendingGazeSource = null;
  }
  return acceptedGazeSuggestion;
}

function automaticGazeSuggestion(sample, frame) {
  if (gazeMode === GAZE_MODES.ORIGINAL) {
    const historical = historicalOrientationAt(historicalOrientationIndex, selectedId, frame?.frame_id);
    if (!historical.available) return null;
    return {
      yaw: historical.yaw,
      pitch: historical.pitch,
      source: historical.state.toLowerCase(),
      confidence: historical.confidence,
    };
  }
  if (gazeMode === GAZE_MODES.ASSISTED) {
    return assistedLookSuggestion(sample, frame?.ball, frame?.entities || [], DEFAULT_GAZE_CONFIG);
  }
  if (gazeMode === GAZE_MODES.HEADING) {
    return approximateHeadingSuggestion(sample, frame?.ball, headYaw, DEFAULT_GAZE_CONFIG);
  }
  return null;
}

function sessionId() {
  return globalThis.crypto?.randomUUID?.() || `scan-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function startScanningRecording() {
  if (!scenario || !selectedId) return;
  setGazeMode(GAZE_MODES.FREE);
  cameraButton('first');
  scanningSession = createScanningSession({
    sessionId: sessionId(), scenarioId: scenario.scenario_id, focalPlayerId: selectedId,
  });
  completedScanningSession = null;
  lastScanningSampleAtMs = -Infinity;
  scanningRecordingStartedAtMs = performance.now();
  ui.scanRecordState.textContent = 'RECORDING';
  ui.scanRecordState.classList.add('recording');
  ui.scanRecordSummary.textContent = 'Recording user-controlled camera orientation at up to 10 Hz.';
  renderScanningComparison();
}

function stopScanningRecording() {
  if (!scanningSession) return;
  completedScanningSession = finishScanningSession(scanningSession, {
    decision: decisionRecords.at(-1) || null,
  });
  scanningSession = null;
  ui.scanRecordState.textContent = 'RECORDED';
  ui.scanRecordState.classList.remove('recording');
  const metrics = completedScanningSession.metrics;
  ui.scanRecordSummary.textContent = `${metrics.sample_count} samples · ${metrics.head_turn_count} turns · ${(metrics.horizontal_coverage_fraction * 360).toFixed(0)}° binned coverage.`;
  renderScanningComparison();
}

function captureScanningSample(frame) {
  if (!scanningSession || gazeMode !== GAZE_MODES.FREE || cameraMode !== 'first' || !frame) return;
  const now = performance.now();
  if (now - lastScanningSampleAtMs < 100) return;
  lastScanningSampleAtMs = now;
  scanningSession.samples.push(scanningSample({
    scenarioTimeMs: frame.scenario_time_ms,
    sourceTimestampMs: frame.source_timestamp_ms,
    frameId: frame.frame_id,
    yaw: headYaw,
    pitch: headPitch,
    quaternion: camera.quaternion.toArray(),
    position: camera.position.toArray(),
    inputProvenance: lookDrag ? 'desktop_mouse_active' : 'desktop_mouse_orientation_hold',
    decisionActive,
    sessionElapsedMs: now - scanningRecordingStartedAtMs,
  }));
}

function drawScanningTimeline() {
  const canvas = ui.scanTimelineChart;
  if (!canvas) return;
  const context = canvas.getContext('2d');
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = '#07100c'; context.fillRect(0, 0, canvas.width, canvas.height);
  context.strokeStyle = '#263b31'; context.beginPath(); context.moveTo(0, canvas.height / 2); context.lineTo(canvas.width, canvas.height / 2); context.stroke();
  const samples = (completedScanningSession || scanningSession)?.samples || [];
  if (samples.length < 2) {
    context.fillStyle = '#81958b'; context.font = '12px sans-serif'; context.fillText('No recorded training orientation yet', 14, 70); return;
  }
  context.strokeStyle = '#b8ff3d'; context.lineWidth = 2; context.beginPath();
  samples.forEach((sample, index) => {
    const x = index / (samples.length - 1) * canvas.width;
    const y = canvas.height / 2 - sample.camera_yaw_rad / Math.PI * (canvas.height * .42);
    if (index === 0) context.moveTo(x, y); else context.lineTo(x, y);
  });
  context.stroke();
  context.fillStyle = '#ffce68'; context.font = '10px sans-serif'; context.fillText('Original: UNKNOWN', 12, 14);
  context.fillStyle = '#b8ff3d'; context.fillText('Training camera yaw', 12, 29);
}

function renderScanningComparison() {
  const summary = historicalHeadData?.summary;
  const focalSummary = historicalHeadData?.tracks?.find(item => item.entity_id === selectedId);
  ui.originalScanSummary.textContent = summary
    ? `UNKNOWN · 0 supported orientations. ${focalSummary ? `${focalSummary.samples_resolution_and_detail_sufficient_for_model_trial}/${focalSummary.samples_with_player_box} focal crops pass the trial gate.` : 'Select a focal player.'}`
    : 'Historical evidence file unavailable.';
  const active = completedScanningSession || scanningSession;
  const comparison = scanningComparison(historicalHeadData, active);
  ui.trainingScanSummary.textContent = active
    ? `${comparison.training_samples} user-controlled samples${active.metrics ? ` · ${active.metrics.head_turn_count} head-turn events` : ' · recording in progress'}.`
    : 'Record a Free Scanning Training session.';
  ui.scanComparisonBoundary.textContent = comparison.original_available
    ? `Compatible metrics: ${comparison.compatible_metrics.join(', ')}.`
    : comparison.unavailable_reason;
  drawScanningTimeline();
}

function pitchCanvasGeometry(canvas) {
  const padding = 24;
  return { padding, width: canvas.width - padding * 2, height: canvas.height - padding * 2 };
}

function pitchPoint(canvas, x, y) {
  const geometry = pitchCanvasGeometry(canvas);
  return {
    x: geometry.padding + (x + 52.5) / 105 * geometry.width,
    y: geometry.padding + (34 - y) / 68 * geometry.height,
  };
}

function drawCoachPitch(context, canvas) {
  const { padding, width, height } = pitchCanvasGeometry(canvas);
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = '#0c5b38'; context.fillRect(padding, padding, width, height);
  context.strokeStyle = '#dff7e8aa'; context.lineWidth = 1.5; context.strokeRect(padding, padding, width, height);
  context.beginPath(); context.moveTo(canvas.width / 2, padding); context.lineTo(canvas.width / 2, padding + height); context.stroke();
  context.beginPath(); context.arc(canvas.width / 2, canvas.height / 2, height * 9.15 / 68, 0, Math.PI * 2); context.stroke();
  const penaltyWidth = height * 40.32 / 68, penaltyDepth = width * 16.5 / 105;
  context.strokeRect(padding, canvas.height / 2 - penaltyWidth / 2, penaltyDepth, penaltyWidth);
  context.strokeRect(padding + width - penaltyDepth, canvas.height / 2 - penaltyWidth / 2, penaltyDepth, penaltyWidth);
}

function coachGridSeries() {
  if (!coachAnalysis) return { observed: [], inferred: [] };
  if (ui.coachMapMetric.value === 'intensity') return {
    observed: coachAnalysis.movement_intensity_m.observed,
    inferred: coachAnalysis.movement_intensity_m.inferred_supported,
  };
  if (ui.coachMapMetric.value === 'ball') return {
    observed: coachAnalysis.observed_ball_proximity.cells,
    inferred: Array(coachAnalysis.observed_ball_proximity.cells.length).fill(0),
  };
  return coachAnalysis.occupancy;
}

function drawCoachHeatmap() {
  const canvas = ui.coachHeatmap;
  const context = canvas.getContext('2d');
  drawCoachPitch(context, canvas);
  if (!coachAnalysis) return;
  const { padding, width, height } = pitchCanvasGeometry(canvas);
  const { columns, rows } = coachAnalysis.grid;
  const cellWidth = width / columns, cellHeight = height / rows;
  const series = coachGridSeries();
  const maximum = Math.max(1, ...series.observed, ...series.inferred);
  for (let index = 0; index < columns * rows; index += 1) {
    const column = index % columns, row = Math.floor(index / columns);
    const x = padding + column * cellWidth, y = padding + (rows - row - 1) * cellHeight;
    if (series.observed[index] > 0) {
      context.fillStyle = `rgba(184,255,61,${.15 + .7 * series.observed[index] / maximum})`;
      context.fillRect(x, y, cellWidth + .5, cellHeight + .5);
    }
    if (series.inferred[index] > 0) {
      context.strokeStyle = `rgba(255,184,77,${.35 + .6 * series.inferred[index] / maximum})`;
      context.lineWidth = 2; context.setLineDash([4, 3]);
      context.strokeRect(x + 1, y + 1, cellWidth - 2, cellHeight - 2);
      context.setLineDash([]);
    }
  }
  if (ui.coachTrajectory.checked) {
    let previous = null;
    coachAnalysis.trajectory.forEach(point => {
      const current = pitchPoint(canvas, point.x_m, point.y_m);
      if (previous && !point.gap_from_previous) {
        context.strokeStyle = point.observation_state === 'observed' ? '#f2fff6' : '#ffb84d';
        context.lineWidth = 2; context.setLineDash(point.observation_state === 'observed' ? [] : [5, 4]);
        context.beginPath(); context.moveTo(previous.x, previous.y); context.lineTo(current.x, current.y); context.stroke();
      }
      previous = current;
    });
    context.setLineDash([]);
  }
  const selected = coachAnalysis.trajectory.reduce((best, point) =>
    !best || Math.abs(point.scenario_time_ms - coachSelectedTimeMs) < Math.abs(best.scenario_time_ms - coachSelectedTimeMs) ? point : best, null);
  if (selected) {
    const marker = pitchPoint(canvas, selected.x_m, selected.y_m);
    context.fillStyle = '#42e8ff'; context.strokeStyle = '#07110d'; context.lineWidth = 2;
    context.beginPath(); context.arc(marker.x, marker.y, 7, 0, Math.PI * 2); context.fill(); context.stroke();
  }
}

function drawCoachMovementTimeline() {
  const canvas = ui.coachMovementTimeline;
  const context = canvas.getContext('2d');
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = '#07100c'; context.fillRect(0, 0, canvas.width, canvas.height);
  if (!coachAnalysis?.trajectory.length) return;
  const padding = 22, width = canvas.width - 44, height = canvas.height - 42;
  context.strokeStyle = '#294236'; context.strokeRect(padding, 10, width, height);
  const maxSpeed = Math.max(1, ...coachAnalysis.trajectory.map(point => point.speed_mps || 0));
  let previous = null;
  coachAnalysis.trajectory.forEach(point => {
    const x = padding + point.scenario_time_ms / scenario.duration_ms * width;
    const y = 10 + height - (point.speed_mps || 0) / maxSpeed * height;
    if (previous && !point.gap_from_previous) {
      context.strokeStyle = point.observation_state === 'observed' ? '#b8ff3d' : '#ffb84d';
      context.lineWidth = 2; context.setLineDash(point.observation_state === 'observed' ? [] : [4, 3]);
      context.beginPath(); context.moveTo(previous.x, previous.y); context.lineTo(x, y); context.stroke();
    }
    previous = { x, y };
  });
  context.setLineDash([]);
  const selectedX = padding + coachSelectedTimeMs / scenario.duration_ms * width;
  context.strokeStyle = '#42e8ff'; context.beginPath(); context.moveTo(selectedX, 10); context.lineTo(selectedX, 10 + height); context.stroke();
  context.fillStyle = '#81958b'; context.font = '10px sans-serif'; context.fillText('speed m/s · missing gaps are blank', padding, canvas.height - 10);
}

function drawCoachScanning() {
  const canvas = ui.coachScanChart;
  const context = canvas.getContext('2d');
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = '#07100c'; context.fillRect(0, 0, canvas.width, canvas.height);
  const samples = coachScanningSession?.samples || [];
  if (samples.length < 2) {
    context.fillStyle = '#81958b'; context.font = '12px sans-serif'; context.fillText('No training scanning session loaded', 18, 84); return;
  }
  const scenarioMin = samples[0].scenario_timestamp_ms, scenarioMax = samples.at(-1).scenario_timestamp_ms;
  const useSessionTime = scenarioMax - scenarioMin < 1;
  const times = samples.map((sample, index) => useSessionTime
    ? (Number.isFinite(sample.session_elapsed_ms) ? sample.session_elapsed_ms : index)
    : sample.scenario_timestamp_ms);
  const minTime = times[0], maxTime = Math.max(minTime + 1, times.at(-1));
  context.strokeStyle = '#294236'; context.beginPath(); context.moveTo(20, canvas.height / 2); context.lineTo(canvas.width - 20, canvas.height / 2); context.stroke();
  context.strokeStyle = '#b8ff3d'; context.lineWidth = 2; context.beginPath();
  samples.forEach((sample, index) => {
    const x = 20 + (times[index] - minTime) / (maxTime - minTime) * (canvas.width - 40);
    const y = canvas.height / 2 - sample.camera_yaw_rad / Math.PI * (canvas.height * .42);
    if (index === 0) context.moveTo(x, y); else context.lineTo(x, y);
  });
  context.stroke();
  if (!useSessionTime) (coachScanningSession.events || []).forEach(event => {
    const x = 20 + (event.scenario_timestamp_ms - minTime) / (maxTime - minTime) * (canvas.width - 40);
    context.fillStyle = event.type === 'BACKWARD_SCANNING' ? '#42e8ff' : '#ffb84d'; context.fillRect(x - 2, 8, 4, 12);
  });
}

const escapeHtml = value => String(value ?? '').replace(/[&<>'"]/g, character => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;',
}[character]));

function latestConsolidatedReview(eventId) {
  return consolidatedEventReviews.filter(item => item.event_id === eventId).at(-1) || null;
}

function candidateFilterMatches(event) {
  const category = event.category;
  if (tacticalCandidateFilter === 'ALL') return true;
  if (tacticalCandidateFilter === 'BALL') return category.includes('BALL') && category !== 'PASSING_WINDOW_HYPOTHESIS';
  if (tacticalCandidateFilter === 'MOVEMENT') return category.includes('MOVEMENT') || category.includes('RUN') || category.includes('POSITIONING');
  if (tacticalCandidateFilter === 'PRESSURE') return category === 'DEFENSIVE_PROXIMITY_PATTERN';
  return category === 'PASSING_WINDOW_HYPOTHESIS';
}

function selectedConsolidatedEvents() {
  return (consolidatedEventSet?.events || []).filter(event => event.focal_player.entity_id === selectedId && candidateFilterMatches(event));
}

function drawCandidateTimeline() {
  const canvas = ui.candidateTimeline;
  const context = canvas.getContext('2d');
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = '#07100c'; context.fillRect(0, 0, canvas.width, canvas.height);
  const padding = 24, width = canvas.width - padding * 2, centerY = canvas.height / 2;
  context.strokeStyle = '#355245'; context.beginPath(); context.moveTo(padding, centerY); context.lineTo(padding + width, centerY); context.stroke();
  selectedConsolidatedEvents().forEach((event, index) => {
    const review = latestConsolidatedReview(event.event_id);
    const startX = padding + event.start_timestamp_ms / scenario.duration_ms * width;
    const endX = padding + event.end_timestamp_ms / scenario.duration_ms * width;
    const x = padding + event.representative_timestamp_ms / scenario.duration_ms * width;
    const y = centerY + (index % 2 ? 15 : -15);
    context.strokeStyle = '#45695a'; context.lineWidth = 3; context.beginPath(); context.moveTo(startX, y); context.lineTo(endX, y); context.stroke();
    context.fillStyle = review?.training_eligible ? '#b8ff3d'
      : event.evidence.grade === 'STRONG_GEOMETRIC_EVIDENCE' ? '#42e8ff'
        : event.evidence.grade === 'MEDIUM_GEOMETRIC_EVIDENCE' ? '#77cfe0' : '#ffb84d';
    context.beginPath(); context.arc(x, y, review ? 7 : 5, 0, Math.PI * 2); context.fill();
    if (!review) { context.strokeStyle = '#eef8f1'; context.setLineDash([2, 2]); context.stroke(); context.setLineDash([]); }
  });
  const selectedX = padding + coachSelectedTimeMs / scenario.duration_ms * width;
  context.strokeStyle = '#eef8f1'; context.beginPath(); context.moveTo(selectedX, 10); context.lineTo(selectedX, canvas.height - 20); context.stroke();
  context.fillStyle = '#81958b'; context.font = '10px sans-serif'; context.fillText('line = event range · cyan = strong · blue = medium · amber = limited/insufficient · green = training-eligible review', padding, canvas.height - 7);
}

function renderCandidateQueue() {
  const allForPlayer = (consolidatedEventSet?.events || []).filter(event => event.focal_player.entity_id === selectedId);
  const events = selectedConsolidatedEvents();
  const reviewed = allForPlayer.filter(event => latestConsolidatedReview(event.event_id)).length;
  const originalCount = allForPlayer.reduce((sum, event) => sum + event.provenance.original_candidate_count, 0);
  ui.candidateSummary.textContent = allForPlayer.length
    ? `${events.length}/${allForPlayer.length} consolidated events shown from ${originalCount} original proposals · ${reviewed} reviewed · evidence rank is not tactical importance.`
    : 'No supported geometric candidates were found for this tracker in the current clip.';
  ui.candidateList.innerHTML = events.map(event => {
    const review = latestConsolidatedReview(event.event_id);
    const status = review ? 'REVIEWED' : 'PROPOSED';
    const relevant = event.relevant_player_ids.slice(0, 5).join(', ') || 'none supported';
    const ball = event.ball_state_counts;
    return `<div class="candidate-item" data-quality="${escapeHtml(event.evidence.grade)}" data-review="${escapeHtml(status)}"><div><strong>${escapeHtml(event.category.replaceAll('_', ' '))}</strong> · ${(event.start_timestamp_ms / 1000).toFixed(2)}–${(event.end_timestamp_ms / 1000).toFixed(2)}s<p>${event.provenance.original_candidate_count} source proposal${event.provenance.original_candidate_count === 1 ? '' : 's'} · focal ${escapeHtml(event.focal_player.entity_id)} · relevant ${escapeHtml(relevant)}</p><small>${escapeHtml(event.evidence.grade.replaceAll('_', ' '))} · ball O/I/M ${ball.observed}/${ball.inferred}/${ball.missing} · ${escapeHtml(status)} · tracker identity, not verified player identity</small></div><div class="candidate-actions"><button data-candidate-action="inspect" data-event-id="${escapeHtml(event.event_id)}">Inspect</button><button data-candidate-action="review" data-event-id="${escapeHtml(event.event_id)}">Save review</button><button data-candidate-action="annotate" data-event-id="${escapeHtml(event.event_id)}">Interpret</button><button data-candidate-action="train" data-event-id="${escapeHtml(event.event_id)}" ${review?.training_eligible ? '' : 'disabled'}>Train</button></div></div>`;
  }).join('');
  drawCandidateTimeline();
}

function selectedContributionEvents() {
  return coachTags.filter(event => event.schema_version === 'replay.player-contribution-event.v1'
    && event.scenario_id === scenario?.scenario_id && event.player?.entity_id === selectedId
    && (coachEventFilter === 'ALL' || event.tactical_interpretation?.label === coachEventFilter));
}

function drawContributionTimeline() {
  const canvas = ui.coachContributionTimeline;
  const context = canvas.getContext('2d');
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = '#07100c'; context.fillRect(0, 0, canvas.width, canvas.height);
  const padding = 24, width = canvas.width - padding * 2, centerY = canvas.height / 2;
  context.strokeStyle = '#355245'; context.beginPath(); context.moveTo(padding, centerY); context.lineTo(padding + width, centerY); context.stroke();
  const colors = { POSITIVE: '#b8ff3d', NEGATIVE: '#ff6b7a', NEUTRAL: '#8ba39a', UNCERTAIN: '#ffb84d' };
  selectedContributionEvents().forEach((event, index) => {
    const x = padding + event.scenario_timestamp_ms / scenario.duration_ms * width;
    const y = centerY + (index % 2 ? 14 : -14);
    context.fillStyle = colors[event.tactical_interpretation.label] || '#8ba39a';
    context.beginPath(); context.arc(x, y, event.review.status === 'VALIDATED' ? 7 : 5, 0, Math.PI * 2); context.fill();
    if (event.review.status !== 'VALIDATED') {
      context.strokeStyle = '#eef8f1'; context.setLineDash([2, 2]); context.stroke(); context.setLineDash([]);
    }
  });
  const selectedX = padding + coachSelectedTimeMs / scenario.duration_ms * width;
  context.strokeStyle = '#42e8ff'; context.beginPath(); context.moveTo(selectedX, 12); context.lineTo(selectedX, canvas.height - 18); context.stroke();
  context.fillStyle = '#81958b'; context.font = '10px sans-serif'; context.fillText('dashed outline = awaiting review · larger marker = coach validated', padding, canvas.height - 7);
}

function renderEvidenceSnapshot() {
  const evidence = buildContributionEvidence(scenario, selectedId, coachSelectedTimeMs);
  const fmt = value => Number.isFinite(value) ? value.toFixed(2) : 'UNKNOWN';
  const teammateCount = evidence.nearby_geometry.teammates.length;
  const opponentCount = evidence.nearby_geometry.opponents.length;
  ui.coachEvidenceSnapshot.innerHTML = `
    <div class="evidence-fact"><span>FOCAL SAMPLE</span><strong>${escapeHtml(evidence.evidence_quality.focal_player_state)}</strong></div>
    <div class="evidence-fact"><span>EVIDENCE QUALITY</span><strong>${escapeHtml(evidence.evidence_quality.grade)}</strong></div>
    <div class="evidence-fact"><span>PLAYER POSITION</span><strong>${fmt(evidence.player?.x_m)}, ${fmt(evidence.player?.y_m)} m</strong></div>
    <div class="evidence-fact"><span>BALL</span><strong>${escapeHtml(evidence.ball.state)} · ${fmt(evidence.ball.distance_to_player_m)} m away</strong></div>
    <div class="evidence-fact"><span>NEARBY WITHIN 20m</span><strong>${teammateCount} teammates · ${opponentCount} opponents</strong></div>
    <div class="evidence-fact"><span>NEAREST OPPONENT</span><strong>${fmt(evidence.nearby_geometry.nearest_opponent_distance_m)} m</strong></div>
    <div class="evidence-boundary">${escapeHtml(evidence.nearby_geometry.interpretation)} ${escapeHtml(evidence.evidence_quality.limitations.join(' · ') || 'No additional limitation flag.')}</div>`;
}

function renderCoachTags() {
  const events = selectedContributionEvents().slice().sort((a, b) => b.scenario_timestamp_ms - a.scenario_timestamp_ms);
  ui.coachContributionSummary.textContent = events.length
    ? `${events.length} coach-authored event${events.length === 1 ? '' : 's'} shown · ${events.filter(event => event.review.status === 'VALIDATED').length} validated · no aggregate rating.`
    : 'No coach-authored events for this player and filter.';
  ui.coachTagList.innerHTML = events.map(event => {
    const interpretation = event.tactical_interpretation;
    const alternative = interpretation.alternative_movement
      ? `<p>Hypothesis: ${escapeHtml(interpretation.alternative_movement.description)} <small>not ground truth</small></p>` : '';
    return `<div class="coach-tag-item" data-label="${escapeHtml(interpretation.label)}"><div><strong>${escapeHtml(interpretation.category.replaceAll('_', ' '))}</strong> · ${(event.scenario_timestamp_ms / 1000).toFixed(3)}s · ${escapeHtml(interpretation.label)}<p>${escapeHtml(interpretation.description)}</p>${alternative}<small>${escapeHtml(event.review.status)} · ${escapeHtml(event.evidence_quality.grade)} evidence · tracker identity</small></div><div class="coach-tag-actions"><button data-event-action="evidence" data-event-id="${escapeHtml(event.event_id)}">Evidence</button><button data-event-action="review" data-review-status="VALIDATED" data-event-id="${escapeHtml(event.event_id)}">Validate</button><button data-event-action="review" data-review-status="NEEDS_MORE_EVIDENCE" data-event-id="${escapeHtml(event.event_id)}">Needs evidence</button><button data-event-action="review" data-review-status="REJECTED" data-event-id="${escapeHtml(event.event_id)}">Reject</button><button data-event-action="train" data-event-id="${escapeHtml(event.event_id)}" ${event.training_eligible ? '' : 'disabled'}>Train</button></div></div>`;
  }).join('');
  drawContributionTimeline();
}

function updateCoachMode() {
  if (!scenario || !selectedId) return;
  if (tacticalCandidateSet?.scenario_id !== scenario.scenario_id) {
    tacticalCandidateSet = discoverTacticalEventCandidates(scenario);
    consolidatedEventSet = consolidateEventCandidates(tacticalCandidateSet, scenario);
  }
  coachAnalysis = buildPlayerAnalysis(scenario, selectedId);
  ui.coachPlayer.value = selectedId;
  ui.coachMoment.textContent = `${(coachSelectedTimeMs / 1000).toFixed(3)} s`;
  ui.coachWindow.textContent = coachAnalysis.period.label;
  ui.coachObserved.textContent = `${coachAnalysis.coverage.observed_samples}/${coachAnalysis.coverage.total_frames}`;
  ui.coachInferred.textContent = `${coachAnalysis.coverage.inferred_samples}`;
  ui.coachMissing.textContent = `${coachAnalysis.coverage.missing_samples}`;
  ui.coachDuration.textContent = `${(coachAnalysis.period.analyzed_duration_ms / 1000).toFixed(2)} s`;
  ui.coachBallPairs.textContent = `${coachAnalysis.observed_ball_proximity.eligible_observed_pair_samples}`;
  ui.coachDistance.textContent = `${coachAnalysis.involvement_measures.observed_distance_m.toFixed(1)} m`;
  ui.coachOccupiedCells.textContent = `${coachAnalysis.involvement_measures.observed_occupied_cells}/${coachAnalysis.grid.columns * coachAnalysis.grid.rows}`;
  const metricCopy = {
    occupancy: ['Position occupancy', 'Observed fills; inferred-supported cells use amber outlines.'],
    intensity: ['Movement intensity', 'Metres moved within consecutive supported samples; gaps are excluded.'],
    ball: ['Observed ball proximity', `${coachAnalysis.observed_ball_proximity.proximity_samples} samples within ${coachAnalysis.observed_ball_proximity.threshold_m}m; proximity is not possession.`],
  }[ui.coachMapMetric.value];
  [ui.coachMapTitle.textContent, ui.coachMapSubtitle.textContent] = metricCopy;
  ui.coachEvidenceNote.textContent = `${(coachAnalysis.coverage.observed_fraction * 100).toFixed(1)}% observed coverage · ${coachAnalysis.identity_kind.replaceAll('_', ' ')} · missing positions excluded · not a full-match heatmap.`;
  const scan = coachScanningSession;
  ui.coachScanSummary.textContent = scan
    ? `${scan.samples?.length || 0} camera samples · ${scan.metrics?.head_turn_count ?? scan.events?.filter(event => event.type.endsWith('HEAD_TURN')).length ?? 0} turns · decision ${scan.decision ? `${(scan.decision.scenario_timestamp_ms / 1000).toFixed(3)}s` : 'not recorded'}. Historical scanning remains UNKNOWN.`
    : 'No training session loaded. Historical scanning remains UNKNOWN.';
  drawCoachHeatmap(); drawCoachMovementTimeline(); drawCoachScanning(); renderEvidenceSnapshot(); renderCandidateQueue(); renderCoachTags();
}

function renderContinuousStatus() {
  if (!continuousStatus) return;
  const states = continuousStatus.ball_states || {};
  ui.continuousVerified.textContent = `${Number(continuousStatus.longest_verified_seconds).toFixed(2)} s`;
  ui.continuousChunks.textContent = `${continuousStatus.chunk_count} × ${continuousStatus.chunk_seconds}s`;
  ui.continuousBall.textContent = `${states.OBSERVED || 0} / ${states.INFERRED || 0} / ${states.UNKNOWN || 0} / ${states.REJECTED || 0}`;
  ui.continuousEvents.textContent = `${continuousStatus.event_counts?.consolidated_event_count ?? '—'} consolidated`;
  ui.continuousReview.textContent = `${continuousStatus.human_reviewed_events || 0} verified`;
  ui.continuousTargets.textContent = (continuousStatus.attempts || []).map(item => item.produced ? 'READY' : 'BLOCKED').join(' / ');
  const performance = continuousStatus.performance || {};
  ui.continuousStatusNote.textContent = `${continuousStatus.claim_boundary} Materialization benchmark: ${performance.cold_materialization_fps || '—'} fps, ${performance.peak_process_rss_mb || '—'} MB peak process RAM, ${performance.storage_mb_per_minute || '—'} MB/min; excludes upstream CV inference.`;
}

function enterImmersiveTraining({ timestampMs = currentMs } = {}) {
  document.body.classList.remove('coach-mode-active');
  document.body.classList.add('immersive-mode');
  ui.issuePanel.classList.remove('open');
  ui.experiencePanel.classList.toggle('open', decisionActive);
  const debugToggles = [ui.toggleIds, ui.toggleCoords, ui.toggleTrails, ui.toggleVelocity, ui.toggleAnimationState, ui.toggleUncertainty, ui.toggleRejected];
  if (!immersiveDebugState) immersiveDebugState = debugToggles.map(input => input.checked);
  debugToggles.forEach(input => { input.checked = false; });
  setGazeMode(GAZE_MODES.FREE);
  cameraButton('first');
  seek(timestampMs);
  updateScene();
  requestAnimationFrame(resize);
}

function exitImmersiveTraining() {
  document.body.classList.remove('immersive-mode');
  document.body.classList.remove('immersive-decision');
  if (immersiveDebugState) [ui.toggleIds, ui.toggleCoords, ui.toggleTrails, ui.toggleVelocity, ui.toggleAnimationState, ui.toggleUncertainty, ui.toggleRejected].forEach((input, index) => { input.checked = immersiveDebugState[index]; });
  immersiveDebugState = null;
  updateScene();
  requestAnimationFrame(resize);
}

function openCoachMode() {
  exitImmersiveTraining();
  document.body.classList.add('coach-mode-active');
  ui.issuePanel.classList.remove('open'); ui.experiencePanel.classList.remove('open');
  if (!selectedId) {
    const recommendation = recommendedFocalPlayer(scenario, coachSelectedTimeMs);
    selectPlayer(recommendation?.entityId || scenario.entities.find(entity => entity.role !== 'referee')?.entity_id);
  }
  updateCoachMode();
  renderContinuousStatus();
}

function launchSelectedTrainingMoment() {
  const quality = qualityAt(nearestFrame(...framePair(coachSelectedTimeMs)));
  const context = trainingLaunchContext({
    scenario, entityId: selectedId, scenarioTimeMs: coachSelectedTimeMs,
    warnings: quality.warnings.map(warning => warning.code),
  });
  decisionTimestampMs = context.scenario_timestamp_ms;
  decisionActive = false;
  decisionArmed = true;
  ui.decisionTime.value = decisionTimestampMs / 1000;
  ui.decisionTimeReadout.textContent = `${(decisionTimestampMs / 1000).toFixed(3)} s`;
  ui.armDecision.textContent = 'Pause armed';
  enterImmersiveTraining({ timestampMs: Math.max(0, context.scenario_timestamp_ms - 2000) });
  ui.decisionStatus.textContent = `Coach-selected situation · pause at ${(context.scenario_timestamp_ms / 1000).toFixed(3)}s · press Play to begin.`;
}

function settleGazeForStaticCapture() {
  const frame = currentFrame();
  const sample = focalSampleAt(frame);
  const suggestion = automaticGazeSuggestion(sample, frame);
  if (!sample || !suggestion) return;
  headYaw = suggestion.yaw;
  headPitch = suggestion.pitch;
  gazeSource = suggestion.source;
  firstPersonHeadingInitializedFor = selectedId;
  gazeStaticCapture = true;
  updateGazeReadout(frame);
}

function persistDecisions() {
  localStorage.setItem('replay-player-experience-decisions', JSON.stringify(decisionRecords));
  ui.decisionCount.textContent = decisionRecords.length;
}

function recordAction(action) {
  if (!decisionActive || decisionStartedAt == null) return;
  const frame = currentFrame();
  const quality = qualityAt(frame);
  const record = decisionRecord({
    scenario, frame, focalEntityId: selectedId, action,
    responseTimeMs: performance.now() - decisionStartedAt, quality,
  });
  decisionRecords.push(record);
  if (scanningSession) scanningSession.decision = record;
  persistDecisions();
  ui.decisionStatus.textContent = `${action.type === 'PASS_TARGET' ? 'Pass target' : 'Pitch direction'} recorded · ${(record.response_time_ms / 1000).toFixed(2)}s · not scored`;
  document.querySelectorAll('[data-direction],[data-pass-target]').forEach(button => button.classList.remove('active'));
  const selector = action.type === 'PASS_TARGET' ? `[data-pass-target="${action.target_entity_id}"]` : `[data-direction="${action.direction}"]`;
  ui.experiencePanel.querySelector(selector)?.classList.add('active');
}

function choosePassTarget(entityId) {
  const target = meshes.get(entityId);
  if (!target?.visible || !decisionActive) return;
  decisionTargetId = entityId;
  showDecisionGuide(target.position, 0x42e8ff);
  decisionTargetId = entityId;
  recordAction({ type: 'PASS_TARGET', target_entity_id: entityId, target_identity_kind: catalog.get(entityId)?.identity_kind, correctness: null });
  updateScene();
}

const DIRECTION_OFFSETS = { LEFT: -Math.PI / 4, FORWARD: 0, RIGHT: Math.PI / 4, BACK_LEFT: -3 * Math.PI / 4, BACK: Math.PI, BACK_RIGHT: 3 * Math.PI / 4 };
function choosePitchDirection(direction) {
  if (!decisionActive || !(direction in DIRECTION_OFFSETS)) return;
  const focal = meshes.get(selectedId)?.userData.sample;
  if (!focal) return;
  const yaw = headYaw + DIRECTION_OFFSETS[direction];
  const worldDirection = new THREE.Vector3(Math.sin(yaw), 0, -Math.cos(yaw));
  const start = toWorld(focal.x_m, focal.y_m, .08);
  showDecisionGuide(start.clone().addScaledVector(worldDirection, 12), 0xffb84d);
  recordAction({
    type: 'PITCH_DIRECTION', direction,
    reference: 'user_controlled_approximate_first_person_heading',
    heading_yaw_rad: headYaw,
    pitch_unit_vector: [worldDirection.x, -worldDirection.z],
    correctness: null,
  });
}

function activateDecisionPause() {
  if (!gazeModeExplicitlyChosen) setGazeMode(GAZE_MODES.FREE, { explicit: false });
  pause();
  seek(decisionTimestampMs);
  decisionArmed = false;
  decisionActive = true;
  decisionStartedAt = performance.now();
  clearDecisionGuide();
  ui.armDecision.textContent = 'Arm pause';
  ui.decisionBannerText.textContent = `Situation frozen at ${(decisionTimestampMs / 1000).toFixed(3)}s. Select a teammate or direction.`;
  ui.decisionStatus.textContent = 'Awaiting an unscored decision…';
  ui.experiencePanel.classList.add('open');
  updateScene();
}

function armDecisionPause() {
  if (!scenario) return;
  if (!selectedId) selectPlayer(scenario.entities.find(entity => entity.role !== 'referee')?.entity_id);
  decisionActive = false;
  decisionArmed = true;
  decisionStartedAt = null;
  clearDecisionGuide();
  ui.armDecision.textContent = 'Pause armed';
  ui.decisionStatus.textContent = `Will pause exactly at ${(decisionTimestampMs / 1000).toFixed(3)}s.`;
  if (currentMs >= decisionTimestampMs) seek(0);
  cameraButton('first');
}

function openPlayerExperience() {
  ui.issuePanel.classList.remove('open');
  ui.experiencePanel.classList.add('open');
  if (!selectedId) {
    const recommendation = recommendedFocalPlayer(scenario, decisionTimestampMs);
    selectPlayer(recommendation?.entityId || scenario?.entities.find(entity => entity.role !== 'referee')?.entity_id);
  }
  cameraButton('first');
}

function selectPlayer(id) {
  if (scanningSession && id && id !== scanningSession.focal_player_id) stopScanningRecording();
  selectedId = id || null;
  ui.playerSelect.value = id || '';
  ui.experiencePlayerSelect.value = id || '';
  firstPersonHeadingInitializedFor = null;
  acceptedGazeSuggestion = null;
  pendingGazeSource = null;
  if (['third', 'first'].includes(cameraMode) && !selectedId) cameraMode = 'tactical';
  clearDecisionGuide();
  renderScanningComparison();
  updateScene();
  if (document.body.classList.contains('coach-mode-active')) updateCoachMode();
}

function updateCamera(deltaSeconds = 1 / 60) {
  if (cameraMode === 'tactical') {
    camera.position.lerp(new THREE.Vector3(0, 88, .01), .08);
    controls.target.lerp(new THREE.Vector3(0, 0, 0), .1);
    controls.enabled = false;
  } else if (cameraMode === 'third') {
    const mesh = meshes.get(selectedId);
    if (!mesh?.visible) return;
    const sample = mesh.userData.sample;
    const target = mesh.position.clone().add(new THREE.Vector3(0, 1, 0));
    if (!lastThirdPersonTarget) {
      const heading = Number.isFinite(mesh.userData.bodyHeading) ? mesh.userData.bodyHeading : 0;
      const direction = new THREE.Vector3(-Math.sin(heading), 0, -Math.cos(heading));
      camera.position.copy(target.clone().addScaledVector(direction, -7).add(new THREE.Vector3(0, 2.8, 0)));
    } else {
      // Translate the orbit with the tracked root; user orbit angle remains untouched.
      camera.position.add(target.clone().sub(lastThirdPersonTarget));
    }
    controls.target.lerp(target, 1 - Math.exp(-12 * Math.max(.001, deltaSeconds)));
    controls.enabled = true;
    lastThirdPersonTarget = target;
  } else if (cameraMode === 'first') {
    controls.enabled = false;
    const mesh = meshes.get(selectedId);
    const sample = mesh?.userData.sample;
    if (!sample) {
      if (lastFirstPersonPosition) camera.position.copy(lastFirstPersonPosition);
      else {
        camera.position.lerp(new THREE.Vector3(0, 70, 50), .2);
        camera.lookAt(0, 0, 0);
      }
      return;
    }
    if (firstPersonHeadingInitializedFor !== selectedId) {
      headYaw = gazeMode === GAZE_MODES.ORIGINAL ? 0 : approximateInitialHeading(sample, currentFrame()?.ball);
      headPitch = gazeMode === GAZE_MODES.ORIGINAL ? 0 : -.035;
      firstPersonHeadingInitializedFor = selectedId;
      gazeSource = gazeMode === GAZE_MODES.ORIGINAL ? 'unknown_historical_orientation' : 'approximate_initial_direction';
    }
    const nowMs = performance.now();
    if (!gazeStaticCapture && automaticGazeAllowed(gazeMode, nowMs, manualOverrideUntilMs) && !lookDrag) {
      const suggestion = hystereticGazeSuggestion(automaticGazeSuggestion(sample, currentFrame()), nowMs);
      if (suggestion) {
        const maximumSpeed = gazeMode === GAZE_MODES.ASSISTED
          ? DEFAULT_GAZE_CONFIG.assistedAngularSpeedRadS
          : DEFAULT_GAZE_CONFIG.headingAngularSpeedRadS;
        headYaw = advanceGazeAngle(headYaw, suggestion.yaw, deltaSeconds, maximumSpeed, DEFAULT_GAZE_CONFIG.deadZoneRad);
        headPitch = advanceGazeAngle(headPitch, suggestion.pitch, deltaSeconds, maximumSpeed * .6, DEFAULT_GAZE_CONFIG.deadZoneRad * .4);
        gazeSource = suggestion.source;
      } else gazeSource = gazeMode === GAZE_MODES.ORIGINAL
        ? 'unknown_historical_orientation'
        : 'stable_orientation_no_supported_target';
    }
    const pose = firstPersonPose(sample, eyeHeight, headYaw, headPitch);
    if (!pose) return;
    const targetPosition = new THREE.Vector3(...pose.position);
    camera.position.lerp(targetPosition, 1 - Math.exp(-18 * Math.max(.001, deltaSeconds)));
    lastFirstPersonPosition = camera.position.clone();
    ui.viewport.dataset.cameraPosition = camera.position.toArray().map(value => value.toFixed(4)).join(',');
    const lookTarget = camera.position.clone().add(new THREE.Vector3(...pose.direction));
    cameraLookMatrix.lookAt(camera.position, lookTarget, camera.up);
    desiredCameraQuaternion.setFromRotationMatrix(cameraLookMatrix);
    camera.quaternion.slerp(desiredCameraQuaternion, 1 - Math.exp(-14 * Math.max(.001, deltaSeconds)));
    captureScanningSample(currentFrame());
    if (nowMs - lastGazeUiUpdateAtMs >= 200) {
      lastGazeUiUpdateAtMs = nowMs;
      updateGazeReadout();
    }
  }
}

function cameraButton(mode) {
  const normalized = mode === 'follow' || mode === 'free' ? 'third' : mode;
  cameraMode = normalized;
  if (['third', 'first'].includes(normalized) && !selectedId) {
    const recommendation = recommendedFocalPlayer(scenario, currentMs || decisionTimestampMs);
    selectPlayer(recommendation?.entityId || scenario.entities.find(entity => entity.role !== 'referee')?.entity_id);
  }
  if (normalized === 'first') {
    firstPersonHeadingInitializedFor = null;
    ui.viewport.classList.add('first-look');
  } else {
    ui.viewport.classList.remove('first-look');
    lastFirstPersonPosition = null;
  }
  lastThirdPersonTarget = null;
  camera.fov = normalized === 'first' ? 64 : 48;
  camera.updateProjectionMatrix();
  updateScene();
  document.querySelectorAll('[data-camera]').forEach(button => button.classList.toggle('active', button.dataset.camera === normalized));
}

function resetFirstPersonView() {
  if (!scenario || !selectedId) return;
  const sample = focalSampleAt(currentFrame());
  if (!sample) return;
  headYaw = gazeMode === GAZE_MODES.ORIGINAL ? 0 : approximateInitialHeading(sample, currentFrame()?.ball);
  headPitch = gazeMode === GAZE_MODES.ORIGINAL ? 0 : -.035;
  gazeSource = gazeMode === GAZE_MODES.ORIGINAL ? 'unknown_historical_orientation' : 'reset_approximate_direction';
  manualOverrideUntilMs = 0;
  acceptedGazeSuggestion = null;
  pendingGazeSource = null;
  firstPersonHeadingInitializedFor = selectedId;
  lastFirstPersonPosition = null;
  updateScene();
}

function drawDiagnosticChart(focusId = selectedId) {
  if (!audit) return;
  const canvas = ui.diagnosticChart;
  const context = canvas.getContext('2d');
  const width = canvas.width, height = canvas.height;
  context.clearRect(0,0,width,height);
  context.fillStyle = '#07100c'; context.fillRect(0,0,width,height);
  context.strokeStyle = '#23372e'; context.lineWidth = 1;
  for (let y=25;y<height;y+=30) { context.beginPath(); context.moveTo(0,y); context.lineTo(width,y); context.stroke(); }
  let events = audit.movement_anomalies.filter(item => !focusId || item.entity_id === focusId);
  if (!events.length) events = audit.movement_anomalies;
  const maxSpeed = Math.max(70,...events.map(item=>item.implied_speed_mps));
  events.forEach(item => {
    const x = item.from_frame / 249 * width;
    const y = height - 18 - item.implied_speed_mps / maxSpeed * (height - 35);
    context.strokeStyle = item.classification === 'calibration/projection instability' ? '#ffb84d' : '#b8ff3d';
    context.beginPath(); context.moveTo(x,height-18); context.lineTo(x,y); context.stroke();
  });
  context.fillStyle='#91a69b'; context.font='11px ui-monospace,monospace';
  context.fillText(focusId ? `${focusId} · speed triggers` : 'all speed triggers',10,14);
  context.fillStyle='#b8ff3d'; context.fillText('speed',330,14); context.fillStyle='#ffb84d'; context.fillText('calibration-dominant',380,14);
}

function jumpToIssue(frameId, entityId) {
  pause();
  const frame = scenario.frames.find(item => item.frame_id === frameId) || scenario.frames[0];
  seek(frame.scenario_time_ms);
  const mapped = catalog.has(entityId) ? entityId : (catalog.has('proposal:physical:31-32') && ['track:31','track:32'].includes(entityId) ? 'proposal:physical:31-32' : null);
  if (mapped) selectPlayer(mapped);
  drawDiagnosticChart(entityId);
}

function renderIssues() {
  if (!audit) return;
  ui.issueCount.textContent = audit.duplicate_pairs.length + audit.movement_anomalies.length;
  ui.issueSummary.innerHTML = `<div><strong>${audit.confirmed_duplicate_pairs}</strong>confirmed duplicate</div><div><strong>${audit.calibration_related_count}</strong>calibration-related</div><div><strong>${audit.unknown_count}</strong>unresolved motion</div>`;
  const issues = issueTab === 'duplicates' ? audit.duplicate_pairs : audit.movement_anomalies;
  ui.issueList.innerHTML = issues.map((item,index) => {
    if (issueTab === 'duplicates') {
      const decision = item.decision.startsWith('A_') ? 'CONFIRMED' : (item.decision.startsWith('B_') ? 'DIFFERENT' : 'AMBIGUOUS');
      return `<button class="issue-row" data-issue-index="${index}"><span class="issue-frame">F${item.representative_frame}</span><span><strong>${item.entity_ids.join(' / ')}</strong><small>IoU ${item.median_bbox_iou} · ${item.median_pitch_distance_m}m · ${item.overlap_frames} overlap frames</small></span><span class="severity">${decision}</span></button>`;
    }
    return `<button class="issue-row" data-issue-index="${index}"><span class="issue-frame">F${item.from_frame}</span><span><strong>${item.entity_id} · ${item.implied_speed_mps.toFixed(1)} m/s</strong><small>${item.classification} · Δ ${item.distance_m.toFixed(2)}m / ${item.gap_ms}ms</small></span><span class="severity">${item.classification_confidence}</span></button>`;
  }).join('');
  ui.issueList.querySelectorAll('.issue-row').forEach((button,index) => {
    button.onclick = () => {
      const item = issues[index];
      jumpToIssue(issueTab === 'duplicates' ? item.representative_frame : item.from_frame, issueTab === 'duplicates' ? item.entity_ids[0] : item.entity_id);
    };
  });
  drawDiagnosticChart();
}

function seek(ms) {
  currentMs = Math.min(scenario.duration_ms, Math.max(0, ms));
  if (videoReady) ui.sourceVideo.currentTime = (sourceStartMs() + currentMs) / 1000;
  updateScene();
}

function pause() {
  playing = false;
  ui.sourceVideo.pause();
  ui.playButton.textContent = '▶ Play';
}

async function togglePlay() {
  if (!scenario) return;
  if (playing) { pause(); return; }
  if (decisionActive) {
    decisionActive = false;
    decisionStartedAt = null;
    clearDecisionGuide();
    ui.decisionStatus.textContent = 'Decision state released; replay resumed.';
  }
  if (currentMs >= scenario.duration_ms) seek(0);
  playing = true;
  ui.playButton.textContent = '❚❚ Pause';
  ui.sourceVideo.playbackRate = speed;
  if (videoReady) {
    ui.sourceVideo.currentTime = (sourceStartMs() + currentMs) / 1000;
    try { await ui.sourceVideo.play(); } catch (error) { console.warn('Video playback unavailable; using clock fallback.', error); }
  }
  lastClock = performance.now();
}

function loadVideo() {
  videoReady = false;
  ui.videoLoading.style.display = 'grid';
  const video = scenario.source?.video;
  if (!video?.uri) {
    ui.videoLoading.innerHTML = 'No source video mapping in this scenario.';
    return;
  }
  ui.sourceVideo.src = video.uri;
  ui.sourceVideo.load();
  ui.mappingReadout.textContent = `scenario + ${sourceStartMs()} ms → source · ${video.fps} fps`;
  ui.sourceVideo.onloadedmetadata = () => {
    videoReady = true;
    ui.videoLoading.style.display = 'none';
    ui.sourceVideo.currentTime = sourceStartMs() / 1000;
    ui.syncReadout.textContent = 'TIMESTAMP-LOCKED';
    drawVideoOverlay(scenario.frames[0]);
  };
  ui.sourceVideo.onerror = () => { ui.videoLoading.innerHTML = 'Mapped source video could not be loaded.'; };
}

async function loadScenario(data) {
  if (!data) throw new Error('Selected scenario is not available yet');
  scenario = data;
  if (!scenario.frames?.length) throw new Error('Scenario contains no frames');
  footballMotion = buildFootballMotion(scenario);
  scenarioFrameIndices = new Map(scenario.frames.map((frame, index) => [frame,index]));
  currentMs = 0;
  decisionActive = false;
  decisionArmed = false;
  clearDecisionGuide();
  pause();
  ui.timeline.max = scenario.duration_ms / 1000;
  ui.decisionTime.max = scenario.duration_ms / 1000;
  decisionTimestampMs = Math.min(5000, scenario.duration_ms);
  ui.decisionTime.value = decisionTimestampMs / 1000;
  ui.decisionTimeReadout.textContent = `${(decisionTimestampMs / 1000).toFixed(3)} s`;
  ui.durationReadout.textContent = `scenario ${(scenario.duration_ms / 1000).toFixed(2)} s`;
  ui.scenarioTitle.textContent = scenario.title;
  ui.dataBadge.textContent = scenario.data_kind.includes('real') ? 'REAL RECONSTRUCTED TRACKING' : 'SYNTHETIC / EXTERNAL';
  ui.sourceNote.textContent = `${scenario.data_kind.replaceAll('_', ' ')} · ${scenario.coordinate_system.id}`;
  createEntities();
  loadVideo();
  updateScene();
  ui.loading.style.display = 'none';
  if (document.body.classList.contains('coach-mode-active')) updateCoachMode();
}

async function loadDefault() {
  try {
    const [response,fullResponse,auditResponse,correctedResponse,cvResponse,headResponse,scanResponse,statusResponse] = await Promise.all([
      fetch('/data/sample_match_10s.json'), fetch('/data/sample_match_30s.json'),
      fetch('/data/phase3d12_audit.json'),
      fetch('/data/phase3d12_corrected.json'), fetch('/data/cv_reliability_experimental.json'),
      fetch('/data/historical_head_orientation.json'),
      fetch('/data/training_scanning_session.json'),
      fetch('/data/phase3d19_status.json'),
    ]);
    if (!response.ok) throw new Error(`${response.status}`);
    originalScenario = await response.json();
    if (fullResponse.ok) fullScenario = await fullResponse.json();
    if (auditResponse.ok) audit = await auditResponse.json();
    if (correctedResponse.ok) correctedScenario = await correctedResponse.json();
    if (cvResponse.ok) cvReliabilityScenario = await cvResponse.json();
    if (headResponse.ok) {
      historicalHeadData = await headResponse.json();
      historicalOrientationIndex = new Map([
        ...(historicalHeadData.orientations || []),
        ...(historicalHeadData.coach_authored_keyframes || []),
      ].map(item => [`${item.entity_id}:${item.frame_id}`, item]));
    }
    if (scanResponse.ok) coachScanningSession = await scanResponse.json();
    if (statusResponse.ok) continuousStatus = await statusResponse.json();
    const useFullScenario = initialQuery.get('scenario') === 'full-30s' && fullScenario;
    await loadScenario(useFullScenario || originalScenario);
    if (useFullScenario) ui.scenarioVariant.value = 'full-30s';
    renderIssues();
    renderScanningComparison();
    const query = new URLSearchParams(location.search);
    if (query.has('t')) seek(Number(query.get('t')) * 1000);
    if (query.has('player')) selectPlayer(query.get('player'));
    if (query.has('experience')) openPlayerExperience();
    if (['tactical', 'third', 'first', 'free', 'follow'].includes(query.get('camera'))) cameraButton(query.get('camera'));
    if (Object.values(GAZE_MODES).includes(query.get('gaze'))) setGazeMode(query.get('gaze'));
    if (query.has('gaze-static')) settleGazeForStaticCapture();
    if (query.has('pause-decision')) activateDecisionPause();
    if (query.has('coach')) openCoachMode();
    if (query.has('immersive')) enterImmersiveTraining({ timestampMs: currentMs });
    if (query.has('locomotion-compare')) toggleLocomotionComparison(true);
    if (query.get('play') === '1') void togglePlay();
  } catch (error) {
    ui.loading.innerHTML = `Could not load scenario: ${error.message}`;
  }
}

function animate(now) {
  requestAnimationFrame(animate);
  const frameWorkStartedAt = performance.now();
  const elapsed = Math.min(100, now - lastClock);
  lastClock = now;
  if (playing && scenario) {
    const previousMs = currentMs;
    const nextMs = videoReady && !ui.sourceVideo.paused ? ui.sourceVideo.currentTime * 1000 - sourceStartMs() : currentMs + elapsed * speed;
    if (decisionArmed && crossedDecisionTimestamp(previousMs, nextMs, decisionTimestampMs)) {
      activateDecisionPause();
    } else currentMs = nextMs;
    if (currentMs >= scenario.duration_ms) { currentMs = scenario.duration_ms; pause(); }
    if (!decisionActive) updateScene();
  }
  updateCamera(Math.max(.001, elapsed / 1000));
  renderFrameOrdinal += 1;
  if (playing) {
    const updateStartedAt = performance.now();
    riggedControllers.forEach((controller, id) => {
      const budget = riggedUpdateBudget.get(id) || { elapsedSeconds: 0 };
      budget.elapsedSeconds += Math.max(.001, elapsed / 1000);
      riggedUpdateBudget.set(id, budget);
      const interval = QUALITY_UPDATE_INTERVAL[controller.qualityLevel];
      if (!controller.root.visible || !Number.isFinite(interval) || renderFrameOrdinal % interval !== 0) return;
      controller.update(budget.elapsedSeconds, controller.qualityLevel === 'HIGH');
      budget.elapsedSeconds = 0;
      const mesh = meshes.get(id);
      if (mesh) mesh.userData.animationState = controller.animationState;
    });
    animationUpdateTotalMs += performance.now() - updateStartedAt;
    animationUpdateSamples += 1;
  }
  if (cameraMode !== 'first') controls.update();
  const renderStartedAt = performance.now();
  renderer.render(scene, camera);
  if (document.body.classList.contains('locomotion-compare')) legacyRenderer.render(legacyScene, camera);
  rendererSubmitTotalMs += performance.now() - renderStartedAt;
  performanceFrameCount += 1;
  performanceFrameTimeTotalMs += elapsed;
  performanceFrameWorkTotalMs += performance.now() - frameWorkStartedAt;
  if (now - performanceWindowStartedAt >= 1000) {
    ui.viewport.dataset.fps = (performanceFrameCount * 1000 / (now - performanceWindowStartedAt)).toFixed(1);
    ui.viewport.dataset.drawCalls = String(renderer.info.render.calls);
    ui.viewport.dataset.triangles = String(renderer.info.render.triangles);
    if (performance.memory?.usedJSHeapSize) ui.viewport.dataset.jsHeapUsedMb = (performance.memory.usedJSHeapSize / 1048576).toFixed(1);
    ui.viewport.dataset.frameIntervalMs = (performanceFrameTimeTotalMs / Math.max(1, performanceFrameCount)).toFixed(2);
    ui.viewport.dataset.cpuFrameWorkMs = (performanceFrameWorkTotalMs / Math.max(1, performanceFrameCount)).toFixed(3);
    ui.viewport.dataset.rendererSubmitMs = (rendererSubmitTotalMs / Math.max(1, performanceFrameCount)).toFixed(3);
    ui.viewport.dataset.animationUpdateMs = (animationUpdateTotalMs / Math.max(1, animationUpdateSamples)).toFixed(3);
    ui.viewport.dataset.riggedAssetLoadMs = riggedAssetLoadMs == null ? '' : riggedAssetLoadMs.toFixed(1);
    performanceWindowStartedAt = now;
    performanceFrameCount = 0;
    performanceFrameTimeTotalMs = 0;
    performanceFrameWorkTotalMs = 0;
    rendererSubmitTotalMs = 0;
    animationUpdateTotalMs = 0;
    animationUpdateSamples = 0;
  }
}

function resize() {
  const width = ui.viewport.clientWidth;
  const height = ui.viewport.clientHeight;
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  renderer.setSize(width, height);
  if (ui.legacyViewport.clientWidth && ui.legacyViewport.clientHeight) {
    legacyRenderer.setSize(ui.legacyViewport.clientWidth, ui.legacyViewport.clientHeight);
  }
  if (scenario) drawVideoOverlay(nearestFrame(...framePair(currentMs)));
}

ui.playButton.onclick = togglePlay;
window.addEventListener('keydown', event => {
  if (cinematic && event.code === 'Space' && !event.repeat) {
    event.preventDefault();
    void togglePlay();
  }
});
ui.resetButton.onclick = () => { pause(); seek(0); };
ui.prevButton.onclick = () => { pause(); seek(currentMs - 1000 / scenario.nominal_fps); };
ui.nextButton.onclick = () => { pause(); seek(currentMs + 1000 / scenario.nominal_fps); };
ui.speedSelect.onchange = event => { speed = Number(event.target.value); ui.sourceVideo.playbackRate = speed; };
ui.riggedAvatarToggle.onclick = () => setRiggedAvatarsEnabled(!riggedAvatarsEnabled);
ui.avatarQuality.value = avatarQualityMode;
ui.avatarQuality.onchange = () => {
  avatarQualityMode = ui.avatarQuality.value;
  updateScene();
};
ui.timeline.oninput = event => { if (!scenario) return; pause(); decisionActive = false; decisionArmed = false; clearDecisionGuide(); seek(Number(event.target.value) * 1000); };
ui.playerSelect.onchange = event => selectPlayer(event.target.value);
ui.experiencePlayerSelect.onchange = event => selectPlayer(event.target.value);
document.querySelectorAll('[data-camera]').forEach(button => { button.onclick = () => cameraButton(button.dataset.camera); });
ui.fileInput.onchange = async event => { const file = event.target.files[0]; if (file) await loadScenario(JSON.parse(await file.text())); };
[ui.toggleIds, ui.toggleCoords, ui.toggleTrails, ui.toggleVelocity, ui.toggleAnimationState, ui.toggleUncertainty, ui.toggleRejected].forEach(input => { input.onchange = updateScene; });
ui.issueButton.onclick = () => { ui.experiencePanel.classList.remove('open'); ui.issuePanel.classList.toggle('open'); };
ui.closeIssues.onclick = () => ui.issuePanel.classList.remove('open');
ui.experienceButton.onclick = openPlayerExperience;
function toggleLocomotionComparison(force) {
  const active = typeof force === 'boolean' ? force : !document.body.classList.contains('locomotion-compare');
  document.body.classList.toggle('locomotion-compare', active);
  ui.locomotionCompare.setAttribute('aria-pressed', String(active));
  requestAnimationFrame(resize);
}
ui.locomotionCompare.onclick = () => toggleLocomotionComparison();
ui.immersiveButton.onclick = () => {
  if (!selectedId) {
    const recommendation = recommendedFocalPlayer(scenario, currentMs || decisionTimestampMs);
    selectPlayer(recommendation?.entityId || scenario.entities.find(entity => entity.role !== 'referee')?.entity_id);
  }
  enterImmersiveTraining();
};
ui.exitImmersive.onclick = exitImmersiveTraining;
ui.immersiveWarningBadge.onclick = () => ui.experiencePanel.classList.toggle('open');
ui.coachButton.onclick = openCoachMode;
ui.closeCoach.onclick = () => document.body.classList.remove('coach-mode-active');
ui.closeExperience.onclick = () => ui.experiencePanel.classList.remove('open');
ui.eyeHeight.oninput = event => { eyeHeight = Number(event.target.value); ui.eyeHeightReadout.textContent = `${eyeHeight.toFixed(2)} m`; };
ui.lookSensitivity.oninput = event => { lookSensitivity = Number(event.target.value); ui.lookSensitivityReadout.textContent = `${lookSensitivity.toFixed(2)}×`; };
ui.decisionTime.oninput = event => { decisionTimestampMs = Number(event.target.value) * 1000; ui.decisionTimeReadout.textContent = `${(decisionTimestampMs / 1000).toFixed(3)} s`; decisionArmed = false; ui.armDecision.textContent = 'Arm pause'; };
ui.jumpDecision.onclick = () => { pause(); decisionActive = false; decisionArmed = false; clearDecisionGuide(); seek(decisionTimestampMs); };
ui.resetLook.onclick = resetFirstPersonView;
ui.armDecision.onclick = armDecisionPause;
ui.gazeModeControls.querySelectorAll('[data-gaze-mode]').forEach(button => {
  button.onclick = () => setGazeMode(button.dataset.gazeMode);
});
ui.startScanRecording.onclick = startScanningRecording;
ui.stopScanRecording.onclick = stopScanningRecording;
ui.downloadScanSession.onclick = () => {
  if (scanningSession) stopScanningRecording();
  if (!completedScanningSession) return;
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([JSON.stringify(completedScanningSession, null, 2)], { type: 'application/json' }));
  link.download = `replay_scanning_${completedScanningSession.session_id}.json`;
  link.click();
  URL.revokeObjectURL(link.href);
};
ui.directionTargets.querySelectorAll('[data-direction]').forEach(button => { button.onclick = () => choosePitchDirection(button.dataset.direction); });
ui.downloadDecisions.onclick = () => {
  const payload = {
    schema_version: 'replay.player-experience-decision-set.v1',
    generated_at: new Date().toISOString(),
    claim_boundary: 'User-selected actions are unscored and do not alter reconstructed observations.',
    decisions: decisionRecords,
  };
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' }));
  link.download = `replay_decisions_${scenario?.scenario_id || 'scenario'}.json`;
  link.click();
  URL.revokeObjectURL(link.href);
};
ui.clearDecisions.onclick = () => {
  decisionRecords = [];
  persistDecisions();
  ui.decisionStatus.textContent = 'Local decision records cleared.';
};
document.querySelectorAll('[data-issue-tab]').forEach(button => { button.onclick = () => { issueTab=button.dataset.issueTab; document.querySelectorAll('[data-issue-tab]').forEach(item=>item.classList.toggle('active',item===button)); renderIssues(); }; });
ui.scenarioVariant.onchange = async event => {
  const time=currentMs;
  const variants={original:originalScenario,'full-30s':fullScenario,corrected:correctedScenario,'cv-reliability':cvReliabilityScenario};
  const selected=variants[event.target.value];
  if (!selected) return;
  await loadScenario(selected);
  seek(time);
  renderIssues();
};
ui.coachScenario.onchange = async event => {
  const variants = { original: originalScenario, 'full-30s': fullScenario, corrected: correctedScenario, 'cv-reliability': cvReliabilityScenario };
  const selected = variants[event.target.value];
  if (!selected) return;
  await loadScenario(selected);
  ui.scenarioVariant.value = event.target.value;
  coachSelectedTimeMs = Math.min(coachSelectedTimeMs, scenario.duration_ms);
  if (!selectedId || !catalog.has(selectedId)) selectPlayer(scenario.entities.find(entity => entity.role !== 'referee')?.entity_id);
  updateCoachMode();
};
ui.coachPlayer.onchange = event => { selectPlayer(event.target.value); updateCoachMode(); };
ui.coachMapMetric.onchange = updateCoachMode;
ui.coachTrajectory.onchange = drawCoachHeatmap;
ui.launchTraining.onclick = launchSelectedTrainingMoment;
ui.launchEvidenceTraining.onclick = launchSelectedTrainingMoment;
ui.openEvidenceVideo.onclick = () => {
  playing = false;
  ui.playButton.textContent = '▶ Play';
  document.body.classList.remove('coach-mode-active');
  seek(coachSelectedTimeMs);
  updateScene();
};
ui.coachEventFilters.addEventListener('click', event => {
  const button = event.target.closest('[data-event-filter]');
  if (!button) return;
  coachEventFilter = button.dataset.eventFilter;
  ui.coachEventFilters.querySelectorAll('[data-event-filter]').forEach(item => item.classList.toggle('active', item === button));
  renderCoachTags();
});
ui.candidateFilters.addEventListener('click', event => {
  const button = event.target.closest('[data-candidate-filter]');
  if (!button) return;
  tacticalCandidateFilter = button.dataset.candidateFilter;
  ui.candidateFilters.querySelectorAll('[data-candidate-filter]').forEach(item => item.classList.toggle('active', item === button));
  renderCandidateQueue();
});
ui.candidateTimeline.addEventListener('pointerdown', event => {
  const bounds = ui.candidateTimeline.getBoundingClientRect();
  const ratio = Math.min(1, Math.max(0, (event.clientX - bounds.left) / bounds.width));
  const target = Math.round(ratio * scenario.duration_ms);
  const nearest = selectedConsolidatedEvents().reduce((best, item) => !best || Math.abs(item.representative_timestamp_ms - target) < Math.abs(best.representative_timestamp_ms - target) ? item : best, null);
  coachSelectedTimeMs = nearest && Math.abs(nearest.representative_timestamp_ms - target) <= 700 ? nearest.representative_timestamp_ms : target;
  updateCoachMode();
});
ui.candidateList.addEventListener('click', event => {
  const button = event.target.closest('[data-candidate-action]');
  if (!button) return;
  const consolidated = consolidatedEventSet?.events.find(item => item.event_id === button.dataset.eventId);
  if (!consolidated) return;
  coachSelectedTimeMs = consolidated.representative_timestamp_ms;
  const action = button.dataset.candidateAction;
  if (action === 'review') {
    try {
      const parseJudgment = value => value === 'true' ? true : value === 'false' ? false : 'UNCERTAIN';
      const review = reviewConsolidatedEvent(consolidated, {
        reviewer: 'local-coach',
        geometricEventOccurred: parseJudgment(ui.eventOccurred.value),
        tacticalRelevance: ui.eventRelevance.value,
        sufficientEvidence: parseJudgment(ui.eventEvidenceSufficient.value),
        categoryCorrect: parseJudgment(ui.eventCategoryCorrect.value),
        correctedCategory: ui.candidateCorrectionCategory.value,
        coachInterpretation: ui.candidateReviewNote.value,
      });
      consolidatedEventReviews.push(review);
      localStorage.setItem(CONSOLIDATED_REVIEWS_STORAGE_KEY, JSON.stringify(consolidatedEventReviews));
      ui.candidateSummary.textContent = `Review saved for ${consolidated.category.replaceAll('_', ' ')}. Occurrence, relevance, evidence sufficiency, and category correctness remain separate.`;
      renderCandidateQueue();
    } catch (error) { ui.candidateSummary.textContent = error.message; }
  } else if (action === 'annotate') {
    pendingSourceEventId = consolidated.event_id;
    ui.coachTagCategory.value = 'INSUFFICIENT_EVIDENCE';
    ui.coachTagLabel.value = 'UNCERTAIN';
    ui.coachEventDescription.value = `Coach interpretation of ${consolidated.category.replaceAll('_', ' ').toLowerCase()} consolidated event.`;
    ui.coachTagNote.value = ui.candidateReviewNote.value;
    ui.coachTagStatus.textContent = `Consolidated event loaded into the coach-authored form at ${(consolidated.representative_timestamp_ms / 1000).toFixed(3)}s. Edit the interpretation before saving.`;
    renderEvidenceSnapshot();
  } else if (action === 'train') {
    const review = latestConsolidatedReview(consolidated.event_id);
    if (review?.training_eligible) launchSelectedTrainingMoment();
  } else {
    ui.candidateCorrectionCategory.value = consolidated.category;
    updateCoachMode();
  }
});
ui.coachContributionTimeline.addEventListener('pointerdown', event => {
  const bounds = ui.coachContributionTimeline.getBoundingClientRect();
  const ratio = Math.min(1, Math.max(0, (event.clientX - bounds.left) / bounds.width));
  coachSelectedTimeMs = Math.round(ratio * scenario.duration_ms);
  const events = selectedContributionEvents();
  const nearest = events.reduce((best, item) => !best || Math.abs(item.scenario_timestamp_ms - coachSelectedTimeMs) < Math.abs(best.scenario_timestamp_ms - coachSelectedTimeMs) ? item : best, null);
  if (nearest && Math.abs(nearest.scenario_timestamp_ms - coachSelectedTimeMs) <= 500) coachSelectedTimeMs = nearest.scenario_timestamp_ms;
  updateCoachMode();
});
ui.coachMovementTimeline.addEventListener('pointerdown', event => {
  if (!coachAnalysis?.trajectory.length) return;
  const bounds = ui.coachMovementTimeline.getBoundingClientRect();
  const ratio = Math.min(1, Math.max(0, (event.clientX - bounds.left - 22 * bounds.width / ui.coachMovementTimeline.width) / (bounds.width - 44 * bounds.width / ui.coachMovementTimeline.width)));
  const target = ratio * scenario.duration_ms;
  const nearest = coachAnalysis.trajectory.reduce((best, point) =>
    !best || Math.abs(point.scenario_time_ms - target) < Math.abs(best.scenario_time_ms - target) ? point : best, null);
  if (nearest) coachSelectedTimeMs = nearest.scenario_time_ms;
  updateCoachMode();
});
ui.coachHeatmap.addEventListener('pointerdown', event => {
  if (!coachAnalysis?.trajectory.length) return;
  const bounds = ui.coachHeatmap.getBoundingClientRect();
  const scaleX = ui.coachHeatmap.width / bounds.width, scaleY = ui.coachHeatmap.height / bounds.height;
  const px = (event.clientX - bounds.left) * scaleX, py = (event.clientY - bounds.top) * scaleY;
  const nearest = coachAnalysis.trajectory.reduce((best, point) => {
    const mapped = pitchPoint(ui.coachHeatmap, point.x_m, point.y_m);
    const distance = Math.hypot(mapped.x - px, mapped.y - py);
    return !best || distance < best.distance ? { point, distance } : best;
  }, null);
  if (nearest && nearest.distance <= 35) coachSelectedTimeMs = nearest.point.scenario_time_ms;
  updateCoachMode();
});
ui.coachScanFile.onchange = async event => {
  const file = event.target.files[0];
  if (!file) return;
  coachScanningSession = JSON.parse(await file.text());
  updateCoachMode();
};
ui.saveCoachTag.onclick = () => {
  try {
    const alternativeDescription = ui.coachAlternativeDescription.value.trim();
    const tag = createContributionEvent({
      scenario, entityId: selectedId, scenarioTimeMs: coachSelectedTimeMs,
      category: ui.coachTagCategory.value, label: ui.coachTagLabel.value,
      description: ui.coachEventDescription.value,
      tacticalRole: ui.coachRole.value || null,
      coachInstruction: ui.coachInstruction.value || null,
      formation: ui.coachFormation.value || null,
      matchPhase: ui.coachMatchPhase.value || null,
      coachNote: ui.coachTagNote.value,
      alternativeMovement: alternativeDescription ? {
        description: alternativeDescription,
        target_x_m: ui.coachAlternativeX.value === '' ? null : Number(ui.coachAlternativeX.value),
        target_y_m: ui.coachAlternativeY.value === '' ? null : Number(ui.coachAlternativeY.value),
      } : null,
      sourceEventId: pendingSourceEventId,
    });
    coachTags.push(tag);
    localStorage.setItem(COACH_EVENTS_STORAGE_KEY, JSON.stringify(coachTags));
    ui.coachEventDescription.value = '';
    ui.coachTagNote.value = '';
    ui.coachAlternativeDescription.value = '';
    ui.coachAlternativeX.value = '';
    ui.coachAlternativeY.value = '';
    pendingSourceEventId = null;
    ui.coachTagStatus.textContent = `${tag.tactical_interpretation.category.replaceAll('_', ' ')} saved as DRAFT at ${(tag.scenario_timestamp_ms / 1000).toFixed(3)}s · coach-authored · unscored.`;
    renderCoachTags();
  } catch (error) {
    ui.coachTagStatus.textContent = error.message;
  }
};
ui.coachTagList.addEventListener('click', event => {
  const button = event.target.closest('[data-event-action]');
  if (!button) return;
  const contribution = coachTags.find(item => item.event_id === button.dataset.eventId);
  if (!contribution) return;
  coachSelectedTimeMs = contribution.scenario_timestamp_ms;
  if (button.dataset.eventAction === 'review') {
    const reviewStatus = button.dataset.reviewStatus;
    const reviewed = reviewContributionEvent(contribution, {
      status: reviewStatus, reviewer: 'local-coach',
      note: 'Explicit coach decision in Phase 3D 1.6 review workflow.',
    });
    coachTags[coachTags.indexOf(contribution)] = reviewed;
    localStorage.setItem(COACH_EVENTS_STORAGE_KEY, JSON.stringify(coachTags));
    ui.coachTagStatus.textContent = `Coach review set to ${reviewStatus.replaceAll('_', ' ')} at ${(reviewed.scenario_timestamp_ms / 1000).toFixed(3)}s. No automatic rating was created.`;
    updateCoachMode();
  } else if (button.dataset.eventAction === 'train' && contribution.training_eligible) {
    launchSelectedTrainingMoment();
  } else {
    updateCoachMode();
  }
});

renderer.domElement.addEventListener('pointerdown', event => {
  if (cameraMode === 'first') {
    if (decisionActive && !ui.allowPostPauseScan.checked) {
      ui.headLookReadout.textContent = 'Post-pause scanning is disabled by the coach setting.';
      return;
    }
    lookDrag = { x: event.clientX, y: event.clientY, startX: event.clientX, startY: event.clientY, pointerId: event.pointerId };
    manualOverrideUntilMs = Number.POSITIVE_INFINITY;
    gazeSource = 'manual_override';
    updateGazeReadout();
    renderer.domElement.setPointerCapture?.(event.pointerId);
    return;
  }
  const bounds = renderer.domElement.getBoundingClientRect();
  pointer.set((event.clientX - bounds.left) / bounds.width * 2 - 1, -(event.clientY - bounds.top) / bounds.height * 2 + 1);
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObjects([...meshes.values()], true);
  if (!hits[0]) return;
  let object = hits[0].object;
  while (object.parent && !object.userData.entityId) object = object.parent;
  if (object.userData.entityId) selectPlayer(object.userData.entityId);
});

renderer.domElement.addEventListener('pointermove', event => {
  if (!lookDrag || cameraMode !== 'first') return;
  const dx = event.clientX - lookDrag.x;
  const dy = event.clientY - lookDrag.y;
  lookDrag.x = event.clientX;
  lookDrag.y = event.clientY;
  headYaw -= dx * .004 * lookSensitivity;
  headPitch = Math.max(-Math.PI * .44, Math.min(Math.PI * .44, headPitch - dy * .0032 * lookSensitivity));
});

renderer.domElement.addEventListener('pointerup', event => {
  if (!lookDrag) return;
  const clickDistance = Math.hypot(event.clientX - lookDrag.startX, event.clientY - lookDrag.startY);
  lookDrag = null;
  manualOverrideUntilMs = performance.now() + DEFAULT_GAZE_CONFIG.manualOverrideMs;
  gazeSource = 'manual_override_cooldown';
  updateGazeReadout();
  renderer.domElement.releasePointerCapture?.(event.pointerId);
  if (!decisionActive || clickDistance > 5) return;
  const bounds = renderer.domElement.getBoundingClientRect();
  pointer.set((event.clientX - bounds.left) / bounds.width * 2 - 1, -(event.clientY - bounds.top) / bounds.height * 2 + 1);
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObjects([...meshes.values()], true);
  if (!hits[0]) return;
  let object = hits[0].object;
  while (object.parent && !object.userData.entityId) object = object.parent;
  const targetId = object.userData.entityId;
  if (targetId && catalog.get(targetId)?.team_id === catalog.get(selectedId)?.team_id && targetId !== selectedId) choosePassTarget(targetId);
});

ui.videoOverlay.addEventListener('pointerdown', event => {
  const bounds = ui.videoOverlay.getBoundingClientRect();
  const x = event.clientX - bounds.left;
  const y = event.clientY - bounds.top;
  const hits = lastOverlayBoxes.filter(box => x >= box.x && x <= box.x + box.width && y >= box.y && y <= box.y + box.height).sort((a, b) => a.width * a.height - b.width * b.height);
  if (hits[0]) selectPlayer(hits[0].entityId);
});

window.addEventListener('resize', resize);
try {
  const stored = JSON.parse(localStorage.getItem('replay-player-experience-decisions') || '[]');
  decisionRecords = Array.isArray(stored) ? stored : [];
} catch { decisionRecords = []; }
try {
  const storedTags = JSON.parse(localStorage.getItem(COACH_EVENTS_STORAGE_KEY) || '[]');
  coachTags = Array.isArray(storedTags) ? storedTags : [];
} catch { coachTags = []; }
try {
  const storedReviews = JSON.parse(localStorage.getItem(CONSOLIDATED_REVIEWS_STORAGE_KEY) || '[]');
  consolidatedEventReviews = Array.isArray(storedReviews) ? storedReviews : [];
} catch { consolidatedEventReviews = []; }
persistDecisions();
resize();
setRiggedAvatarsEnabled(riggedAvatarsEnabled);
loadDefault();
requestAnimationFrame(animate);
