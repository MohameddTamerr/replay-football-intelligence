import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import {
  AUTHORED_CLIP_BINDINGS, UNSUPPORTED_AUTHORED_STATES, createRiggedCharacter, directionalPresentation,
  loadRiggedLocomotionAssets,
} from './riggedLocomotion.js';

const viewport = document.getElementById('labViewport');
const loading = document.getElementById('loading');
const stateTitle = document.getElementById('stateTitle');
const clipReadout = document.getElementById('clipReadout');
const speedInput = document.getElementById('speed');
const speedReadout = document.getElementById('speedReadout');
const footToggle = document.getElementById('footStabilization');
const footCorrection = document.getElementById('footCorrection');
const performanceReadout = document.getElementById('performance');
const footMetricsReadout = document.getElementById('footMetrics');
const resetFootMetrics = document.getElementById('resetFootMetrics');
const states = ['IDLE','WALK','JOG','RUN','SPRINT','STOP',...UNSUPPORTED_AUTHORED_STATES];
const defaultSpeeds = {
  IDLE:0, WALK:1.35, JOG:3.2, RUN:5.4, SPRINT:7.8, STOP:0,
  TURN_LEFT:0, TURN_RIGHT:0, STRAFE_LEFT:1.35, STRAFE_RIGHT:1.35, BACKPEDAL:1.35,
};

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x07110d);
scene.fog = new THREE.Fog(0x07110d, 18, 38);
const camera = new THREE.PerspectiveCamera(42, 1, .05, 80);
camera.position.set(4.2, 2.7, 5.6);
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.shadowMap.enabled = true;
viewport.prepend(renderer.domElement);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true; controls.target.set(0, 1, 0); controls.minDistance = 2.2; controls.maxDistance = 14;
scene.add(new THREE.HemisphereLight(0xdffff1, 0x173323, 3));
const sun = new THREE.DirectionalLight(0xffffff, 3.2); sun.position.set(-4, 9, 4); sun.castShadow = true; scene.add(sun);
const floor = new THREE.Mesh(new THREE.PlaneGeometry(24, 16), new THREE.MeshStandardMaterial({ color: 0x257849, roughness: .9 }));
floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true; scene.add(floor);
const grid = new THREE.GridHelper(24, 24, 0xc9ffe0, 0x3b7556); grid.position.y = .006; scene.add(grid);

let character = null;
let currentState = 'IDLE';
let syntheticZ = 3;
let frames = 0;
let frameWindow = performance.now();
const clock = new THREE.Clock();

function selectState(state) {
  currentState = state;
  const authored = Object.hasOwn(AUTHORED_CLIP_BINDINGS, state);
  const speed = defaultSpeeds[state] ?? 0;
  speedInput.value = String(speed);
  speedReadout.value = `${speed.toFixed(1)} m/s`;
  document.querySelectorAll('.states button').forEach(button => button.classList.toggle('active', button.dataset.state === state));
  const estimate = { entity_id:'synthetic:test', timestamp_ms:null, position:{x_m:0,y_m:0}, motion_state:state, reliable:true };
  const result = character?.transitionTo(state, speed, estimate, { visual_motion_state:state });
  syntheticZ = 3;
  if (character) { character.root.position.z = syntheticZ; character.resetFootMetrics(); }
  stateTitle.textContent = state;
  clipReadout.textContent = authored
    ? `${result?.authored_clip || 'loading'} · authored, in-place`
    : `${result?.authored_clip || 'loading'} · ${result?.animation_direction_provenance || 'approximate visual fallback'} · NOT historical directional motion`;
}

for (const state of states) {
  const button = document.createElement('button'); button.textContent = state.replaceAll('_',' '); button.dataset.state = state;
  if (!Object.hasOwn(AUTHORED_CLIP_BINDINGS, state)) button.classList.add('unsupported');
  button.onclick = () => selectState(state); document.getElementById('stateButtons').appendChild(button);
}

speedInput.oninput = () => {
  const speed = Number(speedInput.value); speedReadout.value = `${speed.toFixed(1)} m/s`;
  if (!character) return;
  character.transitionTo(currentState, speed, { entity_id:'synthetic:test', position:{x_m:0,y_m:0}, motion_state:currentState, reliable:true }, { visual_motion_state:currentState });
};
resetFootMetrics.onclick = () => character?.resetFootMetrics();

function resize() {
  const width = viewport.clientWidth, height = viewport.clientHeight;
  camera.aspect = width / height; camera.updateProjectionMatrix(); renderer.setSize(width, height);
}
window.addEventListener('resize', resize); resize();

async function start() {
  try {
    const assets = await loadRiggedLocomotionAssets();
    character = createRiggedCharacter(assets, { teamColor: 0x35a8ff, allowDirectionalFallback: true });
    scene.add(character.root);
    document.getElementById('coverage').innerHTML = states.map(state => {
      const selection = directionalPresentation(state, assets.clipNames, true);
      const authored = Object.hasOwn(AUTHORED_CLIP_BINDINGS, state);
      return `<div><span>${state}</span><strong class="${authored ? 'ok' : 'missing'}">${selection.clip || 'UNAVAILABLE'}${authored ? '' : ' · APPROX'}</strong></div>`;
    }).join('');
    loading.remove(); selectState('IDLE');
  } catch (error) {
    loading.textContent = `Asset load failed: ${error.message}`;
  }
}

function animate() {
  requestAnimationFrame(animate);
  const delta = Math.min(.05, clock.getDelta());
  if (character) {
    const speed = Number(speedInput.value) || 0;
    const previousZ = syntheticZ;
    syntheticZ -= speed * delta;
    if (syntheticZ < -9) { syntheticZ = 3; character.resetFootMetrics(); }
    character.root.position.z = syntheticZ;
    const dz = syntheticZ - previousZ;
    camera.position.z += dz;
    controls.target.z += dz;
    character.update(delta, footToggle.checked);
  }
  if (character) footCorrection.textContent = `${character.footGroundCorrectionM.toFixed(3)} m`;
  if (character) {
    const metrics = character.footMetrics;
    footMetricsReadout.textContent = `stance ${metrics.stance_frames} · drift ${(metrics.mean_stance_drift_m * 100).toFixed(2)} cm/frame · penetration ${(metrics.mean_penetration_m * 100).toFixed(2)} cm · hover ${(metrics.mean_hover_m * 100).toFixed(2)} cm`;
  }
  controls.update(); renderer.render(scene, camera);
  frames += 1;
  const now = performance.now();
  if (now - frameWindow > 1000) {
    performanceReadout.textContent = `${(frames * 1000 / (now-frameWindow)).toFixed(1)} FPS · ${renderer.info.render.calls} calls · ${renderer.info.render.triangles.toLocaleString()} tris`;
    frames = 0; frameWindow = now;
  }
}
start(); animate();
