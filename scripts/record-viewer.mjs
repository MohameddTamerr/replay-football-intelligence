import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdir, readFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = fileURLToPath(new URL('../', import.meta.url));
const viewer = resolve(root, 'viewer/tactical-3d');
const output = resolve(root, 'video/work/captures');
const clips = [
  ['orbit', 8],
  ['push', 6],
  ['first-person', 6],
  ['replay-half', 7],
  ['replay-normal', 3.5],
  ['select-player', 9],
  ['third-person', 7],
  ['tactical-play', 6],
  ['coach-metrics', 6],
  ['decision-training', 12],
  ['coach-review', 12],
  ['coach-coverage', 8],
  ['coach-source', 8],
  ['coach-annotation', 8],
  ['hero-first', 5],
  ['hero-third', 5],
];
const shotNames = process.argv.slice(2);
const selectedClips = shotNames.length ? clips.filter(([name]) => shotNames.includes(name)) : clips;
if (shotNames.length && selectedClips.length !== new Set(shotNames).size) throw new Error('Unknown shot name');

const source = resolve(root, 'data/test/sample_match.mp4');
const scenario = JSON.parse(await readFile(resolve(viewer, 'public/data/sample_match_30s.json')));
const event = (await readFile(resolve(root, 'outputs/sample_match/mistakes/decision_mistakes.jsonl'), 'utf8'))
  .trim().split(/\r?\n/).map(line => JSON.parse(line))
  .find(mistake => mistake.mistake_id === 'd_mistake_act_b_0001');
const clipHash = createHash('sha256').update(await readFile(source)).digest('hex');
const frame = scenario.frames.find(sample => sample.source_timestamp_ms === 880);
if (clipHash !== scenario.source.video.source_sha256 || event?.timestamp_ms !== 880 || frame?.frame_id !== 22 ||
    !frame.entities.some(entity => entity.entity_id === 'track:19' && entity.observation_state === 'observed')) {
  throw new Error('The 30-second test clip, decision peak, or observed viewpoint changed.');
}

const requireViewer = createRequire(resolve(viewer, 'package.json'));
const { chromium } = requireViewer('playwright');
const { createServer } = await import(pathToFileURL(requireViewer.resolve('vite')));

// Expose the live renderer's camera and seek functions only on this capture server.
// This leaves the checked-out viewer and all its reconstruction logic intact.
const captureHook = `
  let captureCamera = null;
  window.replayCapture = {
    seek,
    resize,
    play(rate) {
      speed = rate;
      return togglePlay();
    },
    armTraining(timestampMs) {
      openPlayerExperience();
      decisionTimestampMs = timestampMs;
      ui.decisionTime.value = timestampMs / 1000;
      ui.decisionTimeReadout.textContent = (timestampMs / 1000).toFixed(3) + ' s';
      armDecisionPause();
    },
    coachAtPeak({ isolate = true } = {}) {
      openCoachMode();
      ui.coachScenario.value = ui.scenarioVariant.value;
      coachSelectedTimeMs = 880;
      updateCoachMode();
      if (isolate) {
        document.querySelector('.comparison').append(document.querySelector('.coach-map-card'));
        document.body.classList.remove('coach-mode-active');
      }
    },
    camera(mode, progress) {
      captureCamera = { mode, progress };
    },
  };
  function applyCaptureCamera() {
    if (!captureCamera) return;
    const {mode, progress} = captureCamera;
    const angle = mode === 'orbit' ? -0.42 + progress * Math.PI * 2 : -0.42;
    const eased = progress * progress * (3 - 2 * progress);
    const zoom = mode === 'push' ? eased : 0;
    const radius = 73 - 38 * zoom;
    const target = new THREE.Vector3(21.55 * zoom, 0, -2.58 * zoom);
    camera.position.set(target.x + Math.sin(angle) * radius, 93 - 57 * zoom, target.z + Math.cos(angle) * radius);
    camera.lookAt(target);
  }
`;

const server = await createServer({
  root: viewer,
  server: { host: '127.0.0.1', port: 0, fs: { allow: [root] } },
  plugins: [{
    name: 'replay-recording',
    configureServer({ middlewares }) {
      middlewares.use((request, _response, next) => {
        if (request.url.startsWith('/viewer/tactical-3d/')) {
          request.url = request.url.replace('/viewer/tactical-3d/', '/');
        } else if (request.url === scenario.source.video.uri) {
          request.url = `/@fs/${source.replaceAll('\\', '/')}`;
        }
        next();
      });
    },
    transform(code, id) {
      if (!id.replaceAll('\\', '/').endsWith('/src/main.js')) return;
      const render = 'renderer.render(scene, camera);';
      if (!code.includes(render)) throw new Error('The capture camera hook no longer matches the viewer.');
      return code.replace(render, 'applyCaptureCamera();\n  ' + render) + captureHook;
    },
  }],
});

const captureCss = `
  * { cursor: none !important; scrollbar-width: none !important; }
  ::-webkit-scrollbar { display: none !important; }
  html, body { overflow: hidden !important; }
  body[data-shot] > #app > :not(.comparison),
  body[data-shot] .comparison > :not(.scene-panel):not(.video-panel):not(.coach-map-card),
  body[data-shot] .view-panel > header,
  body[data-shot] .video-panel,
  body[data-shot] .coach-map-card,
  body[data-shot] .crosshair,
  body[data-shot] #headLookReadout,
  body[data-shot] .media-viewport::after { display: none !important; }
  body[data-shot] .comparison {
    position: absolute; inset: 0; height: auto; background: #050a08;
    grid-template: minmax(0, 1fr) / minmax(0, 1fr);
  }
  body[data-shot] .view-panel { grid-template: minmax(0, 1fr) / minmax(0, 1fr); }
  body[data-shot^="replay"] .video-panel { display: grid !important; }
  body[data-shot^="replay"] .scene-panel,
  body[data-shot^="replay"] .view-legend,
  body[data-shot^="replay"] #videoOverlay,
  body[data-shot="occupancy"] .scene-panel { display: none !important; }
  body[data-shot="occupancy"] .coach-map-card {
    display: block !important; width: 1640px; padding: 28px; place-self: center; grid-row: auto;
  }
  body[data-shot="select-player"] > #app > .control-deck {
    display: grid !important; position: absolute; inset: auto 0 0; height: 108px;
    grid-template-columns: 1fr 760px; z-index: 20;
  }
  body[data-shot="select-player"] .comparison { bottom: 108px; }
  body[data-shot="select-player"] .comparison > .inspector { display: block !important; width: 330px; }
  body[data-shot="select-player"] .inspector h2 { font-size: 28px; }
  body[data-shot="select-player"] .inspector dt,
  body[data-shot="select-player"] .inspector dd,
  body[data-shot="select-player"] .view-controls label,
  body[data-shot="select-player"] .view-controls button { font-size: 17px; }
  body[data-shot="select-player"] .transport { display: none; }
  body[data-shot="select-player"] #playerSelect:focus,
  body[data-shot="select-player"] .view-controls button:focus-visible { outline: 3px solid #b8ff3d; outline-offset: 3px; }
  body[data-shot="coach-metrics"] > #app > .coach-mode { display: block !important; }
  body[data-shot="coach-metrics"] .comparison,
  body[data-shot="coach-metrics"] .coach-mode .continuous-status,
  body[data-shot="coach-metrics"] .coach-mode .coach-grid > :not(.coach-map-card) { display: none !important; }
  body[data-shot="coach-metrics"] .coach-mode .coach-grid { grid-template-columns: minmax(0, 1200px); justify-content: center; }
  body[data-shot="coach-metrics"] .coach-mode .coach-map-card { display: block !important; }
  body[data-shot="coach-metrics"] .coach-mode .coach-map-card canvas { max-height: 690px; }
  body[data-shot="decision-training"] #app .comparison > #experiencePanel.open {
    display: block !important; right: 32px; top: 94px; width: 470px; max-height: 880px;
    color: #edf7f1; background: #07110df5; z-index: 25;
  }
  body[data-shot="decision-training"] .experience-panel .experience-form,
  body[data-shot="decision-training"] .experience-panel .scanning-comparison { display: none; }
  body[data-shot="decision-training"] .experience-panel button,
  body[data-shot="decision-training"] .experience-panel p,
  body[data-shot="decision-training"] .experience-panel .decision-log { font-size: 15px; }
  body[data-shot="coach-review"] .coach-grid > :not(.candidate-card):not(.evidence-card),
  body[data-shot="coach-review"] .continuous-status,
  body[data-shot="coach-review"] .coach-kpis,
  body[data-shot="coach-review"] .consolidated-review-tools,
  body[data-shot="coach-coverage"] .coach-grid {
    display: none !important;
  }
  body[data-shot="coach-source"] > #app > #coachMode,
  body[data-shot="coach-review"] > #app > #coachMode,
  body[data-shot="coach-coverage"] > #app > #coachMode,
  body[data-shot="coach-annotation"] > #app > #coachMode { display: block !important; }
  body[data-shot="coach-review"] .coach-card { padding: 20px; }
  body[data-shot="coach-review"] .coach-card header strong { font-size: 26px; }
  body[data-shot="coach-review"] .coach-card header small,
  body[data-shot="coach-review"] .coach-note,
  body[data-shot="coach-review"] .candidate-item,
  body[data-shot="coach-review"] .candidate-actions button,
  body[data-shot="coach-review"] .evidence-fact strong,
  body[data-shot="coach-coverage"] .continuous-status p,
  body[data-shot="coach-coverage"] .continuous-status strong { font-size: 17px; }
  body[data-shot="coach-review"] .candidate-list { max-height: 330px; }
  body[data-shot="coach-review"] .coach-grid { grid-template-columns: minmax(0,1fr) minmax(0,0.55fr); }
  body[data-shot="coach-review"] .candidate-card,
  body[data-shot="coach-review"] .evidence-card { grid-column: auto; }
  body[data-shot="coach-review"] .candidate-item small { font-size: 13px; }
  body[data-shot="coach-review"] #candidateTimeline { max-height: 200px; }
  body[data-shot="coach-coverage"] .coach-mode { padding: 95px; }
  body[data-shot="coach-coverage"] .coach-controls { margin-top: 36px; }
  body[data-shot="coach-coverage"] .continuous-status { margin-top: 48px; }
  body[data-shot="coach-coverage"] .continuous-status > div { padding: 22px; }
  body[data-shot="coach-coverage"] .continuous-status span,
  body[data-shot="coach-coverage"] .coach-kpis span { font-size: 15px; }
  body[data-shot="coach-coverage"] .coach-kpis strong { font-size: 20px; }
  body[data-shot="coach-source"] .coach-grid > :not(.evidence-card),
  body[data-shot="coach-source"] .continuous-status,
  body[data-shot="coach-source"] .coach-kpis { display: none; }
  body[data-shot="coach-source"] .coach-mode { padding: 80px; }
  body[data-shot="coach-source"] .coach-grid { grid-template-columns: minmax(0, 1fr); }
  body[data-shot="coach-source"] .coach-card { margin-top: 35px; padding: 25px; }
  body[data-shot="coach-source"] .coach-card header strong { font-size: 30px; }
  body[data-shot="coach-source"] .evidence-fact strong { font-size: 20px; }
  body[data-shot="coach-source-linked"] .comparison {
    grid-template-columns: 1fr 1fr; align-items: center; gap: 10px;
  }
  body[data-shot="coach-source-linked"] .comparison > .video-panel { display: grid !important; }
  body[data-shot="coach-source-linked"] .view-panel {
    height: 700px; grid-template-rows: 55px minmax(0, 1fr);
  }
  body[data-shot="coach-source-linked"] .view-panel > header { display: flex !important; }
  body[data-shot="coach-source-linked"] .view-panel > header strong { font-size: 20px; }
  body[data-shot="coach-annotation"] .continuous-status,
  body[data-shot="coach-annotation"] .coach-kpis,
  body[data-shot="coach-annotation"] .coach-grid > :not(.contribution-card):not(.contribution-timeline-card) { display: none; }
  body[data-shot="coach-annotation"] .coach-mode { padding: 50px 90px; }
  body[data-shot="coach-annotation"] .coach-grid { margin-top: 20px; }
  body[data-shot="coach-annotation"] .coach-card { padding: 18px; }
  body[data-shot="coach-annotation"] .coach-card header strong { font-size: 23px; }
  body[data-shot="coach-annotation"] .coach-card label,
  body[data-shot="coach-annotation"] .coach-note,
  body[data-shot="coach-annotation"] #saveCoachTag { font-size: 15px; }
  body[data-shot="coach-annotation"] #coachContributionTimeline { max-height: 115px; }
  .coach-map-card > header strong { font-size: 34px; }
  .coach-map-card > header small, .coach-legend, #coachMoment { font-size: 22px; }
  .coach-map-card canvas { max-height: 850px; object-fit: contain; }
  #viewModeReadout { font-size: 16px; }
  #gazeModeReadout { font-size: 13px; top: 48px; }
`;

function ffmpeg(args) {
  const result = spawnSync('ffmpeg', ['-hide_banner', ...args], { encoding: 'utf8' });
  if (result.error || result.status !== 0) throw result.error || new Error(result.stderr);
  return result.stderr;
}

async function record(context, url, name, seconds) {
  const page = await context.newPage();
  const recording = page.video();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', message => {
    if (message.type() === 'error' && message.text().includes('Football avatar load failed')) errors.push(message.text());
  });
  try {
    await page.route('**/*', route => route.request().url().startsWith(url) ? route.continue() : route.abort());
    await page.addInitScript(() => {
      document.addEventListener('DOMContentLoaded', () => {
        const cover = document.createElement('div');
        cover.id = 'recording-preroll';
        cover.style.cssText = 'position:fixed;inset:0;background:#000;z-index:2147483647';
        document.body.append(cover);
      });
    });
    const first = name === 'first-person' || name === 'decision-training' || name === 'hero-first';
    const third = name === 'third-person' || name === 'hero-third';
    const choose = name === 'select-player';
    const coach = name.startsWith('coach-');
    const start = { 'first-person': 40, 'third-person': 5700, 'select-player': 8840,
      'tactical-play': 17920, 'decision-training': 2000 }[name] ?? 880;
    const query = new URLSearchParams({
      scenario: 'full-30s', t: String(start / 1000),
      camera: first ? 'first' : third ? 'third' : 'tactical', gaze: 'assisted',
    });
    if (!choose) query.set('player', name === 'third-person' ? 'track:11' : 'track:19');
    if (coach) query.set('coach', '');
    const [avatar] = await Promise.all([
      page.waitForResponse(response => response.url().endsWith('/assets/football-player.glb')),
      page.goto(`${url}/viewer/tactical-3d/?${query}`),
    ]);
    if (!avatar.ok() || await avatar.finished()) throw new Error('Could not load the viewer player model');
    await page.waitForFunction(() => {
      const sourceVideo = document.querySelector('#sourceVideo');
      if (sourceVideo.error) throw new Error(sourceVideo.error.message);
      return window.replayCapture && sourceVideo.readyState >= 2 &&
        document.querySelector('#loading').style.display === 'none';
    });
    await page.addStyleTag({ content: captureCss });
    await page.evaluate(async ({ name, seconds, start }) => {
      const capture = window.replayCapture;
      const video = document.querySelector('#sourceVideo');
      const seekTo = async ms => {
        capture.seek(ms);
        if (video.seeking) await new Promise(resolve => video.addEventListener('seeked', resolve, { once: true }));
      };
      for (const toggle of document.querySelectorAll('.debug-deck input:checked')) {
        toggle.checked = false;
        toggle.dispatchEvent(new Event('change', { bubbles: true }));
      }
      const isReplay = name.startsWith('replay');
      const firstPerson = name === 'first-person' || name === 'decision-training';
      document.body.dataset.shot = name;
      if (name === 'push') capture.coachAtPeak();
      if (name.startsWith('coach-')) capture.coachAtPeak({ isolate: false });
      capture.resize();
      await seekTo(isReplay ? 0 : start);
      if (name === 'decision-training') capture.armTraining(5000);
      if (name === 'orbit' || name === 'push') capture.camera(name, 0);
      await new Promise(resolve => setTimeout(resolve, 700));
      if (firstPerson && document.querySelector('#viewport').classList.contains('focal-missing')) {
        throw new Error('First-person capture has no supported focal position');
      }
      document.querySelector('#recording-preroll').remove();
      if (firstPerson || isReplay || name === 'third-person' || name === 'tactical-play') {
        await capture.play(name === 'replay-half' ? 0.5 : 1);
      }
      const startTime = performance.now();
      await new Promise(resolve => {
        let selectionStep = 0;
        const select = (selector, value) => {
          const input = document.querySelector(selector);
          input.focus();
          input.value = value;
          input.dispatchEvent(new Event('change', { bubbles: true }));
        };
        const tick = now => {
          const time = (now - startTime) / 1000;
          if (name === 'orbit') capture.camera(name, Math.min(1, time / seconds));
          if (name === 'push' && time < 3) capture.camera(name, time / 3);
          if (name === 'push' && time >= 3) document.body.dataset.shot = 'occupancy';
          if (name === 'select-player') {
            if (time >= 1.1 && selectionStep === 0) {
              select('#playerSelect', 'track:9');
              selectionStep++;
            }
            if (time >= 3.4 && selectionStep === 1) {
              select('#playerSelect', 'track:19');
              selectionStep++;
            }
            if (time >= 5.7 && selectionStep === 2) {
              document.querySelector('[data-camera="third"]').click();
              selectionStep++;
            }
          }
          if (name === 'coach-metrics') {
            if (time >= 2.2 && selectionStep === 0) {
              select('#coachMapMetric', 'intensity');
              selectionStep++;
            }
            if (time >= 4.1 && selectionStep === 1) {
              select('#coachMapMetric', 'ball');
              selectionStep++;
            }
          }
          if (name === 'decision-training') {
            if (time >= 5.4 && selectionStep === 0) {
              document.querySelector('#passTargets [data-pass-target]')?.click();
              selectionStep++;
            }
            if (time >= 8.4 && selectionStep === 1) {
              document.querySelector('#directionTargets [data-direction="FORWARD"]').click();
              selectionStep++;
            }
          }
          if (name === 'coach-review') {
            if (time >= 2.0 && selectionStep === 0) {
              document.querySelector('#candidateList [data-candidate-action="inspect"]')?.click();
              selectionStep++;
            }
            if (time >= 5.0 && selectionStep === 1) {
              document.querySelector('#candidateFilters [data-candidate-filter="PRESSURE"]').click();
              selectionStep++;
            }
            if (time >= 7.0 && selectionStep === 2) {
              document.querySelectorAll('#candidateList [data-candidate-action="inspect"]')[1]?.click();
              selectionStep++;
            }
            if (time >= 9.7 && selectionStep === 3) {
              document.querySelector('#candidateFilters [data-candidate-filter="HYPOTHESIS"]').click();
              document.querySelector('#candidateList [data-candidate-action="inspect"]')?.click();
              selectionStep++;
            }
          }
          if (name === 'coach-coverage') {
            if (time >= 2.3 && selectionStep === 0) {
              select('#coachScenario', 'original');
              selectionStep++;
            }
            if (time >= 5.0 && selectionStep === 1) {
              select('#coachScenario', 'full-30s');
              selectionStep++;
            }
          }
          if (name === 'coach-source' && time >= 2.9 && selectionStep === 0) {
            document.querySelector('#openEvidenceVideo').click();
            document.body.dataset.shot = 'coach-source-linked';
            capture.resize();
            selectionStep++;
          }
          if (name === 'coach-annotation') {
            if (time >= 1.5 && selectionStep === 0) {
              const note = document.querySelector('#coachEventDescription');
              note.focus();
              note.value = 'Review the player position and the passing option from the synchronized source.';
              note.dispatchEvent(new Event('input', { bubbles: true }));
              selectionStep++;
            }
            if (time >= 4.0 && selectionStep === 1) {
              document.querySelector('#saveCoachTag').click();
              selectionStep++;
            }
          }
          if (time < seconds + 0.22) requestAnimationFrame(tick);
          else resolve();
        };
        requestAnimationFrame(tick);
      });
    }, { name, seconds, start });
    if (choose && (await page.inputValue('#playerSelect') !== 'track:19' ||
        !await page.locator('[data-camera="third"]').evaluate(button => button.classList.contains('active')))) {
      throw new Error('Player selection or native camera switch did not apply.');
    }
    if (name === 'coach-metrics' && !/Observed ball proximity/.test(await page.locator('#coachMapTitle').textContent())) {
      throw new Error('The Coach Mode metric change did not apply.');
    }
    if (name === 'decision-training' && Number(await page.locator('#decisionCount').textContent()) < 2) {
      throw new Error('The training actions did not both appear in the native decision log.');
    }
    if (name === 'coach-review' && !(await page.locator('#coachEvidenceSnapshot').innerText()).trim()) {
      throw new Error('The Coach Mode evidence panel did not populate.');
    }
    if (name === 'coach-annotation' && !/saved as DRAFT/.test(await page.locator('#coachTagStatus').innerText())) {
      throw new Error('The annotation was not saved as an unscored draft.');
    }
    if (errors.length) throw new Error(errors.join('\n'));
  } finally {
    await page.close();
  }
  const webm = resolve(output, `${name}.webm`);
  await recording.saveAs(webm);
  const analysis = ffmpeg(['-i', webm, '-vf', 'blackdetect=d=0.4:pix_th=0.01:pic_th=0.999', '-an', '-f', 'null', '-']);
  const edge = analysis.match(/black_start:[\d.]+ black_end:([\d.]+)/);
  if (!edge) throw new Error(`Cannot locate recording start in ${webm}`);
  const duration = analysis.match(/Duration: (\d+):(\d+):([\d.]+)/);
  const recorded = duration && Number(duration[1]) * 3600 + Number(duration[2]) * 60 + Number(duration[3]);
  if (recorded - Number(edge[1]) < seconds - 1) throw new Error(`Too little visible footage in ${webm}`);
  ffmpeg(['-y', '-ss', edge[1], '-i', webm, '-t', String(seconds), '-an',
    '-vf', 'fps=30,scale=1920:1080:flags=lanczos,tpad=stop_mode=clone:stop_duration=1.2',
    '-c:v', 'libx264', '-preset', 'fast', '-crf', '16', '-pix_fmt', 'yuv420p',
    '-movflags', '+faststart', resolve(output, `${name}.mp4`)]);
  console.log(`${name}.mp4 (${seconds}s) from live viewer; WebM in-point ${edge[1]}s`);
}

let browser;
try {
  await mkdir(output, { recursive: true });
  await server.listen();
  const url = server.resolvedUrls.local[0].replace(/\/$/, '');
  browser = await chromium.launch({ channel: 'chrome', args: ['--enable-unsafe-swiftshader', '--autoplay-policy=no-user-gesture-required'] });
  const size = { width: 1920, height: 1080 };
  const context = await browser.newContext({ viewport: size, recordVideo: { dir: resolve(output, 'raw'), size } });
  for (const [name, seconds] of selectedClips) {
    try {
      await record(context, url, name, seconds);
    } catch (error) {
      throw new Error(`${name}: ${error.message}`, { cause: error });
    }
  }
} finally {
  await browser?.close();
  await server.close();
}
