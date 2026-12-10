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
    coachAtPeak() {
      openCoachMode();
      coachSelectedTimeMs = 880;
      updateCoachMode();
      document.querySelector('.comparison').append(document.querySelector('.coach-map-card'));
      document.body.classList.remove('coach-mode-active');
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
    const first = name === 'first-person';
    const query = new URLSearchParams({
      scenario: 'full-30s', player: 'track:19', t: first ? '0.04' : '0.88',
      camera: first ? 'first' : 'tactical', gaze: 'assisted',
    });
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
    await page.evaluate(async ({ name, seconds }) => {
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
      const firstPerson = name === 'first-person';
      document.body.dataset.shot = name;
      if (name === 'push') capture.coachAtPeak();
      capture.resize();
      await seekTo(isReplay ? 0 : firstPerson ? 40 : 880);
      if (name === 'orbit' || name === 'push') capture.camera(name, 0);
      await new Promise(resolve => setTimeout(resolve, 700));
      if (firstPerson && document.querySelector('#viewport').classList.contains('focal-missing')) {
        throw new Error('First-person capture has no supported focal position');
      }
      document.querySelector('#recording-preroll').remove();
      if (firstPerson || isReplay) await capture.play(name === 'replay-half' ? 0.5 : 1);
      const start = performance.now();
      await new Promise(resolve => {
        const tick = now => {
          const time = (now - start) / 1000;
          if (name === 'orbit') capture.camera(name, Math.min(1, time / seconds));
          if (name === 'push' && time < 3) capture.camera(name, time / 3);
          if (name === 'push' && time >= 3) document.body.dataset.shot = 'occupancy';
          if (time < seconds + 0.22) requestAnimationFrame(tick);
          else resolve();
        };
        requestAnimationFrame(tick);
      });
    }, { name, seconds });
    if (errors.length) throw new Error(errors.join('\n'));
  } finally {
    await page.close();
  }
  const webm = resolve(output, `${name}.webm`);
  await recording.saveAs(webm);
  const analysis = ffmpeg(['-i', webm, '-vf', 'blackdetect=d=0.4:pix_th=0.035:pic_th=0.995', '-an', '-f', 'null', '-']);
  const edge = analysis.match(/black_start:[\d.]+ black_end:([\d.]+)/);
  if (!edge) throw new Error(`Cannot locate recording start in ${webm}`);
  ffmpeg(['-y', '-ss', edge[1], '-i', webm, '-t', String(seconds), '-an',
    '-vf', 'fps=30,scale=1920:1080:flags=lanczos,tpad=stop_mode=clone:stop_duration=0.4',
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
