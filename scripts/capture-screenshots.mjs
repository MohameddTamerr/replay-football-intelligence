import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = fileURLToPath(new URL('../', import.meta.url));
const viewer = resolve(root, 'viewer/tactical-3d');
const output = resolve(root, 'docs/screenshots');
const logoPath = process.argv[2];
if (!logoPath) throw new Error('Usage: node scripts/capture-screenshots.mjs <original transparent RE:PLAY logo PNG>');
const logo = (await readFile(logoPath)).toString('base64');
const requireViewer = createRequire(resolve(viewer, 'package.json'));
const { chromium } = requireViewer('playwright');
const { createServer } = await import(pathToFileURL(requireViewer.resolve('vite')));

const clip = 'data/test/sample_match.mp4';
const scenario = JSON.parse(await readFile(resolve(viewer, 'public/data/sample_match_30s.json'), 'utf8'));
const videoHash = createHash('sha256').update(await readFile(resolve(root, clip))).digest('hex');
if (scenario.source.video.source_sha256 !== videoHash || scenario.source.video.frame_count !== 750) {
  throw new Error('The 30-second scenario does not match the test clip.');
}

const mistakeId = 'd_mistake_act_b_0001';
const decisions = await readFile(resolve(root, 'outputs/sample_match/mistakes/decision_mistakes.jsonl'), 'utf8');
const mistake = decisions.trim().split(/\r?\n/).map(line => JSON.parse(line)).find(event => event.mistake_id === mistakeId);
const eventMs = 880;
const frameId = 22;
const player = 'track:19';
const frame = scenario.frames.find(sample => sample.source_timestamp_ms === eventMs);
const position = frame?.entities.find(entity => entity.entity_id === player && entity.observation_state === 'observed');
if (mistake?.classification !== 'MISTAKE' || mistake.timestamp_ms !== eventMs || frame?.frame_id !== frameId || !position) {
  throw new Error('The pinned mistake peak or observed viewpoint is missing.');
}

const views = [
  ['tactical', '01_tactical.png'],
  ['heatmap', '02_heatmap.png'],
  ['first', '03_first_person.png'],
];

const captureStyle = `
  * { cursor: none !important; scrollbar-width: none !important; }
  ::-webkit-scrollbar { display: none !important; }
  body { overflow: hidden !important; }
  body[data-capture] > #app > :not(.comparison),
  body[data-capture] .comparison > :not(.scene-panel):not(.coach-map-card),
  body[data-capture="heatmap"] .scene-panel,
  body[data-capture] .debug-deck,
  body[data-capture] .crosshair,
  body[data-capture] .media-viewport::after { display: none !important; }
  body[data-capture] .comparison {
    position: absolute; inset: 90px 64px 110px; height: auto;
    grid-template-columns: minmax(0, 1fr); align-content: center; background: transparent;
  }
  body[data-capture="tactical"] .comparison {
    grid-template-columns: minmax(0, 2fr) minmax(0, 1fr); align-items: center; gap: 24px;
  }
  body[data-capture="heatmap"] .comparison { justify-items: center; }
  body[data-capture] .scene-panel {
    height: 820px; grid-template-rows: 48px minmax(0, 1fr);
    border: 1px solid var(--line); border-radius: 12px; overflow: hidden;
  }
  body[data-capture="tactical"] .scene-panel { height: 765px; }
  body[data-capture] .scene-panel > header strong { font-size: 17px; }
  body[data-capture] .scene-panel .frame-chip,
  body[data-capture] .scene-panel .view-legend { font-size: 13px; }
  body[data-capture] .coach-map-card { width: 100%; max-width: 1260px; padding: 20px; grid-row: auto; }
  body[data-capture] .coach-map-card header strong { font-size: 23px; }
  body[data-capture] .coach-map-card header small,
  body[data-capture] .coach-map-card .coach-legend { font-size: 15px; }
  body[data-capture] #viewModeReadout { font-size: 14px; }
  body[data-capture] #gazeModeReadout { top: 47px; font-size: 12px; }
`;

const server = await createServer({
  root: viewer,
  server: { host: '127.0.0.1', port: 0, fs: { allow: [root] } },
  plugins: [{
    name: 'replay-capture-routes',
    configureServer({ middlewares }) {
      middlewares.use((request, _response, next) => {
        if (request.url.startsWith('/viewer/tactical-3d/')) {
          request.url = request.url.replace('/viewer/tactical-3d/', '/');
        } else if (request.url === scenario.source.video.uri) {
          request.url = `/@fs/${resolve(root, clip).replaceAll('\\', '/')}`;
        }
        next();
      });
    },
  }],
});

async function capture(page, url, view) {
  const query = new URLSearchParams({
    scenario: 'full-30s', t: String(eventMs / 1000), player,
    camera: view === 'first' ? 'first' : 'tactical',
  });
  if (view === 'first') {
    query.set('gaze', 'heading');
    query.set('gaze-static', '');
  } else {
    query.set('coach', '');
  }
  const [avatars] = await Promise.all([
    page.waitForResponse(response => new URL(response.url()).pathname === '/assets/football-player.glb'),
    page.goto(`${url}/viewer/tactical-3d/?${query}`),
  ]);
  if (!avatars.ok() || await avatars.finished()) throw new Error('The viewer could not load its football player model.');
  await page.waitForFunction(() => {
    const video = document.querySelector('#sourceVideo');
    const loading = document.querySelector('#loading');
    if (video.error) throw new Error(video.error.message);
    if (loading.textContent.includes('Could not load scenario')) throw new Error(loading.textContent);
    return getComputedStyle(loading).display === 'none' && video.readyState >= 2 &&
      getComputedStyle(document.querySelector('#videoLoading')).display === 'none';
  });

  await page.addStyleTag({ content: captureStyle });
  await page.evaluate(({ view, eventMs, logo }) => {
    const find = selector => document.querySelector(selector);
    for (const toggle of document.querySelectorAll('.debug-deck input:checked')) {
      toggle.checked = false;
      toggle.dispatchEvent(new Event('change', { bubbles: true }));
    }
    const time = find('#timeline');
    time.value = eventMs / 1000;
    time.dispatchEvent(new Event('input', { bubbles: true }));

    if (view !== 'first') {
      // Use the existing Coach Mode scrubber and keep its actual heatmap card.
      const timeline = find('#coachContributionTimeline');
      const bounds = timeline.getBoundingClientRect();
      const clientX = bounds.left + bounds.width * eventMs / (Number(time.max) * 1000);
      timeline.dispatchEvent(new PointerEvent('pointerdown', { clientX }));
      const expected = `${(eventMs / 1000).toFixed(3)} s`;
      if (find('#coachMoment').textContent !== expected) throw new Error('Coach Mode did not select the pinned timestamp.');
      find('#closeCoach').click();
      find('.comparison').append(find('.coach-map-card'));
    }

    document.body.dataset.capture = view;
    const mark = document.createElement('img');
    mark.alt = 'RE:PLAY';
    mark.src = `data:image/png;base64,${logo}`;
    // CSS pixels are doubled in the PNG, so a 20 px inset produces a 40 px margin.
    mark.style.cssText = 'position:fixed;z-index:1000;right:20px;bottom:20px;width:7vw;filter:brightness(0) invert(1);pointer-events:none';
    document.body.append(mark);
    window.dispatchEvent(new Event('resize'));
    return mark.decode();
  }, { view, eventMs, logo });

  await page.waitForFunction(({ view, frameId, eventMs, position }) => {
    const find = selector => document.querySelector(selector);
    const video = find('#sourceVideo');
    const viewport = find('#viewport');
    if (find('#frameReadout').textContent !== `FRAME ${frameId}` ||
        video.seeking || !video.paused || Math.abs(video.currentTime * 1000 - eventMs) > 1) return false;
    if (view === 'heatmap') return true;
    const canvas = viewport.querySelector('canvas');
    if (!canvas || canvas.width !== viewport.clientWidth * devicePixelRatio) return false;
    if (view === 'tactical') return true;
    if (viewport.classList.contains('focal-missing')) throw new Error('The first-person viewpoint has no supported position.');
    const [x, , z] = (viewport.dataset.cameraPosition || '').split(',').map(Number);
    return Math.hypot(x - position.x_m, z + position.y_m) < 0.01;
  }, { view, frameId, eventMs, position });
  await page.evaluate(async () => {
    await document.fonts.ready;
    for (let frame = 0; frame < 90; frame++) {
      await new Promise(requestAnimationFrame);
    }
  });
  return page.screenshot({ type: 'png', animations: 'disabled', scale: 'device' });
}

let browser;
try {
  await server.listen();
  const url = server.resolvedUrls.local[0].replace(/\/$/, '');
  browser = await chromium.launch({ channel: 'chrome', args: ['--enable-unsafe-swiftshader'] });
  const context = await browser.newContext({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 2 });
  await mkdir(output, { recursive: true });
  for (const [view, filename] of views) {
    const page = await context.newPage();
    page.setDefaultTimeout(60000);
    try {
      const png = await capture(page, url, view);
      if (png.readUInt32BE(16) !== 3840 || png.readUInt32BE(20) !== 2160) throw new Error('Unexpected PNG dimensions.');
      await writeFile(resolve(output, filename), png);
      console.log(`${filename} — 3840×2160, ${png.length} bytes`);
    } catch (error) {
      throw new Error(`${filename}: ${error.message}`, { cause: error });
    } finally {
      await page.close();
    }
  }
} finally {
  await browser?.close();
  await server.close();
}
