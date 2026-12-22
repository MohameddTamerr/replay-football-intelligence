import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { mkdir, mkdtemp, open, readFile, rename, rm, rmdir } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = fileURLToPath(new URL('../', import.meta.url));
const viewer = resolve(root, 'viewer/tactical-3d');
const media = resolve(root, 'viewer/ui-b/media');
const source = resolve(root, 'data/test/sample_match.mp4');
const scenario = JSON.parse(await readFile(resolve(viewer, 'public/data/sample_match_30s.json'), 'utf8'));
const { source_sha256: sourceHash, fps, frame_count: frameCount, duration_ms: duration } = scenario.source.video;
const hash = createHash('sha256').update(await readFile(source)).digest('hex');
const timestamps = scenario.frames.map(frame => frame.scenario_time_ms);
if (hash !== sourceHash || frameCount !== timestamps.length || duration !== frameCount / fps * 1000 ||
    timestamps.some((time, index) => time !== index * 1000 / fps)) {
  throw new Error('The reconstruction does not cover the original clip on a constant, matching frame clock.');
}

const width = 1280;
const height = 720;
const track = 'track:19';
const views = { tactical: 'match-tactical', third: 'match-third-person', first: 'match-first-person' };
const requireViewer = createRequire(resolve(viewer, 'package.json'));
const { chromium } = requireViewer('playwright');
const { createServer } = await import(pathToFileURL(requireViewer.resolve('vite')));

// Attach the export controls on this temporary server only.
const hook = `
window.replayMatchCapture = {
  ready: () => Boolean(scenario && scenario.frames.length === ${frameCount}),
  prepare() {
    document.querySelectorAll('.debug-deck input:checked').forEach(input => {
      input.checked = false;
      input.dispatchEvent(new Event('change', { bubbles: true }));
    });
    resize();
    currentMs = 0;
    updateScene();
    controls.enableDamping = false;
    if (cameraMode === 'tactical') {
      camera.position.set(0, 88, .01);
      controls.target.set(0, 0, 0);
    }
    if (cameraMode === 'third') {
      const focal = meshes.get(selectedId);
      if (!focal?.visible) throw new Error('The third-person track is unavailable at the start of the clip.');
      controls.target.copy(focal.position).add(new THREE.Vector3(0, 1, 0));
      lastThirdPersonTarget = null;
    }
    for (let index = 0; index < 100; index++) {
      updateCamera(1 / ${fps});
      if (cameraMode !== 'first') controls.update();
    }
  },
  draw(timestamp) {
    currentMs = timestamp;
    updateScene();
    updateCamera(1 / ${fps});
    if (cameraMode !== 'first') controls.update();
    renderer.render(scene, camera);
    return { canvas: renderer.domElement, missing: cameraMode !== 'tactical' && !focalSampleAt(currentFrame()) };
  },
};`;

const server = await createServer({
  root: viewer,
  server: { host: '127.0.0.1', port: 0, fs: { allow: [root] } },
  plugins: [{
    name: 'capture-matching-views',
    configureServer({ middlewares }) {
      middlewares.use((request, _response, next) => {
        if (request.url === scenario.source.video.uri) request.url = `/@fs/${source.replaceAll('\\', '/')}`;
        next();
      });
    },
    transform(code, id) {
      if (!id.replaceAll('\\', '/').endsWith('/src/main.js')) return;
      return code.replace(/(function animate\(now\) \{\s*)requestAnimationFrame\(animate\);/, '$1if (!window.replayMatchCapture) requestAnimationFrame(animate);') + hook;
    },
  }],
});

function ivfHeader() {
  const header = Buffer.alloc(32);
  header.write('DKIF');
  header.writeUInt16LE(32, 6);
  header.write('VP80', 8);
  header.writeUInt16LE(width, 12);
  header.writeUInt16LE(height, 14);
  header.writeUInt32LE(fps, 16);
  header.writeUInt32LE(1, 20);
  header.writeUInt32LE(frameCount, 24);
  return header;
}

async function encodeView(page, address, mode, name, scratch) {
  const params = new URLSearchParams({ scenario: 'full-30s', player: track, camera: mode, cinematic: '1', gaze: 'assisted' });
  await page.goto(`${address}/?${params}`);
  await page.waitForFunction(() => window.replayMatchCapture?.ready() && document.querySelector('#loading').style.display === 'none');
  await page.evaluate(async ({ width, height, fps }) => {
    const dimensions = { width, height };
    const settings = { codec: 'vp8', width, height, framerate: fps, bitrate: 6_000_000, latencyMode: 'realtime' };
    if (!(await VideoEncoder.isConfigSupported(settings)).supported) throw new Error('Chrome does not support VP8 capture.');
    const frames = [];
    const canvas = new OffscreenCanvas(dimensions.width, dimensions.height);
    const context = canvas.getContext('2d', { alpha: false });
    let failure;
    const encoder = new VideoEncoder({
      output(chunk) {
        const bytes = new Uint8Array(chunk.byteLength);
        chunk.copyTo(bytes);
        frames.push({ timestamp: chunk.timestamp, data: bytes.toBase64() });
      },
      error(error) { failure = error; },
    });
    encoder.configure(settings);
    window.replayMatchCapture.prepare();
    window.encodeMatchFrames = async (times, firstIndex) => {
      for (const [index, time] of times.entries()) {
        const result = window.replayMatchCapture.draw(time);
        context.drawImage(result.canvas, 0, 0, width, height);
        if (result.missing) {
          context.fillStyle = '#0b1226';
          context.fillRect(24, 24, 377, 42);
          context.font = '600 19px system-ui';
          context.fillStyle = '#fff';
          context.fillText('P019 tracking gap · last camera held', 36, 51);
        }
        const frame = new VideoFrame(canvas, { timestamp: time * 1000, duration: 1e6 / fps });
        encoder.encode(frame, { keyFrame: (firstIndex + index) % fps === 0 });
        frame.close();
        if (encoder.encodeQueueSize > 8) await encoder.flush();
        if (failure) throw failure;
      }
      await encoder.flush();
      if (failure) throw failure;
      return frames.splice(0);
    };
  }, { width, height, fps });

  const trackFile = join(scratch, `${name}.ivf`);
  const out = await open(trackFile, 'w');
  let written = 0;
  try {
    await out.writeFile(ivfHeader());
    for (let start = 0; start < frameCount; start += 50) {
      const frames = await page.evaluate(({ times, start }) => window.encodeMatchFrames(times, start),
        { times: timestamps.slice(start, start + 50), start });
      for (const frame of frames) {
        if (frame.timestamp !== timestamps[written] * 1000) throw new Error(`${name} is missing frame ${written}.`);
        const data = Buffer.from(frame.data, 'base64');
        const header = Buffer.alloc(12);
        header.writeUInt32LE(data.length, 0);
        header.writeBigUInt64LE(BigInt(written++), 4);
        await out.writeFile(Buffer.concat([header, data]));
      }
      if (written % 150 === 0) console.log(`${name}: ${written}/${frameCount}`);
    }
  } finally {
    await out.close();
  }
  if (written !== frameCount) throw new Error(`${name}: expected ${frameCount} frames, wrote ${written}.`);

  const video = join(media, `.${name}.part.mp4`);
  const result = spawnSync('ffmpeg', ['-hide_banner', '-loglevel', 'error', '-y', '-i', trackFile, '-an',
    '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', '-g', String(fps),
    '-movflags', '+faststart', video], { stdio: 'inherit' });
  if (result.status !== 0) throw new Error(`Could not encode ${name}.`);
  const destination = join(media, `${name}.mp4`);
  for (let attempt = 0; ; attempt++) {
    try {
      await rename(video, destination);
      break;
    } catch (error) {
      if (!['EPERM', 'EBUSY', 'EACCES'].includes(error.code) || attempt === 4) throw error;
      await delay(300);
    }
  }
}

const requested = process.argv.slice(2);
if (requested.some(mode => !Object.hasOwn(views, mode))) throw new Error('Use tactical, third or first. Omit arguments to record all three.');
await mkdir(media, { recursive: true });
const scratch = await mkdtemp(join(tmpdir(), 'replay-matched-video-'));
let browser;
try {
  await server.listen();
  browser = await chromium.launch({ channel: 'chrome', args: ['--enable-unsafe-swiftshader'] });
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
  const address = server.resolvedUrls.local[0].replace(/\/$/, '');
  for (const mode of requested.length ? new Set(requested) : Object.keys(views)) {
    await encodeView(page, address, mode, views[mode], scratch);
  }
} finally {
  await browser?.close();
  await server.close();
  for (const name of Object.values(views)) await rm(join(scratch, `${name}.ivf`), { force: true });
  await rmdir(scratch);
}
