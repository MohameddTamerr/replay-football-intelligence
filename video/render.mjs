import { spawnSync } from 'node:child_process';
import { rename } from 'node:fs/promises';
import { resolve } from 'node:path';
import { out, prepareMedia, project, publicDir } from './media.mjs';

const [logoPath, browserExecutable] = process.argv.slice(2);

function fallback(reason) {
  console.log(`${reason} Using the FFmpeg fallback with 0.4-second crossfades.`);
  const result = spawnSync(process.execPath, [resolve(project, 'render-fallback.mjs'), ...process.argv.slice(2)], {
    stdio: 'inherit',
  });
  if (result.error || result.status !== 0) throw result.error || new Error('FFmpeg fallback failed.');
}

async function render() {
  let dependencies;
  try {
    dependencies = await Promise.all([import('@remotion/bundler'), import('@remotion/renderer')]);
  } catch (error) {
    if (error.code !== 'ERR_MODULE_NOT_FOUND') throw error;
    fallback('Remotion is unavailable.');
    return;
  }
  const [{ bundle }, { makeCancelSignal, renderMedia, selectComposition }] = dependencies;
  const metrics = await prepareMedia(logoPath);
  const serveUrl = await bundle({ entryPoint: resolve(project, 'index.jsx'), publicDir });
  const inputProps = { metrics };
  const browser = { browserExecutable, chromiumOptions: { gl: 'swiftshader' } };
  const composition = await selectComposition({ serveUrl, id: 'ReplaySubmission', inputProps, ...browser });
  const { cancel, cancelSignal } = makeCancelSignal();
  const intermediate = resolve(out, 'replay_rendering.mp4');
  let timedOut = false;
  const cutoff = setTimeout(() => {
    timedOut = true;
    cancel();
  }, 10 * 60 * 1000);
  let lastReport = -1;
  try {
    await renderMedia({
      serveUrl, composition, inputProps, ...browser, cancelSignal,
      codec: 'h264', pixelFormat: 'yuv420p', x264Preset: 'veryfast', crf: 18,
      outputLocation: intermediate,
      muted: true, concurrency: 6, offthreadVideoThreads: 2, imageFormat: 'jpeg', jpegQuality: 94,
      onProgress({ progress, renderedFrames }) {
        const step = Math.floor(progress * 20);
        if (step !== lastReport) {
          console.log(`Remotion ${step * 5}% · ${renderedFrames}/${composition.durationInFrames} frames`);
          lastReport = step;
        }
      },
    });
  } catch (error) {
    if (!timedOut) throw error;
    fallback('Remotion reached the 10-minute limit.');
    return;
  } finally {
    clearTimeout(cutoff);
  }
  await rename(intermediate, resolve(out, 'replay_submission.mp4'));
}

await render();
