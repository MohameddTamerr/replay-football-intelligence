import { execFile as execute } from 'node:child_process';
import { access, mkdir, rename, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { promisify } from 'node:util';
import { bundle } from '@remotion/bundler';
import { makeCancelSignal, openBrowser, renderMedia, renderStill, selectComposition } from '@remotion/renderer';
import { out, prepareMedia, project, publicDir, repo } from './media.mjs';
import { recut } from './recut-timeline.mjs';
import { extended, showcase } from './extended-timeline.mjs';

const run = promisify(execute);
const [logoPath, browserExecutable, ...options] = process.argv.slice(2);
const editorial = options.includes('--showcase');
const longCut = editorial || options.includes('--extended');
const endingOnly = options.includes('--ending-only');
if (endingOnly && !editorial) throw new Error('The ending-only render requires --showcase.');
const timeline = editorial ? showcase : longCut ? extended : recut;
const duration = longCut ? 300 : 165;
const work = resolve(project, editorial ? 'work/showcase' : longCut ? 'work/extended' : 'work/recut');
const output = resolve(out, 'replay_submission.mp4');
await mkdir(work, { recursive: true });
const graphics = index => resolve(work, `graphic-${index}.png`);
const metricsVideo = resolve(project, 'work/recut/metrics.mp4');

if (!options.includes('--assemble-only')) {
  const metrics = await prepareMedia(logoPath);
  const serveUrl = await bundle({ entryPoint: resolve(project, 'recut-graphics.jsx'), publicDir });
  const puppeteerInstance = await openBrowser('chrome', { browserExecutable });
  try {
    for (const [index, shot] of timeline.entries()) {
      if (endingOnly && shot.from < 290) continue;
      if (!shot.card && !shot.title && !shot.opener) continue;
      const inputProps = shot.opener ? {} : shot.card ? { variant: shot.card, item: shot.item ?? 0, concise: shot.concise ?? false }
        : { section: shot.section, title: shot.title, editorial };
      const id = shot.opener ? 'OpeningLabels' : shot.card ? 'RecutCard' : 'RecutOverlay';
      const composition = await selectComposition({ serveUrl, id, inputProps, puppeteerInstance });
      await renderStill({ serveUrl, composition, inputProps, puppeteerInstance, output: graphics(index), imageFormat: 'png' });
    }
    console.log('Remotion rendered the cards and shot labels.');
    if (!endingOnly && !options.includes('--stills-only')) {
      await mkdir(resolve(project, 'work/recut'), { recursive: true });
      const inputProps = { metrics };
      const composition = await selectComposition({ serveUrl, id: 'RecutMetrics', inputProps, puppeteerInstance });
      const { cancel, cancelSignal } = makeCancelSignal();
      const timer = setTimeout(cancel, 10 * 60 * 1000);
      try {
        await renderMedia({
          serveUrl, composition, inputProps, puppeteerInstance,
          outputLocation: metricsVideo, cancelSignal, codec: 'h264', muted: true, concurrency: 6,
          x264Preset: 'veryfast', crf: 16, imageFormat: 'jpeg',
        });
      } finally {
        clearTimeout(timer);
      }
      console.log('Remotion rendered all four count-up animations.');
    }
  } finally {
    await puppeteerInstance.close({ silent: true });
  }
}

if (!options.includes('--graphics-only') && !options.includes('--stills-only')) {
  const ffmpeg = args => run('ffmpeg', ['-hide_banner', '-loglevel', 'error', '-y', '-filter_threads', '2',
    '-filter_complex_threads', '2', ...args], { windowsHide: true });
  for (const shot of timeline) if (shot.src) await access(resolve(repo, shot.src));

  const parts = [];
  for (const [index, shot] of timeline.entries()) {
    const duration = shot.to - shot.from;
    const part = resolve(work, `part-${index}.mp4`);
    if (endingOnly && shot.from < 290) {
      await access(part);
      parts.push(part);
      continue;
    }
    const fit = (shot.crop ? `crop=${shot.crop},` : '') +
      'fps=30,scale=1920:1080:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:0x050a08,setsar=1,tpad=stop_mode=clone:stop_duration=10';
    let input;
    if (shot.opener) {
      input = shot.views.flatMap(source => ['-i', resolve(repo, source)]);
      input.push('-i', graphics(index), '-filter_complex', [
        ...shot.views.map((_, i) => `[${i}:v]fps=30,crop=640:1080,setsar=1[view${i}]`),
        '[view0][view1][view2]hstack=inputs=3[views]',
        '[views][3:v]overlay',
      ].join(';'));
    } else if (shot.card) {
      input = ['-loop', '1', '-framerate', '30', '-i', graphics(index)];
    } else if (shot.metric !== undefined) {
      input = ['-ss', String(shot.metric * 2.5), '-t', '2.5', '-i', metricsVideo,
        '-vf', 'fps=30,tpad=stop_mode=clone:stop_duration=10'];
    } else {
      input = ['-ss', String(shot.start ?? 0), '-i', resolve(repo, shot.src)];
      if (shot.title) {
        input.push('-i', graphics(index), '-filter_complex', `[0:v]${fit}[footage];[footage][1:v]overlay`);
      } else {
        input.push('-vf', fit);
      }
    }
    await ffmpeg([...input, '-frames:v', String(duration * 30), '-an', '-c:v', 'libx264', '-threads', '4',
      '-preset', 'veryfast', '-crf', '18', '-bf', '0', '-pix_fmt', 'yuv420p', '-video_track_timescale', '30000', part]);
    parts.push(part);
    console.log(`Packed ${shot.from}–${shot.to} s`);
  }
  const playlist = resolve(work, 'concat.txt');
  await writeFile(playlist, parts.map(path => `file '${path.replaceAll('\\', '/').replaceAll("'", "'\\''")}'\n`).join(''));
  const delivery = resolve(work, 'submission.mp4');
  await ffmpeg(['-f', 'concat', '-safe', '0', '-i', playlist, '-c', 'copy', '-movflags', '+faststart', delivery]);
  const { stdout } = await run('ffprobe', ['-v', 'error', '-show_entries',
    'stream=width,height,avg_frame_rate,codec_name,nb_frames:format=duration', '-of', 'json', delivery]);
  const { streams, format } = JSON.parse(stdout);
  const [video] = streams;
  if (streams.length !== 1 || video.codec_name !== 'h264' || video.width !== 1920 || video.height !== 1080 ||
      video.avg_frame_rate !== '30/1' || Number(video.nb_frames) !== duration * 30 || Number(format.duration) !== duration) {
    throw new Error(`The recut did not meet the delivery spec: ${stdout}`);
  }
  await rename(delivery, output);
  console.log(stdout);
}
