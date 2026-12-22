import { execFile as execute } from 'node:child_process';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { promisify } from 'node:util';
import { out, prepareMedia, project, publicDir, repo } from './media.mjs';
import { credit, evidenceCards, platform, roadmap, shots } from './timeline.mjs';

const run = promisify(execute);
const requireViewer = createRequire(resolve(repo, 'viewer/tactical-3d/package.json'));
const { chromium } = requireViewer('playwright');
const [logoPath, executablePath, mode] = process.argv.slice(2);
const metrics = await prepareMedia(logoPath);
const logo = (await readFile(resolve(publicDir, 'replay-logo.png'))).toString('base64');
const work = resolve(project, 'work/fallback');
await mkdir(work, { recursive: true });

const logoImage = `<img src="data:image/png;base64,${logo}" alt="RE:PLAY">`;
const evidence = evidenceCards(metrics);
const cards = {
  title: `<main class="center title">${logoImage}<hr><h1>${platform}</h1><p>${credit}</p></main>`,
  evidence: `<main class="evidence"><label>Prototype evidence</label><h1>What we measured</h1><div class="stats">${evidence.map(([,suffix,label]) =>
    `<section><strong><span class="number">0</span>${suffix}</strong><div>${label}</div></section>`).join('')}</div></main>`,
  roadmap: `<main class="center roadmap"><label>Roadmap</label><h1>Designed, still to build</h1><ul>${roadmap.map(item => `<li>${item}</li>`).join('')}</ul><p>The footage shows the desktop training prototype.</p></main>`,
  closing: `<main class="center closing">${logoImage}<h1>See the interactive demo</h1><p>[DEMO LINK]</p></main>`,
};
const graphicsCss = `
  * { box-sizing: border-box }
  body { margin: 0; width: 1920px; height: 1080px; background: #050a08; color: #edf7f1; font-family: "Century Gothic", sans-serif }
  h1,h2 { margin: 0; line-height: 1.07; letter-spacing: -.04em }
  p { color: #aabbb2; font-size: 28px; line-height: 1.43 }
  label { color: #b8ff3d; font-weight: bold; letter-spacing: .15em; text-transform: uppercase; font-size: 21px }
  hr { width: 49px; height: 3px; background: #b8ff3d; border: 0; margin: 25px 0 0 }
  img { filter: brightness(0) invert(1); width: 670px }
  .center,.shot { display:flex; flex-direction: column; justify-content:center; height:1080px }
  .title,.roadmap { margin:0 144px }
  .title hr { width:92px; height:4px; margin:62px 0 34px }
  .title h1 { font-size:74px; max-width:1290px }
  .title p { margin-top:36px }
  .shot { margin-left:74px; width:365px }
  .shot h2 { margin-top:24px }
  .shot p { font-size:26px; margin:24px 0 0 }
  .evidence { padding:105px 136px }
  .evidence h1 { font-size:74px; margin-top:22px }
  .stats { margin-top:77px; display:grid; grid-template-columns:1fr 1fr; gap:55px 90px }
  .stats section { font-size:26px; border-top:2px solid #385144; padding-top:28px }
  .stats section:last-child { border-color:#b8ff3d }
  .stats strong { display:block; font-size:102px; line-height:1.1; color:#b8ff3d; margin-bottom:13px }
  .stats section:last-child strong { font-size:73px }
  .roadmap h1 { font-size:82px; margin-top:30px }
  .roadmap ul { margin:60px 0 0; padding:0; list-style:none; width:1270px }
  .roadmap li { padding:24px 0; font-size:42px; border-top:1px solid #385144 }
  .roadmap p { font-size:24px; margin:32px 0 0 }
  .closing { align-items:center }
  .closing img { width:650px }
  .closing h1 { font-size:58px; margin-top:63px }
  .closing p { font-size:30px; color:#b8ff3d; margin-top:29px }
`;

if (mode !== '--reuse-graphics') {
  const browser = await chromium.launch(executablePath ? { executablePath } : { channel: 'chrome' });
  try {
    const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
    for (const [index, shot] of shots.entries()) {
      if (shot.fullBleed) continue;
      const { card, title, detail, section } = shot;
      const markup = card ? cards[card] : `<main class="shot"><label>${section}</label>
        <h2 style="font-size:${title.length > 35 ? 54 : 65}px">${title}</h2><hr>${detail ? `<p>${detail}</p>` : ''}</main>`;
      await page.setContent(`<!doctype html><meta charset="utf-8"><style>${graphicsCss}</style>${markup}`);
      if (card !== 'evidence') {
        await page.screenshot({ path: resolve(work, `graphic-${index}.png`) });
        continue;
      }
      for (let frame = 0; frame <= 123; frame++) {
        await page.locator('.number').evaluateAll((nodes, { values, frame }) => {
          nodes.forEach((node, index) => {
            const progress = Math.max(0, Math.min(1, (frame * 3 - 22 - index * 92) / 65));
            node.textContent = Math.round(values[index] * progress).toLocaleString('en-US');
          });
        }, { values: evidence.map(([value]) => value), frame });
        await page.screenshot({ path: resolve(work, `count-${String(frame).padStart(3, '0')}.png`) });
      }
    }
  } finally {
    await browser.close();
  }
}
if (mode === '--graphics-only') process.exit(0);

const dissolve = 0.4;
const transitionFrames = 12;
const common = ['-an', '-c:v', 'libx264', '-threads', '4', '-preset', 'veryfast', '-crf', '18',
  '-bf', '0', '-pix_fmt', 'yuv420p', '-video_track_timescale', '30000'];
const file = (prefix, index) => resolve(work, `${prefix}-${index}.mp4`);
const ffmpeg = args => run('ffmpeg', ['-hide_banner', '-loglevel', 'error', '-y', '-filter_threads', '2',
  '-filter_complex_threads', '2', ...args], { windowsHide: true });

for (const [index, shot] of shots.entries()) {
  const duration = shot.to - shot.from;
  const graphic = resolve(work, `graphic-${index}.png`);
  let args = ['-loop', '1', '-framerate', '30', '-i', graphic];
  if (shot.fullBleed) {
    args = ['-i', resolve(publicDir, shot.src), '-vf', 'fps=30,tpad=stop_mode=clone:stop_duration=0.4'];
  } else if (shot.src) {
    const available = shot.available ? ['-t', String(shot.available)] : [];
    args.push('-ss', String(shot.start ?? 0), ...available, '-i', resolve(publicDir, shot.src),
      '-filter_complex',
      '[1:v]fps=30,scale=1384:778:flags=lanczos,setsar=1,tpad=stop_mode=clone:stop_duration=9[clip];[0:v][clip]overlay=480:150');
  } else if (shot.card === 'evidence') {
    args = ['-framerate', '10', '-i', resolve(work, 'count-%03d.png'),
      '-vf', 'fps=30,tpad=stop_mode=clone:stop_duration=30'];
  }
  const tail = index === shots.length - 1 ? 0 : transitionFrames;
  await ffmpeg([...args, '-frames:v', String(duration * 30 + tail),
    ...common, '-force_key_frames', `0,${dissolve},${duration}`, file('base', index)]);
  console.log(`FFmpeg cut ${index + 1}/${shots.length} · ${shot.section ?? shot.card}`);
}

const parts = [];
for (const [index, { from, to }] of shots.entries()) {
  const duration = to - from;
  const base = file('base', index);
  if (index > 0) {
    const previous = shots[index - 1];
    const transition = file('transition', index);
    await ffmpeg(['-ss', String(previous.to - previous.from), '-i', file('base', index - 1), '-i', base,
      '-filter_complex', '[0:v][1:v]xfade=transition=fade:duration=0.4:offset=0',
      '-frames:v', String(transitionFrames), ...common, transition]);
    parts.push(transition);
  }
  const core = file('core', index);
  await ffmpeg(['-ss', index ? String(dissolve) : '0', '-i', base, '-c', 'copy',
    '-frames:v', String(duration * 30 - (index ? transitionFrames : 0)), core]);
  parts.push(core);
}
const list = resolve(work, 'concat.txt');
await writeFile(list, parts.map(path => `file '${path.replaceAll('\\', '/').replaceAll("'", "'\\''")}'`).join('\n') + '\n');
await ffmpeg(['-f', 'concat', '-safe', '0', '-i', list, '-c', 'copy', '-movflags', '+faststart',
  resolve(out, 'replay_submission.mp4')]);
