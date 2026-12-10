import { execFile } from 'node:child_process';
import { readFile, rename } from 'node:fs/promises';
import { basename, resolve } from 'node:path';
import { promisify } from 'node:util';
import { out, project } from './media.mjs';

const run = promisify(execFile);
const work = resolve(project, 'work/narration');
const input = process.argv[2] ? resolve(process.argv[2]) : resolve(out, 'replay_submission.mp4');
const output = resolve(out, 'replay_submission_narrated.mp4');
const mixed = resolve(work, 'with-narration.mp4');
const cues = JSON.parse(await readFile(resolve(project, 'narration.json'), 'utf8'));
const duration = 300;
const clips = cues.map((_, index) => resolve(work, `cue-${index + 1}.wav`));
const { stdout: source } = await run('ffprobe', [
  '-v', 'error', '-show_entries', 'format=duration', '-of', 'default=nw=1:nk=1', input,
]);
if (Number(source) !== duration) throw new Error('Narration is timed for the five-minute cut.');

const filters = [];
for (const [index, [start]] of cues.entries()) {
  const { stdout } = await run('ffprobe', [
    '-v', 'error', '-show_entries', 'format=duration', '-of', 'default=nw=1:nk=1', clips[index],
  ]);
  const seconds = Number(stdout);
  const next = cues[index + 1]?.[0] ?? duration;
  if (!Number.isFinite(seconds) || seconds <= 0 || start + seconds > next) {
    throw new Error(`Cue exceeds its slot: ${basename(clips[index])}`);
  }
  filters.push(`[${index + 1}:a]aresample=48000,highpass=f=75,acompressor=threshold=0.12:ratio=2.5:attack=8:release=100,loudnorm=I=-16:TP=-1.5:LRA=5,aresample=48000,asetpts=N/SR/TB,adelay=${Math.round(start * 1000)}[voice${index}]`);
}
filters.push(cues.map((_, index) => `[voice${index}]`).join('') +
  `amix=inputs=${cues.length}:normalize=0,apad=whole_len=${duration * 48000},atrim=end_sample=${duration * 48000},asetpts=N/SR/TB[narration]`);
await run('ffmpeg', [
  '-v', 'error', '-y', '-i', input, ...clips.flatMap(file => ['-i', file]),
  '-filter_complex', filters.join(';'), '-map', '0:v:0', '-map', '[narration]',
  '-t', String(duration), '-c:v', 'copy', '-c:a', 'aac', '-b:a', '160k', '-metadata:s:a:0', 'language=eng',
  '-movflags', '+faststart', mixed,
]);
await rename(mixed, output);
