import { execFile } from 'node:child_process';
import { rename } from 'node:fs/promises';
import { resolve } from 'node:path';
import { promisify } from 'node:util';
import { out, project } from './media.mjs';

const run = promisify(execFile);
const work = resolve(project, 'work/narration');
const input = process.argv[2] ? resolve(process.argv[2]) : resolve(out, 'replay_submission.mp4');
const output = resolve(out, 'replay_submission_full_narration.mp4');
const mixed = resolve(work, 'with-narration.mp4');
const audio = resolve(work, 'full-narration.wav');
const duration = 300;
for (const file of [input, audio]) {
  const { stdout } = await run('ffprobe', [
    '-v', 'error', '-show_entries', 'format=duration', '-of', 'default=nw=1:nk=1', file,
  ]);
  if (Number(stdout) !== duration) throw new Error(`Expected a five-minute input: ${file}`);
}
await run('ffmpeg', [
  '-v', 'error', '-y', '-i', input, '-i', audio, '-map', '0:v:0', '-map', '1:a:0',
  '-t', String(duration), '-c:v', 'copy', '-c:a', 'aac', '-b:a', '160k', '-metadata:s:a:0', 'language=eng',
  '-movflags', '+faststart', mixed,
]);
await rename(mixed, output);
