import { execFileSync } from 'node:child_process';
import { copyFile, mkdir, readFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export const project = dirname(fileURLToPath(import.meta.url));
export const repo = resolve(project, '..');
export const publicDir = resolve(project, 'public');
export const out = resolve(project, 'out');

export async function prepareMedia(logoPath) {
  if (!logoPath) throw new Error('Supply the original transparent RE:PLAY logo PNG as the first argument.');
  const readJson = async path => JSON.parse(await readFile(resolve(repo, path), 'utf8'));
  const [python, calibration, clip] = await Promise.all([
    readJson('outputs/validation/cv41/test_results.json'),
    readJson('outputs/validation/cv41/known_true_replay_fullspan/scenario_summary.json'),
    readJson('viewer/tactical-3d/public/data/sample_match_30s.json'),
  ]);
  if (python.full_suite !== 'PASS' || python.failures || python.errors || python.skipped) {
    throw new Error('The recorded Python test run is not a complete pass.');
  }
  const jsReport = execFileSync(process.execPath, ['--test', '--test-reporter=spec', 'tests/*.test.mjs'], {
    cwd: resolve(repo, 'viewer/tactical-3d'),
    encoding: 'utf8',
  });
  const metrics = {
    python: python.tests,
    javascript: Number(jsReport.match(/^ℹ pass (\d+)$/m)?.[1]),
    clipSeconds: clip.source.video.duration_ms / 1000,
    unavailable: calibration.counts.calibration_modes.UNAVAILABLE,
    total: calibration.source.frames,
    limitSeconds: calibration.source.duration_seconds,
  };
  if (metrics.python !== 773 || metrics.javascript !== 59 || metrics.clipSeconds !== 30 ||
      metrics.unavailable !== 1075 || metrics.total !== 2125 || metrics.limitSeconds !== 85 ||
      clip.frames.length !== clip.source.video.frame_count) {
    throw new Error(`The measured evidence no longer matches this cut: ${JSON.stringify(metrics)}`);
  }
  await mkdir(publicDir, { recursive: true });
  await mkdir(out, { recursive: true });
  const captures = ['orbit', 'push', 'first-person', 'replay-half', 'replay-normal'];
  await Promise.all([
    copyFile(logoPath, resolve(publicDir, 'replay-logo.png')),
    copyFile(resolve(repo, 'data/test/sample_match.mp4'), resolve(publicDir, 'source.mp4')),
    copyFile(resolve(repo, 'outputs/validation/combined_best_pipeline/sample_match/side_by_side_tactical_2d.mp4'),
      resolve(publicDir, 'analysis.mp4')),
    ...captures.map(name => copyFile(resolve(project, 'work/captures', `${name}.mp4`), resolve(publicDir, `${name}.mp4`))),
  ]);
  execFileSync('ffmpeg', [
    '-hide_banner', '-loglevel', 'error', '-y', '-loop', '1', '-framerate', '30',
    '-i', resolve(repo, 'outputs/validation/stage_11/f022_decision_mistake_deep_audit.jpg'),
    '-vf', 'crop=876:390:994:164,scale=1920:854:flags=lanczos,pad=1920:1080:0:112:color=0x050a08,setsar=1',
    '-frames:v', '105', '-an', '-c:v', 'libx264', '-threads', '4', '-preset', 'veryfast', '-crf', '17',
    '-pix_fmt', 'yuv420p', resolve(publicDir, 'reference-option.mp4'),
  ]);
  return metrics;
}
