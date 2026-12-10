import { spawnSync } from 'node:child_process';
import { mkdir } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { resolve } from 'node:path';

const root = fileURLToPath(new URL('../', import.meta.url));
const requireViewer = createRequire(resolve(root, 'viewer/tactical-3d/package.json'));
const { chromium } = requireViewer('playwright');
const url = new URL('/?page=analyst&section=whatif', process.argv[2] ?? 'http://127.0.0.1:8769');
const work = resolve(root, 'video/work/captures');
await mkdir(work, { recursive: true });

const size = { width: 1920, height: 1080 };
const browser = await chromium.launch({ channel: 'chrome' });
const context = await browser.newContext({ viewport: size, recordVideo: { dir: resolve(work, 'raw'), size } });
const page = await context.newPage();
const recording = page.video();
const webm = resolve(work, 'tacticore.webm');
try {
  await page.addInitScript(() => document.addEventListener('DOMContentLoaded', () => {
    const cover = document.createElement('div');
    cover.id = 'tacticore-preroll';
    cover.style.cssText = 'position:fixed;inset:0;background:#000;z-index:2147483647';
    document.body.append(cover);
  }));
  await page.goto(url.href);
  const chartHeading = page.getByRole('heading', { name: 'Observed vs scenario' });
  await chartHeading.waitFor({ timeout: 120000 });
  const chart = chartHeading.locator('..').locator('..');
  await page.locator('.js-plotly-plot').first().waitFor({ timeout: 15000 });
  await chart.scrollIntoViewIfNeeded();
  await page.evaluate(() => document.querySelector('#tacticore-preroll')?.remove());
  await page.waitForTimeout(2500);
  // Move from the native chart to the controls and observed/estimated result cards.
  const chartBox = await chartHeading.boundingBox();
  if (chartBox) await page.mouse.move(chartBox.x + 70, chartBox.y + 30);
  await page.mouse.wheel(0, -350);
  await page.waitForTimeout(2600);
  await page.mouse.wheel(0, 250);
  await page.waitForTimeout(2500);
  await page.screenshot({ path: resolve(work, 'tacticore-review.png') });
  await page.close();
  await recording.saveAs(webm);
} finally {
  await context.close();
  await browser.close();
}
const ffmpeg = args => {
  const result = spawnSync('ffmpeg', ['-hide_banner', ...args], { encoding: 'utf8' });
  if (result.error || result.status !== 0) throw result.error || new Error(result.stderr);
  return result.stderr;
};
const analysis = ffmpeg(['-i', webm, '-vf', 'blackdetect=d=0.4:pix_th=0.035:pic_th=0.995', '-an', '-f', 'null', '-']);
const edge = analysis.match(/black_start:[\d.]+ black_end:([\d.]+)/);
if (!edge) throw new Error('Cannot identify the start of the TactiCore recording.');
ffmpeg(['-y', '-ss', edge[1], '-i', webm, '-frames:v', '210', '-an', '-vf', 'fps=30,tpad=stop_mode=clone:stop_duration=1',
  '-c:v', 'libx264', '-preset', 'fast', '-crf', '16', '-pix_fmt', 'yuv420p', resolve(work, 'tacticore.mp4')]);
