import playwright from '../frontend/node_modules/playwright-core/index.js';
const { chromium } = playwright;
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const outputDir = path.join(root, 'results', 'demo-video');
fs.mkdirSync(outputDir, { recursive: true });
for (const name of fs.readdirSync(outputDir)) {
  if (name.endsWith('.webm')) fs.rmSync(path.join(outputDir, name));
}

const browser = await chromium.launch({ headless: true });
const context = await browser.newContext({
  viewport: { width: 1440, height: 900 },
  recordVideo: { dir: outputDir, size: { width: 1440, height: 900 } },
});
const page = await context.newPage();

await page.goto('http://127.0.0.1:8000/', { waitUntil: 'networkidle' });
await page.waitForTimeout(1800);
await page.getByRole('button', { name: 'rayures' }).click();
await page.waitForTimeout(1200);
await page.getByRole('button', { name: 'Analyser l’image' }).click();
await page.locator('.result-summary').waitFor({ state: 'visible', timeout: 30000 });
await page.waitForTimeout(3500);
await page.getByRole('checkbox', { name: 'Afficher les zones' }).uncheck();
await page.waitForTimeout(1200);
await page.getByRole('checkbox', { name: 'Afficher les zones' }).check();
await page.waitForTimeout(1800);

await context.close();
await browser.close();

const videos = fs.readdirSync(outputDir).filter(name => name.endsWith('.webm'));
if (videos.length !== 1) throw new Error(`Expected one video, found ${videos.length}`);
const source = path.join(outputDir, videos[0]);
const target = path.join(root, 'results', 'demonstration_defauts_industriels.webm');
fs.copyFileSync(source, target);
fs.rmSync(source);
console.log(target);
