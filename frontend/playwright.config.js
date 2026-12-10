import {defineConfig} from '@playwright/test';
export default defineConfig({
  testDir: './tests', workers: 1, timeout: 60000,
  reporter: [['list'], ['json', {outputFile: '../results/browser_tests.json'}]],
  use: {baseURL: process.env.E2E_BASE_URL || 'http://127.0.0.1:8000', headless: true, viewport: {width: 1200, height: 900}},
});
