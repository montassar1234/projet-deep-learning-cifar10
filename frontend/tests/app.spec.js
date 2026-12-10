import {test, expect} from '@playwright/test';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');

test.beforeAll(async ({request}) => {
  // Le premier import de PyTorch peut être lent sur CPU sous Windows.
  await expect.poll(async () => {
    try {return (await (await request.get('/health', {timeout: 5000})).json()).model_loaded;}
    catch {return false;}
  }, {timeout: 90000, intervals: [500, 1000, 2000]}).toBe(true);
});

test('import réel, inférence, overlay fidèle et masquage', async ({page}) => {
  await page.goto('/');
  await expect(page.getByText('Modèle prêt', {exact: true})).toBeVisible();
  await page.getByLabel('Importer une image', {exact: true}).setInputFiles(path.join(root, 'examples/scratches.jpg'));
  const response = page.waitForResponse(r => r.url().includes('/predict?') && r.request().method() === 'POST');
  await page.getByRole('button', {name: 'Analyser l’image'}).click();
  const result = await (await response).json();
  expect(result.count).toBeGreaterThan(0);
  const boxes = page.getByTestId('defect-box');
  await expect(boxes).toHaveCount(result.count);
  const [x1, y1, x2, y2] = result.detections[0].bbox;
  await expect(boxes.first()).toHaveAttribute('x', String(x1));
  await expect(boxes.first()).toHaveAttribute('y', String(y1));
  expect(Number(await boxes.first().getAttribute('width'))).toBeCloseTo(x2-x1, 3);
  expect(Number(await boxes.first().getAttribute('height'))).toBeCloseTo(y2-y1, 3);
  await page.screenshot({path: path.join(root, 'results/interface_detection.png'), fullPage: true});
  await page.getByLabel('Afficher les zones').uncheck();
  await expect(page.getByTestId('defect-overlay')).toHaveCount(0);
  await page.getByLabel('Afficher les zones').check();
  await expect(page.getByTestId('defect-box')).toHaveCount(result.count);
});

test('exemple intégré, panne réseau et nouvelle tentative', async ({page}) => {
  await page.goto('/');
  await page.getByRole('button', {name: 'Rayures', exact: true}).click();
  await expect(page.getByRole('button', {name: 'Analyser l’image'})).toBeEnabled();
  await page.route('**/predict?*', route => route.abort(), {times: 1});
  await page.getByRole('button', {name: 'Analyser l’image'}).click();
  await expect(page.getByRole('alert')).toContainText('API injoignable');
  await expect(page.getByRole('button', {name: 'Analyser l’image'})).toBeEnabled();
  await page.getByRole('button', {name: 'Analyser l’image'}).click();
  await expect(page.getByTestId('defect-overlay')).toBeVisible();
  await expect(page.getByRole('alert')).toHaveCount(0);
});

test('fichier invalide et réponse de validation API', async ({page}) => {
  await page.goto('/');
  await page.getByLabel('Importer une image', {exact: true}).setInputFiles({name: 'faux.jpg', mimeType: 'image/jpeg', buffer: Buffer.from('pas une image')});
  await page.getByRole('button', {name: 'Analyser l’image'}).click();
  await expect(page.getByRole('alert')).toContainText('invalide');
  await expect(page.getByRole('button', {name: 'Analyser l’image'})).toBeEnabled();
});

test('écran mobile utilisable sans débordement horizontal', async ({page}) => {
  await page.setViewportSize({width: 390, height: 844});
  await page.goto('/');
  await expect(page.getByRole('heading', {name: 'Inspection de surface'})).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});

test('erreur serveur non JSON lisible et interface réutilisable', async ({page}) => {
  await page.goto('/');
  await page.getByRole('button', {name: 'Rayures', exact: true}).click();
  await page.route('**/predict?*', route => route.fulfill({status: 500, contentType: 'text/plain', body: 'Internal Server Error'}), {times: 1});
  await page.getByRole('button', {name: 'Analyser l’image'}).click();
  await expect(page.getByRole('alert')).toContainText('Erreur serveur HTTP 500');
  await expect(page.getByRole('button', {name: 'Analyser l’image'})).toBeEnabled();
});
