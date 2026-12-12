import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {unzipSync} from 'fflate';
import {chromium} from 'playwright';
import {createServer} from 'vite';
import {wavBytes} from '../src/audioEdit.js';

const samples = Array.from({length: 2}, (_, channel) =>
  Float32Array.from({length: 4 * 22050}, (_, i) => .1 * Math.sin(i * .07 * (channel + 1))));
const recording = Buffer.from(wavBytes(samples, 22050));
const words = [
  {start: .1, end: .7, text: 'Hello'},
  {start: 1, end: 1.4, text: 'um'},
  {start: 2, end: 3, text: 'there.'},
];
const result = {duration: 4, sample_rate: 22050, processing_seconds: 1, windows: [],
  model_manifest: {one_voice: {epoch: 0, sha256: 'synthetic'}}, segments: [{attribution: 'accepted', words}]};
const server = await createServer({server: {port: 0, host: '127.0.0.1'}, logLevel: 'error'});
let browser;
try {
  await server.listen();
  const base = server.resolvedUrls.local[0];
  browser = await chromium.launch();
  const page = await browser.newPage({viewport: {width: 390, height: 844}, hasTouch: true, reducedMotion: 'reduce'});
  page.setDefaultTimeout(6000);
  const errors = [], unexpected = [];
  let finishOldStatus, finishOldCancel;
  const oldStatus = new Promise(resolve => {finishOldStatus = resolve;});
  const oldCancel = new Promise(resolve => {finishOldCancel = resolve;});
  page.on('pageerror', error => errors.push(error.message));
  await page.route('**/*', async route => {
    const url = new URL(route.request().url());
    if (url.origin !== new URL(base).origin) return route.abort();
    if (!url.pathname.startsWith('/api/')) return route.continue();
    if (url.pathname.endsWith('/workspace/jobs/old-fixture')) {
      if (route.request().method() === 'DELETE') {await oldCancel; return route.fulfill({json: {status: 'cancelled'}});}
      await oldStatus;
      return route.fulfill({json: {id: 'old-fixture', status: 'failed'}});
    }
    if (url.pathname.endsWith('/workspace/jobs/new-fixture')) return route.fulfill({json: {id: 'new-fixture', status: 'running'}});
    if (url.pathname === '/api/poc/workspace/jobs/expired-fixture') return route.fulfill({json: {status: 'expired'}});
    if (!['/api/poc/health', '/api/one-voice/model'].includes(url.pathname)) unexpected.push(url.pathname);
    return route.fulfill({status: 503, json: {detail: 'Local offline fixture'}});
  });
  async function openProject(name) {
    await page.locator('summary').filter({hasText: 'Saved projects'}).tap();
    await page.getByRole('button', {name, exact: true}).tap();
  }
  async function openEditor() {
    const tab = page.getByRole('tab', {name: /^Transcript/});
    await tab.focus();
    await tab.press('End');
    await page.getByRole('link', {name: 'Download audio (.wav)'}).waitFor();
  }
  async function download(control) {
    const [file] = await Promise.all([page.waitForEvent('download'), control.click()]);
    return readFile(await file.path());
  }

  await page.goto(base + '#transcribe');
  await page.getByRole('button', {name: /Upload a file/}).tap();
  const input = page.getByLabel('Audio or video');
  await input.setInputFiles({name: 'empty.wav', mimeType: 'audio/wav', buffer: Buffer.alloc(0)});
  await page.getByText('This recording is empty.', {exact: false}).waitFor();
  await input.setInputFiles({name: 'tone.wav', mimeType: 'audio/wav', buffer: recording});
  await page.getByRole('button', {name: 'Select a passage'}).tap();
  await page.getByRole('button', {name: 'Use this passage'}).tap();
  await page.getByRole('heading', {name: 'Voice at 0:00'}).waitFor();
  await page.getByRole('button', {name: 'Play voice reference 1'}).tap();
  await page.waitForFunction(() => [...document.querySelectorAll('audio')].some(a => a.currentTime > .1 && !a.paused));
  await page.getByRole('button', {name: 'Pause voice reference 1'}).tap();
  console.log('Imported and auditioned a synthetic recording and a local voice reference at touch width.');

  // Add deterministic completed tracks to the imported project without a worker or microphone.
  await page.getByText('Saved on this device', {exact: true}).first().waitFor({state: 'attached'});
  await page.evaluate(async ({result}) => {
    const {projects} = await import('/src/recordingProjects.js');
    const [entry] = await projects('list');
    const project = await projects('get', entry.id);
    const tracks = ['A', 'B'].map(id => ({id, label: 'Voice ' + id, audio: project.recording, result}));
    await projects('save', {...project, id: 'prepared', name: 'Prepared tracks', original: project.recording, tracks});
    await projects('save', {...project, id: 'expired', name: 'Expired job', job: {id: 'expired-fixture', kind: 'extract', status: 'running'}});
    for (const id of ['old', 'new']) {
      await projects('save', {...project, id, name: id + ' job', job: {id: id + '-fixture', kind: 'extract', status: 'running'}});
    }
  }, {result});
  await page.reload();
  await openProject('Prepared tracks');
  await openEditor();
  const word = page.locator('.editor-word');
  await word.nth(0).tap();
  await page.getByRole('textbox', {name: 'Correct selected word'}).fill('Welcome');
  await page.getByRole('button', {name: 'Save text'}).click();
  await page.getByRole('button', {name: /^Welcome,/}).waitFor();
  const player = page.getByRole('group', {name: 'Editor audio'});
  await player.getByRole('button', {name: 'Play editor audio'}).tap();
  await page.waitForFunction(() => Boolean(document.querySelector('.editor-word.is-current')));
  await player.getByRole('button', {name: 'Pause editor audio'}).tap();

  await word.nth(1).focus();
  await word.nth(1).press('Escape');
  await word.nth(1).press('Enter');
  await word.nth(1).press('Shift+ArrowRight');
  assert.equal(await page.locator('.editor-word[aria-pressed=true]').count(), 2);
  await word.nth(2).press('Escape');
  await word.nth(1).tap();
  await page.getByRole('button', {name: 'Remove selected'}).tap();
  await page.getByRole('button', {name: 'Undo', exact: true}).focus();
  await page.keyboard.press('Control+z');
  await page.waitForFunction(() => !document.querySelector('.editor-word.is-removed'));
  await word.first().focus();
  await page.keyboard.press('Control+Shift+z');
  await page.waitForFunction(() => !!document.querySelector('.editor-word.is-removed'));

  const wav = await download(page.getByRole('link', {name: 'Download audio (.wav)'}));
  const srt = await download(page.getByRole('link', {name: 'Subtitles (.srt)'}));
  const txt = await download(page.getByRole('link', {name: 'Transcript (.txt)'}));
  assert.equal(wav.readUInt32LE(24), 22050);
  assert.equal(wav.readUInt16LE(22), 2);
  assert.equal(wav.readUInt32LE(40) / 4, Math.round(2.86 * 22050));
  assert.match(srt.toString(), /00:00:00,100 --> 00:00:01,860\nWelcome there\./);
  assert.equal(txt.toString().trim(), 'Welcome there.');
  const archive = unzipSync(await download(page.getByRole('button', {name: /Download all tracks/})));
  assert.ok(Buffer.from(archive['A-Voice-A.wav']).equals(wav), 'ZIP and editor must render identical edited audio');
  assert.ok(Buffer.from(archive['A-Voice-A.srt']).equals(srt));
  assert.ok(Buffer.from(archive['A-Voice-A.txt']).equals(txt));
  console.log('Keyboard selection and history, touch cuts, corrected playback, and WAV/SRT/TXT/ZIP agreed.');

  await page.locator('.project-library').getByText('Saved on this device', {exact: true}).waitFor({state: 'attached'});
  const savedCut = await page.evaluate(async () => {
    const {projects} = await import('/src/recordingProjects.js');
    return (await projects('get', 'prepared')).edits.A.removed;
  });
  assert.deepEqual(savedCut, [1]);
  // Reload immediately after the edit is visible, before the previous 450 ms debounce would fire.
  await word.nth(1).tap();
  await page.getByRole('button', {name: 'Restore selected'}).click();
  await page.waitForFunction(() => !document.querySelector('.editor-word.is-removed'));
  await page.reload();
  await openProject('Prepared tracks');
  await openEditor();
  assert.equal(await page.locator('.editor-word.is-removed').count(), 0, 'A committed restore must survive immediate reload');
  assert.equal(await word.nth(0).innerText(), 'Welcome');
  await page.getByRole('button', {name: 'Voice B', exact: true}).tap();
  await openEditor();
  assert.equal(await word.nth(0).innerText(), 'Hello', 'Edits belong to the selected voice');
  await openProject('Expired job');
  await page.getByRole('button', {name: 'Return to voice selection'}).waitFor();
  await page.getByText('The temporary server result expired.', {exact: false}).waitFor();
  await page.emulateMedia({reducedMotion: 'no-preference'});
  await openProject('old job');
  const cancel = page.getByRole('button', {name: 'Cancel processing'});
  await Promise.all([page.waitForRequest(req => req.method() === 'DELETE'), cancel.click()]);
  finishOldStatus();
  await page.getByRole('button', {name: 'Return to voice selection'}).waitFor();
  await Promise.all([
    page.waitForRequest(req => new URL(req.url()).pathname.endsWith('/workspace/jobs/new-fixture')),
    openProject('new job'),
  ]);
  await cancel.waitFor();
  const response = page.waitForResponse(res => res.request().method() === 'DELETE');
  finishOldCancel();
  await response;
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.ok(await cancel.isVisible(), 'Late cancellation for the previous project must leave the current job running');
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), true);
  assert.deepEqual(errors, []);
  assert.deepEqual(unexpected, []);
  console.log('Immediate reload, independent speaker edits, expiration and late cancellation across projects passed.');
} finally {
  await browser?.close();
  await server.close();
}
