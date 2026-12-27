// Assemble the same static files for local review, PR previews and Pages.
const assert = require('node:assert/strict');
const { copyFileSync, mkdirSync, readFileSync, lstatSync } = require('node:fs');
const { join } = require('node:path');

const root = join(__dirname, '..');
const output = process.argv[2];
assert.ok(output, 'Usage: node website/tools/stage.cjs <new output directory>');

const files = [
  'index.html',
  'explore.html',
  'paper.html',
  'home.js',
  'explore.js',
  'recite.js',
  'site.css',
  'explore.css',
  'assets/acl.svg',
  'assets/huggingface.svg',
  'assets/icon.svg',
  'assets/plex-sans.woff2',
  'assets/plex-sans-LICENSE.txt',
  'assets/preview.png',
  'data/index.js',
];

// Include only the data referenced by the index. Each response file is loaded on demand.
const index = readFileSync(join(root, 'data/index.js'), 'utf8').trim();
const { samples, models } = JSON.parse(index.slice('RECITE.index('.length, -1));
assert.equal(new Set(samples.map(row => row.id)).size, samples.length, 'Duplicate sample ID');
for (const { id, m } of samples) {
  assert.ok(Number.isSafeInteger(id) && id > 0, 'Invalid sample ID');
  const raw = `data/r/${id}.js`;
  const text = readFileSync(join(root, raw), 'utf8').trim();
  const prefix = `RECITE.raw(${id},`;
  assert.ok(text.startsWith(prefix) && text.endsWith(')'), raw);
  const responses = JSON.parse(text.slice(prefix.length, -1));
  for (const [i, model] of models.entries()) {
    const answer = responses[model.key];
    assert.equal(Boolean(answer), Boolean(m[i]), `${raw} · ${model.key}`);
    if (answer) {
      assert.ok(
        Array.isArray(answer) && answer.length === 2 && answer.every(s => typeof s === 'string'),
        raw,
      );
    }
  }
  files.push(raw, `data/s/${id}.js`);
}

// Require a fresh directory so a previous build cannot leave files in the artifact.
mkdirSync(output);
for (const dir of ['assets', 'data', 'data/r', 'data/s']) {
  assert.ok(lstatSync(join(root, dir)).isDirectory(), dir);
  mkdirSync(join(output, dir));
}
for (const file of files) {
  const source = join(root, file);
  assert.ok(lstatSync(source).isFile(), file);
  copyFileSync(source, join(output, file));
}
console.log(`Staged ${files.length} files for ${samples.length} samples in ${output}`);
