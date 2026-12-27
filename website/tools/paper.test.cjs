// Compare computed scores against the fixed, separately transcribed paper tables.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { runInNewContext } = require('node:vm');
const read = file => readFileSync(join(__dirname, '..', file), 'utf8');
function data(name, method) {
  const text = read('data/' + name + '.js').trim(),
    prefix = 'RECITE.' + method + '(';
  assert.ok(text.startsWith(prefix) && text.endsWith(')'));
  return JSON.parse(text.slice(prefix.length, -1));
}
const { samples, models, judges } = data('index', 'index');
const page = read('paper.html');
const namedSample = runInNewContext(read('recite.js') + '\nRECITE.namedSample');

test('Explorer and published results use the shared navigation', () => {
  const header = require('./header.cjs');
  for (const file of ['explore.html', 'paper.html']) {
    const bar = read(file).match(/<header class="top">[\s\S]*?<\/header>/)?.[0];
    assert.equal(bar, header(file), 'Refresh the navigation with node tools/header.cjs');
    assert.ok(bar.includes(`href="${file}" aria-current="page"`));
    assert.equal(bar.match(/aria-current=/g).length, 1);
  }
});

function table(name, length) {
  const body = page
    .split('id="t-' + name + '">')[1]
    .split('</table>')[0]
    .split('<tbody>')[1];
  const rows = [...body.matchAll(/<tr>(.*?)<\/tr>/g)].map(match =>
    [...match[1].matchAll(/<t[hd][^>]*>(.*?)<\/t[hd]>/g)].map(c => c[1].replace(/<[^>]*>/g, '')),
  );
  assert.equal(rows.length, length);
  return rows;
}
function index(name) {
  const i = models.findIndex(m => m.name === name);
  assert.ok(i >= 0, name);
  return i;
}
const sum = a => a.reduce((s, x) => s + x, 0);
const mean = a => sum(a) / a.length;
const sd = (a, adjust = 0) => Math.sqrt(sum(a.map(x => (x - mean(a)) ** 2)) / (a.length - adjust));
function pearson(a, b) {
  const x = mean(a),
    y = mean(b);
  return mean(a.map((v, i) => (v - x) * (b[i] - y))) / (sd(a) * sd(b));
}
const vals = (rows, k, i = 0) => rows.map(r => r.m[k]?.[i]).filter(x => x != null);

test('Table 1 and release coverage', () => {
  assert.equal(samples.length, 292);
  assert.equal(new Set(samples.map(s => s.id)).size, 292);
  assert.equal(models.length, 10);
  assert.equal(sum(models.map((_, k) => vals(samples, k).length)), 2899);
  assert.equal(sum(models.map((_, k) => vals(samples, k, 6).length)), 2898);
  assert.equal(sum(samples.map(r => r.o.length)), 1620);
  for (const [key, mu, s, min, max, precision] of [
    ['c', 40541, 17722, 684, 171141, 0],
    ['n', 25, 15.8, 5, 140, 1],
    ['e', 37.4, 24.3, 6, 205, 1],
  ]) {
    const x = samples.map(r => r[key]);
    assert.deepEqual(
      [+mean(x).toFixed(precision), +sd(x, 1).toFixed(precision), Math.min(...x), Math.max(...x)],
      [mu, s, min, max],
    );
  }
  const count = i => sum(samples.map(r => r.coverage[i]));
  assert.equal((count(0) / count(1)).toFixed(3), '0.877');
  for (const r of samples) assert.equal(r.x, r.coverage[0] / r.coverage[1]);
});

test('Table 3 · 70 means and 70 population standard deviations', () => {
  for (const [name, answers, ...expected] of table('main', 10)) {
    const k = index(name);
    const actual = [10, 11, 12, 13, 0, 5, 14].map(i => {
      const v = vals(samples, k, i),
        digits = i === 5 ? 1 : 3;
      assert.equal(v.length, models[k].key === 'qwen' ? 271 : 292);
      assert.equal(+answers, v.length, name);
      return mean(v).toFixed(digits) + ' ± ' + sd(v).toFixed(digits);
    });
    assert.deepEqual(actual, expected, name);
  }
});

test('Table 4 · 40 means, including the original curve-based F1 and SHD', () => {
  for (const [name, answers, ...expected] of table('named', 10)) {
    const k = index(name);
    const actual = [15, 16, 6, 7].map(i => {
      const v = vals(samples, k, i);
      assert.equal(v.length, models[k].key === 'qwen' ? 270 : 292);
      assert.equal(+answers, v.length, name);
      return mean(v).toFixed(i === 7 ? 1 : 3);
    });
    assert.deepEqual(actual, expected, name);
  }
});

test('Every scored graph is present in the right experiment, including empty answers', () => {
  let total = 0,
    empty = 0;
  for (const r of samples) {
    const d = data('s/' + r.id, 'sample'),
      alt = namedSample(d);
    assert.deepEqual([d.id, d.n.length, d.e.length], [r.id, r.n, r.e]);
    models.forEach(({ key }, k) => {
      const v = r.m[k],
        g = alt.m[key];
      assert.equal(Boolean(d.m[key]), Boolean(v));
      assert.equal(Boolean(g), v?.[6] != null);
      if (!g) return;
      total++;
      if (!g.e.length) empty++;
      for (const [a, b] of g.e) assert.ok(g.n[a] && g.n[b]);
      assert.equal(g.nr.length, alt.n.length);
      assert.equal(g.np.length, g.n.length);
      const matched = [...g.ep].filter(c => c === 'h').length;
      assert.equal(matched, [...g.er].filter(c => c === 'h').length);
      assert.equal(v[7], alt.e.length + g.e.length - 2 * matched);
      assert.ok(Math.abs(v[6] - (2 * v[15] * v[16]) / (v[15] + v[16])) < 1e-12);
      assert.equal(v[5], Math.trunc(v[5]));
    });
  }
  assert.equal(total, 2898);
  assert.equal(empty, 13);
  assert.equal(samples[0].m[0][6].toFixed(3), '0.532');
  assert.equal(samples.find(r => r.id === 231).m[index('Qwen 2.5 32B')][6], null);
});

for (const [key, file] of [
  ['x', 'lenient_figure2_fixed'],
  ['xs', 'strict_figure15_fixed'],
]) {
  test(file + ' · 27 original values', () => {
    const rows = read('tools/' + file + '.csv')
      .trim()
      .split(/\r?\n/)
      .slice(1);
    assert.equal(rows.length, 9);
    for (const line of rows) {
      const [name, ...target] = line.split(',');
      const k = index(name.replace('Deepseek', 'DeepSeek').replace('Qwen 32B', 'Qwen 2.5 32B'));
      const bin = r => (r[key] > 0.9 ? 2 : r[key] > 0.5 ? 1 : 0);
      assert.equal(target.length, 3);
      target.forEach((expected, i) => {
        const m = mean(
          vals(
            samples.filter(r => bin(r) === i),
            k,
          ),
        );
        assert.ok(Math.abs(m - Number(expected)) < 1e-10, name + ' ' + i);
      });
    }
  });
}
test('Appendix B and Table 16 · publication month and feedback loops', () => {
  for (const [name, , before, after] of table('cutoffs', 3)) {
    const k = index(name),
      cut = models[k].cutoff;
    assert.deepEqual(
      [false, true].map(on =>
        mean(
          vals(
            samples.filter(r => r.d >= cut === on),
            k,
          ),
        ).toFixed(3),
      ),
      [before, after],
    );
  }
  assert.equal(sum(samples.map(r => r.l)), 264);
  for (const [name, ...expected] of table('cycles', 10))
    assert.deepEqual(
      [0, 1].map(on =>
        mean(
          vals(
            samples.filter(r => r.l === on),
            index(name),
          ),
        ).toFixed(3),
      ),
      expected,
    );
});
test('Tables 8 and 10 · common judge pairs, with Table 9 held as printed', () => {
  const paired = (a, b, model = null) => {
    const ix = [a, b].map(name => judges.findIndex(j => j.name === name));
    const pairs = [];
    for (const r of samples)
      r.m.forEach((v, k) => {
        if (!v || (model != null && model !== k)) return;
        const p = ix.map(j => (j === 0 ? v[0] : r.o.find(x => x[0] === k && x[1] === j)?.[2]));
        if (p.every(Number.isFinite)) pairs.push(p);
      });
    return [
      pairs.length,
      pearson(
        pairs.map(p => p[0]),
        pairs.map(p => p[1]),
      ),
      mean(pairs.map(([x, y]) => x - y)),
    ];
  };
  for (const [a, b, n, r, d] of table('judges', 3)) {
    const [m, c, x] = paired(a, b);
    assert.deepEqual([m, +c.toFixed(3), +x.toFixed(3)], [+n, +r, +d]);
  }
  for (const [name, n, d] of table('family', 3)) {
    const [m, , x] = paired('DeepSeek v3.2', 'Gemini 3 Flash', index(name));
    assert.deepEqual([m, +x.toFixed(3)], [+n, +d]);
  }
  assert.deepEqual(
    table('matched', 6).map(r => r.slice(2)),
    [
      ['0.863', '-0.055'],
      ['0.912', '+0.070'],
      ['0.788', '-0.020'],
      ['0.863', '-0.055'],
      ['0.912', '+0.070'],
      ['0.912', '+0.070'],
    ],
  );
});
test('Table 20 · all six historical trace medians and Pearson correlations', () => {
  for (const [name, median, r] of table('traces', 6)) {
    const k = index(name),
      rows = samples.filter(x => x.m[k]?.[8] > 0);
    const v = vals(rows, k, 8);
    assert.equal(pearson(v, vals(rows, k)).toFixed(3), r, name);
    v.sort((x, y) => x - y);
    assert.equal(
      Math.round((v[Math.floor(v.length / 2)] + v[Math.floor((v.length - 1) / 2)]) / 2000) + 'K',
      median,
    );
  }
});
