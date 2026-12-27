/* Filters, scores, scatter plot, sample list and the page for one sample. */
(async () => {
  const { models: MODELS, judges: JUDGES, samples: ALL } = await RECITE.getIndex();
  const $ = id => document.getElementById(id);
  const h = (tag, props = {}, ...kids) => {
    const x = document.createElement(tag);
    for (const k in props) k in x && k !== 'list' ? (x[k] = props[k]) : x.setAttribute(k, props[k]);
    x.append(...kids.filter(k => k != null));
    return x;
  };
  const sv = (tag, attrs, parent, text) => {
    const x = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const k in attrs) x.setAttribute(k, attrs[k]);
    if (text != null) x.textContent = text;
    parent?.append(x);
    return x;
  };
  const num = v => v.toLocaleString('en-US'),
    MON = 'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(' '),
    month = d => `${MON[d % 12]}\u00a0${Math.floor(d / 12)}`,
    plural = (n, w) => `${num(n)}\u00a0${w}${n === 1 ? '' : 's'}`;
  const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
  const slot = {
    F1: 0,
    precision: 1,
    recall: 2,
    vars: 3,
    links: 4,
    shd: 5,
    named: 6,
    namedshd: 7,
    think: 8,
    nodep: 10,
    noder: 11,
    edgep: 12,
    edger: 13,
    normshd: 14,
    namedp: 15,
    namedr: 16,
  };

  const METRICS = [
    ['F1', 'F1, nodes and edges'],
    ['nodep', 'Node precision'],
    ['noder', 'Node recall'],
    ['edgep', 'Edge precision'],
    ['edger', 'Edge recall'],
    ['shd', 'SHD'],
    ['normshd', 'Normalized SHD'],
    ['precision', 'Overall precision'],
    ['recall', 'Overall recall'],
    ['vars', 'F1, nodes only'],
    ['links', 'F1, edges only'],
    ['named', 'F1, node names given'],
    ['namedp', 'Precision, node names given'],
    ['namedr', 'Recall, node names given'],
    ['namedshd', 'SHD, node names given'],
  ];
  const metricNames = {
    F1: 'F₁',
    named: 'F₁',
    namedp: 'Precision',
    namedr: 'Recall',
    namedshd: 'SHD',
    nodep: 'Node precision',
    noder: 'Node recall',
    edgep: 'Edge precision',
    edger: 'Edge recall',
    shd: 'SHD',
    normshd: 'Normalized SHD',
    precision: 'Overall precision',
    recall: 'Overall recall',
    vars: 'Node F₁',
    links: 'Edge F₁',
  };
  const metricName = () => metricNames[S.metric];
  const isNamed = (metric = S.metric) => metric.startsWith('named');
  const distance = m => m === 'shd' || m === 'namedshd';
  const lower = m => m.includes('shd'),
    show = (v, m) => (distance(m) ? v.toFixed(1) : v.toFixed(3));
  const share = x => Math.floor(x * 100 + 1e-9);
  const RANGES = {
    d: { name: 'Published', get: r => r.d, text: month },
    w: { name: 'Text length', get: r => r.c, text: v => num(v) + ' chars', log: true },
    n: { name: 'Nodes', get: r => r.n, text: num, log: true },
    e: { name: 'Edges', get: r => r.e, text: num, log: true },
    x: {
      name: 'Explicitness',
      get: r => share(r.x * 10) / 10,
      text: v => (v % 1 ? 'over ' : '') + Math.floor(v) + '%',
    },
    k: { name: 'Reasoning', get: r => r.m[S.km]?.[8] || null, text: v => num(v) + ' tokens', log: true },
  };
  const AXES = {
    x: ['explicitness', r => r.x * 100, v => v + '%', 0, 'of nodes mentioned in the text'],
    xs: ['strict explicitness', r => r.xs * 100, v => v + '%', 0, 'of nodes named in the text'],
    w: ['text length', r => r.c, v => num(v), 1, 'characters'],
    n: ['number of nodes', r => r.n, num, 1],
    e: ['number of edges', r => r.e, num, 1],
    d: ['publication date', r => r.d, v => Math.floor(v / 12)],
    k: ['reasoning length', r => r.m[S.model]?.[8] || null, num, 1, 'tokens'],
  };
  const inTable20 = k => ['opus', 'r1', 'glm', 'kimi', 'qwq', 'llama'].includes(MODELS[k]?.key);
  const KM = Math.max(
    0,
    MODELS.findIndex(m => m.key === 'r1'),
  ); // the model whose reasoning length can be filtered at first
  const fresh = () => ({
    q: '',
    cut: '',
    f: new Set(),
    r: {},
    km: KM,
    loop: '',
    rules: [],
    metric: 'F1',
    model: 0,
    axis: 'x',
    allAnswers: false,
    lx: null,
    ly: false,
    sort: ['id', 1],
  }); // lx: null is the usual scale of that axis
  let S = fresh(),
    candidates = ALL,
    rows = ALL,
    versus = '';

  /* ---------- scores ---------- */
  const counts = (r, k) =>
    r.m[k] && (S.cut !== 'own' || (MODELS[k].cutoff != null && r.d >= MODELS[k].cutoff));
  const one = (r, k, metric = S.metric) => (counts(r, k) ? r.m[k][slot[metric]] : null);
  const score = (r, k = S.model, metric = S.metric) => one(r, k, metric);
  /* rules: -2 is any model, -3 is every model */
  const obeys = (r, { m, op, v }) => {
    const ok = x => (op === 'min' ? x >= v : x < v),
      all = (m >= 0 ? [m] : MODELS.map((_, k) => k)).map(k => one(r, k)).filter(x => x != null);
    return all.length > 0 && (m === -2 ? all.some(ok) : all.every(ok));
  };
  const who = k => MODELS[k].name;

  /* ---------- comparing ---------- */
  /* The chart's horizontal axis is a property of the sample (x, w, ...), another model (m.opus) or another judge of the same answers (j.flash) */
  const judged = { F1: 2, precision: 3, recall: 4, vars: 5, links: 6 };
  const parse = code => {
    const [t, k] = String(code ?? '').split('.');
    if (t === 'm') {
      const m = MODELS.findIndex(x => x.key === k);
      return m < 0 ? null : { m };
    }
    if (t === 'j') {
      const j = JUDGES.findIndex(x => x.key === k);
      return j < 1 ? null : { j };
    }
    return null;
  };
  const rejudged = (r, k, j) => r.o.find(x => x[0] === k && x[1] === j);
  const reach = JUDGES.map((_, j) => MODELS.map((_, k) => ALL.filter(r => rejudged(r, k, j)).length));
  // Apply the comparison to the current filters, keeping the full selection available
  // for changing the model or judge and for the all-answers view.
  const shared = (r, k, j) => score(r, k) != null && rejudged(r, k, j)?.[judged[S.metric]] != null;
  const hasShared = (k, j) => !!judged[S.metric] && !!reach[j][k] && candidates.some(r => shared(r, k, j));
  const judgeRows = (list, k, j) => (!j || S.allAnswers ? list : list.filter(r => shared(r, k, j)));
  function selectRows() {
    candidates = ALL.filter(r => pass(r));
    rows = judgeRows(candidates, S.model, parse(S.axis)?.j);
  }
  const canSelectModel = k => {
    const j = parse(S.axis)?.j;
    return !j || k === S.model || hasShared(k, j);
  };
  const sharedToggle = change => {
    const box = h('input', { type: 'checkbox', checked: !S.allAnswers });
    box.onchange = () => {
      S.allAnswers = !box.checked;
      change();
    };
    return h('label', { className: 'shared-toggle' }, box, 'Shared answers only');
  };
  const other = r => {
    const o = parse(S.axis);
    return !o
      ? null
      : o.m != null
        ? one(r, o.m)
        : counts(r, S.model) && judged[S.metric]
          ? (rejudged(r, S.model, o.j)?.[judged[S.metric]] ?? null)
          : null;
  };
  const gap = r => {
    const a = score(r),
      b = other(r);
    return a == null || b == null ? null : a - b;
  };
  const setModel = k => {
    if (!canSelectModel(k)) {
      $('who').value = S.model;
      return;
    }
    if (S.axis === 'm.' + MODELS[k].key) S.axis = 'm.' + MODELS[S.model].key;
    if (S.model !== k) S.allAnswers = false;
    S.model = k;
    update();
  };
  const setAxis = v => {
    const o = parse(v),
      had = parse(S.axis);
    if (
      (v === 'k' && (isNamed() || !inTable20(S.model))) ||
      o?.m === S.model ||
      (o?.j && !hasShared(S.model, o.j))
    ) {
      $('axis').value = S.axis;
      return;
    }
    S.axis = v;
    S.allAnswers = false;
    S.lx = null;
    if (!o) versus = '';
    if (o && !had && S.sort.join() === 'id,1') S.sort = ['gap', -1];
    update();
  };
  const groups = (sel, list) => {
    for (const [name, items] of list) {
      const g = h('optgroup', { label: name });
      options(g, items);
      sel.append(g);
    }
  };
  const said = r =>
    `${r.m === -2 ? 'Any model' : r.m === -3 ? 'Every model' : who(r.m)} ${r.op === 'min' ? 'at least' : 'below'}`;

  /* ---------- filters ---------- */
  const cutoff = () => {
    const m = S.cut.match(/^([sb])(\d+)$/);
    return m && { since: m[1] === 's', at: MODELS[+m[2]].cutoff };
  };
  function pass(r, skip) {
    if (
      S.q &&
      skip !== 'q' &&
      !fold(S.q)
        .split(/\s+/)
        .every(w => r.hay.includes(w))
    )
      return false;
    if (S.cut && skip !== 'cut') {
      const c = cutoff();
      if (c ? r.d >= c.at !== c.since : !MODELS.some((_, k) => counts(r, k))) return false;
    }
    if (S.f.size && skip !== 'f' && !S.f.has(r.p)) return false;
    for (const key in S.r)
      if (skip !== key) {
        const v = RANGES[key].get(r),
          [a, b] = S.r[key];
        if (v == null || v < a || v > b) return false;
      }
    if (S.loop && +S.loop !== r.l) return false;
    if (!S.rules.every(rule => obeys(r, rule))) return false;
    return true;
  }
  const active = () => S.q || S.cut || S.f.size || Object.keys(S.r).length || S.loop || S.rules.length;
  const fold = s => s.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase();
  ALL.forEach(r => {
    r.hay = fold(`${r.id} ${r.t} ${r.a} ${r.au ?? ''} ${r.j} ${r.p} ${r.v}`);
  });

  const box = $('filters'),
    refresh = [];
  let hits = new Set();
  const block = (name, ...kids) => {
    const val = h('span', { className: 'val' }),
      f = h('fieldset', { className: 'f' }, h('legend', {}, name, val), ...kids);
    box.append(f);
    return val;
  };
  const options = (sel, list) => list.forEach(([v, t]) => sel.append(h('option', { value: v }, t)));
  {
    const quick = h('select', { 'aria-label': 'Quick filters' }),
      at = k => MODELS.findIndex(m => m.key === k),
      PRESETS = [
        ['All models F₁ ≥ 0.5', () => ({ rules: [{ m: -3, op: 'min', v: 0.5 }] })],
        ['All models F₁ < 0.3', () => ({ rules: [{ m: -3, op: 'max', v: 0.3 }] })],
        [
          'Opus ≥ 0.6, Llama < 0.3',
          () => ({
            rules: [
              { m: at('opus'), op: 'min', v: 0.6 },
              { m: at('llama'), op: 'max', v: 0.3 },
            ],
          }),
        ],
        ['Since Llama’s cutoff', () => ({ cut: 's' + at('llama') })],
        ['All labeled nodes mentioned', () => ({ r: { x: [100, 100] } })],
        ['Under half in the text', () => ({ r: { x: [0, 49] } })],
        ['Text ≥75K characters', () => ({ r: { w: [75000, Math.max(...ALL.map(r => r.c))] } })],
        ['Graphs over 40 nodes', () => ({ r: { n: [41, Math.max(...ALL.map(r => r.n))] } })],
      ];
    options(quick, [['', 'Add filter'], ...PRESETS.map(([name], i) => [i, name])]);
    // A preset narrows the current experiment. Intersect overlapping ranges.
    function addition({ rules = [], cut, r = {} }) {
      if (rules.length && !['F1', 'named', 'vars', 'links'].includes(S.metric)) return null;
      if (cut && S.cut) {
        r.d = [MODELS[+cut.slice(1)].cutoff, Math.max(...ALL.map(r => r.d))];
        cut = null;
      }
      const next = { ...S, cut: cut || S.cut, r: { ...S.r }, rules: [...S.rules] };
      for (const rule of rules) {
        if (!S.rules.some(x => x.m === rule.m && x.op === rule.op && x.v === rule.v)) next.rules.push(rule);
      }
      for (const [key, [lo, hi]] of Object.entries(r)) {
        const [a, b] = S.r[key] ?? [lo, hi];
        next.r[key] = [Math.max(a, lo), Math.min(b, hi)];
        if (next.r[key][0] > next.r[key][1]) return null;
      }
      const n = rows.filter(
        row =>
          rules.every(rule => obeys(row, rule)) &&
          (!cut || row.d >= MODELS[+cut.slice(1)].cutoff) &&
          Object.entries(r).every(([key, [lo, hi]]) => {
            const v = RANGES[key].get(row);
            return v != null && lo <= v && v <= hi;
          }),
      ).length;
      return { next, n };
    }
    quick.onchange = () => {
      if (quick.value === '') return;
      const result = addition(PRESETS[quick.value][1]());
      quick.value = '';
      if (!result?.n) return;
      S = result.next;
      update();
    };
    block('Quick filters', quick);
    refresh.push(() => {
      quick.value = '';
      PRESETS.forEach(([name, make], i) => {
        const result = addition(make());
        const option = quick.options[i + 1];
        option.disabled = !result?.n;
        option.textContent = result ? `${name} (${result.n})` : name;
      });
    });
    const cut = h('select', { 'aria-label': 'Knowledge cutoff' }),
      known = MODELS.map((m, i) => [m, i])
        .filter(([m]) => m.cutoff)
        .sort((a, b) => a[0].cutoff - b[0].cutoff);
    options(cut, [['', 'Any']]);
    const g1 = h('optgroup', { label: 'Published since the cutoff' }),
      g2 = h('optgroup', { label: 'Published before the cutoff' });
    for (const [m, i] of known) {
      const n = ALL.filter(r => r.d >= m.cutoff).length;
      if (n) options(g1, [['s' + i, `Since ${m.name} (${n})`]]);
      options(g2, [['b' + i, `Before ${m.name} (${ALL.length - n})`]]);
    }
    cut.append(g1, g2);
    options(cut, [['own', 'Since each model’s own']]);
    cut.onchange = () => {
      S.cut = cut.value;
      update();
    };
    const when = block('Knowledge cutoff', cut);
    refresh.push(() => {
      cut.value = S.cut;
      const c = cutoff();
      when.textContent = c ? month(c.at) : '';
    });
  }
  function range(key, extra) {
    const R = RANGES[key],
      N = 26;
    let lo, hi, tot;
    const hist = h('div', { className: 'hist' }, ...Array.from({ length: N }, () => h('i'))),
      a = h('input', { type: 'range', min: 0, max: 200, 'aria-label': R.name + ', from' }),
      b = h('input', { type: 'range', min: 0, max: 200, 'aria-label': R.name + ', to' });
    const value = p =>
        p <= 0
          ? lo
          : p >= 200
            ? hi
            : Math.round(R.log ? lo * (hi / lo) ** (p / 200) : lo + ((hi - lo) * p) / 200),
      place = v =>
        v == null || hi === lo
          ? 0
          : 200 * (R.log ? Math.log(v / lo) / Math.log(hi / lo) : (v - lo) / (hi - lo)),
      bin = v => Math.min(N - 1, Math.floor((place(v) / 200) * N));
    const val = block(R.name, ...(extra ? [extra] : []), hist, h('div', { className: 'dual' }, a, b));
    const scan = () => {
      const vs = ALL.map(R.get).filter(v => v != null && (v > 0 || !R.log));
      lo = Math.min(...vs);
      hi = Math.max(...vs);
      tot = Array(N).fill(0);
      ALL.forEach(r => {
        const v = R.get(r);
        if (v != null) tot[bin(v)]++;
      });
    };
    const input = e => {
      if (+a.value > +b.value) e.target === a ? (a.value = b.value) : (b.value = a.value);
      const v = [value(+a.value), value(+b.value)];
      if (+a.value === 0 && +b.value === 200) delete S.r[key];
      else S.r[key] = v;
      update();
    };
    a.oninput = b.oninput = input;
    refresh.push(() => {
      scan();
      const cur = S.r[key],
        sel = Array(N).fill(0),
        top = Math.max(...tot);
      ALL.forEach(r => {
        const v = R.get(r);
        if (v != null && hits.has(r)) sel[bin(v)]++;
      });
      [...hist.children].forEach((x, i) => {
        x.style.height = (tot[i] / top) * 100 + '%';
        x.style.setProperty('--h', tot[i] ? (sel[i] / tot[i]) * 100 + '%' : 0);
      });
      if ((document.activeElement !== a && document.activeElement !== b) || !cur) {
        a.value = cur ? place(cur[0]) : 0;
        b.value = cur ? place(cur[1]) : 200;
      }
      a.style.zIndex = +a.value > 100 ? 1 : 0;
      const [x, y] = cur ?? [lo, hi],
        tx = R.text(x).split(' '),
        ty = R.text(y);
      val.textContent = key === 'd' || key === 'x' ? `${R.text(x)} to ${ty}` : `${tx[0]}–${ty}`;
      a.setAttribute('aria-valuetext', R.text(x));
      b.setAttribute('aria-valuetext', ty);
    });
  }
  range('d');
  range('x');
  range('w');
  range('n');
  range('e');
  {
    const m = h('select', { 'aria-label': 'Model whose reasoning is measured' });
    options(
      m,
      MODELS.map((x, i) => [i, x.name]).filter(([i]) => inTable20(i)),
    );
    m.style.marginBottom = '8px';
    m.onchange = () => {
      S.km = +m.value;
      delete S.r.k;
      update();
    };
    refresh.push(() => (m.value = S.km));
    range('k', m);
    const traces = m.closest('fieldset');
    refresh.push(() => (traces.hidden = isNamed()));
  }
  {
    const wrap = h('div'),
      add = h('button', { type: 'button', className: 'txt' }, 'Add a rule');
    let shown = '';
    add.onclick = () => {
      S.rules.push({ m: S.model, op: 'min', v: distance(S.metric) ? 30 : 0.5 });
      update();
    };
    block('Model result', wrap, add);
    refresh.push(() => {
      const now = JSON.stringify([S.rules.map(r => [r.m, r.op]), S.rules.length]);
      if (now === shown && wrap.contains(document.activeElement)) return;
      shown = now;
      wrap.replaceChildren(
        ...S.rules.map((rule, i) => {
          const m = h('select', { 'aria-label': 'Model' }),
            op = h('select', { 'aria-label': 'Condition' }),
            v = h('input', {
              type: 'number',
              step: distance(S.metric) ? 5 : 0.05,
              min: 0,
              value: rule.v,
              'aria-label': 'Score',
            }),
            x = h('button', { type: 'button', ariaLabel: 'Remove rule' }, '×');
          options(m, [[-2, 'Any model'], [-3, 'Every model'], ...MODELS.map((y, k) => [k, y.name])]);
          options(op, [
            ['min', 'at least'],
            ['max', 'below'],
          ]);
          m.value = rule.m;
          op.value = rule.op;
          m.onchange = () => {
            rule.m = +m.value;
            update();
          };
          op.onchange = () => {
            rule.op = op.value;
            update();
          };
          v.oninput = () => {
            if (v.value !== '') {
              rule.v = +v.value;
              update();
            }
          };
          x.onclick = () => {
            S.rules.splice(i, 1);
            update();
          };
          return h('div', { className: 'rule' }, m, h('div', {}, op, v), x);
        }),
      );
    });
  }
  {
    const seg = h('div', { className: 'seg' });
    for (const [v, t] of [
      ['', 'Any'],
      ['1', 'Yes'],
      ['0', 'No'],
    ]) {
      const i = h('input', { type: 'radio', name: 'loop', value: v });
      i.onchange = () => {
        S.loop = v;
        update();
      };
      seg.append(h('label', {}, i, t));
      refresh.push(() => (i.checked = S.loop === v));
    }
    block('Has a feedback loop', seg);
  }

  /* ---------- scores ---------- */
  options($('metric'), METRICS);
  $('metric').onchange = e => {
    S.metric = e.target.value;
    S.rules = [];
    if (isNamed()) delete S.r.k;
    if (parse(S.axis)?.j && !judged[S.metric]) setAxis('x');
    else update();
  };
  options(
    $('who'),
    MODELS.map((m, k) => [k, m.name]),
  );
  $('who').onchange = e => {
    setModel(+e.target.value);
  };
  $('random').onclick = () => {
    if (rows.length) go(rows[(Math.random() * rows.length) | 0].id);
  };
  const rivals = [
    ['Another model', MODELS.map(m => ['m.' + m.key, m.name])],
    ['Another judge, same answers', JUDGES.slice(1).map((x, i) => ['j.' + x.key, `${x.name} as judge`])],
  ];
  groups($('axis'), [['The sample', Object.entries(AXES).map(([k, v]) => [k, v[0]])], ...rivals]);
  $('axis').onchange = e => setAxis(e.target.value);
  $('cjudges').onclick = () => {
    const dialog = $('pick-model');
    $('pick-title').textContent = 'Compare judges';
    const choices = [];
    for (const [j, judge] of JUDGES.entries()) {
      if (!j) continue;
      const pairs = MODELS.flatMap(({ name }, k) => {
        if (!reach[j][k]) return [];
        const n = candidates.filter(r => shared(r, k, j)).length;
        if (!n) return [];
        const button = h(
          'button',
          { type: 'button', 'aria-pressed': String(k === S.model && S.axis === 'j.' + judge.key) },
          name,
          h('span', {}, plural(n, 'answer')),
        );
        button.onclick = () => {
          dialog.close();
          S.model = k;
          setAxis('j.' + judge.key);
        };
        return [button];
      });
      if (pairs.length) choices.push(h('h3', {}, `${JUDGES[0].name} vs ${judge.name}`), ...pairs);
    }
    if (!choices.length) choices.push(h('p', {}, 'No shared answers for these filters.'));
    $('model-choices').replaceChildren(...choices);
    dialog.showModal();
  };
  const signed = (v, d) => {
    const t = Math.abs(v).toFixed(d);
    return (v < 0 && +t ? '−' : '') + t;
  };
  /* half the width of a 95% interval, with Student's t in a close approximation; below five samples it would say nothing */
  const spread = (sd, n) => (n < 5 ? 0 : ((1.96 + 2.4 / (n - 1) + 3.4 / (n - 1) ** 2) * sd) / Math.sqrt(n));
  const bars = {},
    calm = matchMedia('(prefers-reduced-motion:reduce)');
  function board() {
    const stat = (list, k) => {
      const v = list.map(r => score(r, k)).filter(x => x != null);
      const m = v.length ? mean(v) : null;
      const sd = v.length && !isNamed() ? Math.sqrt(mean(v.map(x => (x - m) ** 2))) : 0;
      return { k, n: v.length, m, sd };
    };
    const own = S.cut === 'own',
      name = who;
    const st = [...MODELS.keys()]
      .map(k => stat(rows, k))
      .sort((a, b) => (a.m == null) - (b.m == null) || (lower(S.metric) ? a.m - b.m : b.m - a.m));
    const cut = S.cut;
    S.cut = own ? '' : cut;
    const base = Object.fromEntries(st.map(s => [s.k, stat(ALL, s.k).m]));
    S.cut = cut;
    const most = lower(S.metric) ? Infinity : 1,
      high = s => Math.min(most, (s.m ?? 0) + s.sd),
      low = s => Math.max(0, (s.m ?? 0) - s.sd),
      top = Math.max(...st.map(high), ...Object.values(base)) * 1.02;
    const from = new Map([...$('board').children].map(b => [b, b.offsetTop]));
    $('board').classList.toggle('size', !active() || own);
    st.forEach((s, at) => {
      const row = (bars[s.k] ??= (() => {
        const i = h('i'),
          ci = h('span', { className: 'ci' }),
          v = h('b'),
          d = h('span'),
          el = h(
            'button',
            { type: 'button', className: 'row' },
            h('span', { className: 'nm' }, name(s.k)),
            h('span', { className: 'tr' }, i, ci),
            h('span', { className: 'vl' }, v, d),
          );
        el.onclick = () => {
          setModel(s.k);
        };
        return { el, i, ci, v, d };
      })());
      const d = s.m == null || !active() ? null : s.m - base[s.k];
      row.v.textContent = s.m == null ? '' : show(s.m, S.metric);
      row.v.parentElement.classList.toggle('none', s.m == null);
      row.d.textContent =
        s.m == null
          ? own && !MODELS[s.k].cutoff
            ? 'cutoff unknown'
            : 'no samples'
          : d == null
            ? s.n < rows.length
              ? `n\u00a0=\u00a0${s.n}`
              : ''
            : own
              ? `n\u00a0=\u00a0${s.n}`
              : (d < 0 ? '−' : '+') + show(Math.abs(d), S.metric);
      row.i.style.width = ((s.m ?? 0) / top) * 100 + '%';
      row.ci.hidden = !s.sd;
      row.ci.style.left = (low(s) / top) * 100 + '%';
      row.ci.style.width = ((high(s) - low(s)) / top) * 100 + '%';
      row.el.title =
        s.m == null
          ? ''
          : `${name(s.k)}: ${show(s.m, S.metric)}, ${s.sd ? `SD ${show(s.sd, S.metric)}, ` : ''}${plural(s.n, 'sample')}`;
      row.el.disabled = !canSelectModel(s.k);
      if (row.el.disabled) row.el.title = 'No shared answers with this judge';
      row.el.setAttribute('aria-pressed', S.model === s.k);
      row.el.classList.toggle('second', parse(S.axis)?.m === s.k);
      if ($('board').children[at] !== row.el)
        $('board').insertBefore(row.el, $('board').children[at] ?? null);
    });
    if (!calm.matches)
      for (const [b, y] of from)
        if (b.offsetTop !== y)
          b.animate([{ transform: `translateY(${y - b.offsetTop}px)` }, { transform: 'none' }], {
            duration: 320,
            easing: 'cubic-bezier(.2,.8,.2,1)',
          });
    $('boardnote').textContent = !rows.length
      ? ''
      : (lower(S.metric) ? 'Lower is better. ' : '') +
        (st.some(s => s.sd) ? 'Error bars show ±1 SD. ' : '') +
        (active() && !own ? 'Changes are relative to the full dataset. ' : '');
    $('boardnote').append(
      h(
        'a',
        { href: isNamed() ? 'paper.html#named' : 'paper.html#main' },
        isNamed() ? 'Table 4 · Node names given' : 'Table 3 · DeepSeek v3.2',
      ),
    );
  }
  /* ---------- chart ---------- */
  const usual = () => !!AXES[S.axis]?.[3],
    logx = () => (S.axis === 'd' ? false : parse(S.axis) ? S.ly : (S.lx ?? usual()));
  $('logx').onchange = e => {
    S.lx = e.target.checked === usual() ? null : e.target.checked;
    update();
  };
  $('logy').onchange = e => {
    S.ly = e.target.checked;
    update();
  };
  /* two scores share one scale, or the line where they are equal would bend */
  function switches(two) {
    const [x, y] = [$('logx'), $('logy')];
    x.checked = logx();
    y.checked = S.ly;
    x.parentElement.hidden = two || S.axis === 'd';
    x.nextElementSibling.textContent = 'Log x';
    y.nextElementSibling.textContent = two ? 'Log scale' : 'Log y';
  }
  /* Where a value goes between two edges. A log scale has no zero, so zeros get a place of their own before it starts. */
  const scale = (log, zeros, lo, hi, from, to) => {
    if (!log) return v => from + ((to - from) * (v - lo)) / (hi - lo);
    const start = zeros ? from + Math.sign(to - from) * 26 : from;
    return v => (v <= 0 ? from : start + ((to - start) * Math.log(v / lo)) / Math.log(hi / lo));
  };
  const round = v => +v.toPrecision(2),
    least = a => Math.min(...a.filter(v => v > 0));
  const steps = hi => {
    for (let e = 0; ; e++)
      for (const m of e ? [1, 2, 2.5, 5] : [1, 2, 5]) if (hi / (m * 10 ** e) <= 6) return m * 10 ** e;
  };
  const upTo = (hi, step) =>
    Array.from({ length: Math.floor(hi / step + 1e-9) + 1 }, (_, i) => +(i * step).toFixed(6));
  const logTicks = (lo, hi, zeros) => {
    const t = zeros ? [0] : [],
      near = hi / lo < 8 ? [1, 1.5, 2, 3, 4, 5, 6, 8] : [1, 2, 5];
    for (let e = Math.floor(Math.log10(lo)); 10 ** e <= hi; e++)
      for (const m of near)
        if (m * 10 ** e >= lo * 0.97 && m * 10 ** e <= hi * 1.03) t.push(round(m * 10 ** e));
    return t;
  };
  const rank = a => {
    const s = a.map((v, i) => [v, i]).sort((p, q) => p[0] - q[0]),
      o = [];
    for (let i = 0; i < s.length;) {
      let j = i;
      while (j < s.length && s[j][0] === s[i][0]) j++;
      for (let k = i; k < j; k++) o[s[k][1]] = (i + j - 1) / 2;
      i = j;
    }
    return o;
  };
  const corr = (a, b) => {
    if (a.length < 3) return null;
    const ma = mean(a),
      mb = mean(b),
      q = Math.sqrt(a.reduce((s, v) => s + (v - ma) ** 2, 0) * b.reduce((s, v) => s + (v - mb) ** 2, 0));
    return q ? a.reduce((s, v, i) => s + (v - ma) * (b[i] - mb), 0) / q : null;
  };
  /* The line with the least squared distance at a right angle. Both scores are noisy, so a regression of one on the other
     would show each model gaining on the other in hard samples. This line stays the same when the two are swapped. */
  const bestFit = (x, y) => {
    const r = x.length < 30 ? null : corr(x, y);
    if (r == null || r < 0.3) return null;
    const mx = mean(x),
      my = mean(y),
      sq = (a, m) => a.reduce((s, v) => s + (v - m) ** 2, 0),
      xx = sq(x, mx),
      yy = sq(y, my),
      xy = r * Math.sqrt(xx * yy),
      slope = (yy - xx + Math.sqrt((yy - xx) ** 2 + 4 * xy * xy)) / (2 * xy);
    return { slope, start: my - slope * mx, r };
  };
  const caption = (on, text) => {
    const line = c => {
      const s = sv('svg', { width: 26, height: 8, 'aria-hidden': 'true' });
      sv('path', { class: c, d: 'M0 4H26' }, s);
      return s;
    };
    chart.fit.setAttribute('d', '');
    $('plotkey').hidden = !on;
    $('plotkey').replaceChildren(
      ...(on
        ? [
            ...(text
              ? [
                  h(
                    'span',
                    { title: 'Swapping the two gives the same line' },
                    line('trend'),
                    h('span', {}, ...text),
                  ),
                ]
              : []),
            h('span', {}, line('even'), 'Equal scores'),
          ]
        : []),
    );
  };
  /* one score against another, point by point, with the line where they are equal */
  function duel(o) {
    const [W, H] = chart.size(0.83, 520),
      L = 34,
      B = 28,
      T = 8,
      Rr = 12,
      low = lower(S.metric),
      svg = chart.under,
      inn = new Set(rows);
    svg.replaceChildren();
    chart.over.replaceChildren();
    const [a, b] = o.m != null ? [who(S.model), who(o.m)] : [JUDGES[0].name, JUDGES[o.j].name],
      pts = ALL.map(r => ({ r, x: other(r), y: score(r), on: inn.has(r) })).filter(
        p => p.x != null && p.y != null,
      ),
      on = pts.filter(p => p.on);
    switches(true);
    const log = S.ly,
      all = pts.flatMap(p => [p.x, p.y]),
      zeros = all.includes(0),
      top = low ? Math.max(1, ...all) * 1.03 : 1,
      bottom = log ? Math.min(top / 2, least(all) * 0.93) : 0,
      X = scale(log, zeros, bottom, top, L, W - Rr),
      Y = scale(log, zeros, bottom, top, H - B, T);
    for (const v of log ? logTicks(bottom, top, zeros) : upTo(top, low ? steps(top) : 0.2)) {
      sv('line', { class: 'gr', x1: L, x2: W - Rr, y1: Y(v), y2: Y(v) }, svg);
      const t = low || log ? v : v.toFixed(1);
      sv('text', { x: L - 8, y: Y(v) + 4, 'text-anchor': 'end' }, svg, t);
      chart.tick(X(v), H - B + 18, t);
    }
    const says = n => (o.m != null ? `${n} does better` : `${n} scores higher`);
    if (!pts.length) svg.replaceChildren();
    if (on.length)
      for (const [x, y, first] of [
        [L + 10, T + 20, !low],
        [W - Rr - 10, H - B - 14, low],
      ]) {
        const right = x > W / 2,
          t = sv(
            'text',
            { class: 'side', x: right ? x : x + 14, y, 'text-anchor': right ? 'end' : 'start' },
            chart.over,
            says(first ? a : b),
          );
        sv(
          'circle',
          {
            class: first ? 'dot' : 'dot b',
            r: 4.2,
            cx: right ? x - t.getComputedTextLength() - 9 : x + 4,
            cy: y - 4.5,
          },
          chart.over,
        );
      }
    chart.svg.setAttribute('aria-label', `${a} against ${b}, one point per sample`);
    chart.trend.setAttribute('d', pts.length ? `M${X(bottom)} ${Y(bottom)}L${X(top)} ${Y(top)}` : '');
    chart.trend.setAttribute('class', 'even');
    for (const p of pts) p.side = p.y === p.x ? 'tie' : p.y > p.x === low ? 'b' : '';
    chart.place(pts, X, Y);
    /* on a log scale the fit is made in logs, so it is straight there too */
    const used = log ? on.filter(p => p.x > 0 && p.y > 0) : on,
      [ln, exp] = log ? [Math.log, Math.exp] : [v => v, v => v],
      f = bestFit(
        used.map(p => ln(p.x)),
        used.map(p => ln(p.y)),
      ),
      r = f && `r\u00a0=\u00a0${f.r.toFixed(2)}`;
    caption(
      true,
      f &&
        (log
          ? [
              `Best fit: ${a} = ${exp(f.start).toFixed(2)} × (${b})`,
              h('sup', {}, f.slope.toFixed(2)),
              `, ${r}`,
            ]
          : [
              `Best fit: ${a} = ${f.slope.toFixed(2)} × ${b} ${signed(f.start, low ? 1 : 3).startsWith('−') ? '−' : '+'}\u00a0${Math.abs(f.start).toFixed(low ? 1 : 3)}, ${r}`,
            ]),
    );
    if (f) {
      const at = x => exp(f.start + f.slope * ln(x)),
        back = y => exp((ln(y) - f.start) / f.slope),
        from = Math.max(bottom, back(bottom)),
        to = Math.min(top, back(top));
      chart.fit.setAttribute('d', `M${X(from)} ${Y(at(from))}L${X(to)} ${Y(at(to))}`);
    }
    chart.on = on;
    chart.say = p => `${a} ${show(p.y, S.metric)}, ${b} ${show(p.x, S.metric)}`;
    const edge = on.length - used.length,
      zero = edge
        ? ` ${plural(edge, 'sample')} with a score of 0 ${edge === 1 ? 'is' : 'are'} at the edge${f ? ' and not part of the fit' : ''}.`
        : '';
    const tab = $('agree');
    tab.hidden = !(o.j && on.length);
    if (!on.length) {
      caption(false);
      $('plotnote').textContent =
        o.j && !reach[o.j][S.model]
          ? `No ${b} judgments for ${who(S.model)}.`
          : 'No sample here has both scores.';
      return;
    }
    const d = on.map(p => p.y - p.x),
      md = mean(d),
      ci = spread(Math.sqrt(d.reduce((s, v) => s + (v - md) ** 2, 0) / (d.length - 1)), d.length),
      dp = distance(S.metric) ? 1 : 3,
      up = d.filter(v => (low ? v < 0 : v > 0)).length,
      down = d.filter(v => (low ? v > 0 : v < 0)).length;
    if (o.m != null) {
      $('plotnote').textContent =
        `${a} does better on ${plural(up, 'sample')} and ${b} on ${down}${up + down < d.length ? `, with ${d.length - up - down} tied` : ''}. Average difference ${signed(md, dp)}${ci ? ` (95% interval ${signed(md - ci, dp)} to ${signed(md + ci, dp)})` : ''}.${zero}`;
      return;
    }
    const t = Array(16).fill(0);
    for (const p of on) rejudged(p.r, S.model, o.j)[7].forEach((v, i) => (t[i] += v));
    const n = t.reduce((x, y) => x + y),
      row = i => t.slice(i * 4, i * 4 + 4).reduce((x, y) => x + y),
      col = i => t[i] + t[i + 4] + t[i + 8] + t[i + 12],
      po = (t[0] + t[5] + t[10] + t[15]) / n,
      pe = [0, 1, 2, 3].reduce((x, i) => x + row(i) * col(i), 0) / n / n;
    $('plotnote').textContent =
      `Both judged ${plural(on.length, 'answer')} by ${who(S.model)}. Mean difference (${a} − ${b}) = ${signed(md, dp)}.${zero}`;
    $('plotnote').append(' ', h('a', { href: 'paper.html#judges' }, 'Tables 8–10'));
    const L4 = ['Match', 'Partial', 'Reversed', 'No match'];
    tab.replaceChildren(
      h(
        'p',
        {},
        `They gave the same label to ${Math.round(po * 100)}% of ${num(n)} nodes and edges (Cohen’s κ ${((po - pe) / (1 - pe)).toFixed(2)}).`,
      ),
      h(
        'table',
        {},
        h(
          'thead',
          {},
          h('tr', {}, h('td'), h('th', { colSpan: 4, scope: 'colgroup' }, b)),
          h('tr', {}, h('th', { scope: 'col' }, a), ...L4.map(x => h('th', { scope: 'col' }, x))),
        ),
        h(
          'tbody',
          {},
          ...L4.map((x, i) =>
            h(
              'tr',
              {},
              h('th', { scope: 'row' }, x),
              ...L4.map((y, j) => {
                const v = t[i * 4 + j],
                  c = h(
                    'td',
                    {
                      className: i === j ? 'same' : '',
                      title: `${a}: ${x.toLowerCase()}, ${b}: ${y.toLowerCase()}, ${num(v)} times`,
                    },
                    v ? (v / n < 0.001 ? '<0.1%' : ((v / n) * 100).toFixed(1) + '%') : '0',
                  );
                c.style.setProperty('--p', `${Math.round(Math.min(1, Math.sqrt(v / n)) * 62)}%`);
                return c;
              }),
            ),
          ),
        ),
      ),
    );
  }
  function plot() {
    const o = parse(S.axis);
    $('hp').parentElement.classList.toggle('two', o?.m != null);
    if (o) return duel(o);
    $('agree').hidden = true;
    caption(false);
    chart.trend.setAttribute('class', 'trend');
    const [W, H] = chart.size(0.62, 420),
      L = 34,
      [, get, fmt, , unit] = AXES[S.axis],
      log = logx(),
      logy = S.ly,
      B = unit ? 46 : 28,
      T = 8,
      Rr = 12,
      low = lower(S.metric),
      svg = chart.under;
    svg.replaceChildren();
    chart.over.replaceChildren();
    chart.svg.setAttribute('aria-label', `${who(S.model)}: score against ${AXES[S.axis][0]}`);
    const inn = new Set(rows);
    const pts = ALL.map(r => ({ r, x: get(r), y: score(r), on: inn.has(r) })).filter(
        p => p.x != null && p.y != null,
      ),
      xs = pts.map(p => p.x),
      ys = pts.map(p => p.y),
      part = S.axis === 'x' || S.axis === 'xs';
    switches(false);
    let lo = log ? least(xs) : S.axis === 'd' ? Math.min(...xs) : 0,
      hi = part ? 100 : Math.max(...xs) * (log || S.axis === 'd' ? 1 : 1.02);
    if (lo === hi) hi = lo + 1;
    const ymax = low ? Math.max(...pts.map(p => p.y)) * 1.03 : 1,
      ymin = logy ? Math.min(ymax / 2, least(ys) * 0.93) : 0,
      X = scale(log, xs.includes(0), lo, hi, L + 6, W - Rr - 6),
      Y = scale(logy, ys.includes(0), ymin, ymax, H - B, T);
    for (const v of logy ? logTicks(ymin, ymax, ys.includes(0)) : upTo(ymax, low ? steps(ymax) : 0.2)) {
      sv('line', { class: 'gr', x1: L, x2: W - Rr, y1: Y(v), y2: Y(v) }, svg);
      sv('text', { x: L - 8, y: Y(v) + 4, 'text-anchor': 'end' }, svg, low || logy ? v : v.toFixed(1));
    }
    let ticks = [];
    if (log) ticks = logTicks(lo, hi, xs.includes(0));
    else if (S.axis === 'd') {
      for (let y = Math.ceil(lo / 12); y * 12 <= hi; y += 2) ticks.push(y * 12);
    } else ticks = part ? [0, 20, 40, 60, 80, 100] : upTo(hi, steps(hi));
    for (const t of ticks) chart.tick(X(t && Math.max(lo, Math.min(hi, t))), H - B + 18, fmt(t));
    if (unit) sv('text', { x: W - Rr, y: H - 4, 'text-anchor': 'end' }, svg, unit);
    chart.place(pts, X, Y);
    const on = pts.filter(p => p.on),
      sorted = [...on].sort((a, b) => a.x - b.x),
      G = Math.min(8, Math.floor(on.length / 8));
    let line = 0;
    /* about equal groups from left to right, but samples with the same value are never split up */
    if (G >= 3) {
      const size = on.length / G,
        d = [[]];
      sorted.forEach((p, i) => {
        if (d.at(-1).length >= size - 0.5 && p.x !== sorted[i - 1].x) d.push([]);
        d.at(-1).push(p);
      });
      if (d.length > 1 && d.at(-1).length < size / 2) d.splice(-2, 2, [...d.at(-2), ...d.at(-1)]);
      if (d.length > 1) {
        line = d.length;
        chart.trend.setAttribute(
          'd',
          'M' +
            d
              .map(g => [mean(g.map(p => p.px)), Y(mean(g.map(p => p.y)))].map(v => v.toFixed(1)).join(' '))
              .join('L'),
        );
      }
    }
    if (!line) chart.trend.setAttribute('d', '');
    const transform = S.axis === 'k' ? a => a : rank;
    const rho = corr(transform(on.map(p => p.x)), transform(on.map(p => p.y)));
    $('plotnote').textContent = !rows.length
      ? ''
      : !on.length
        ? `No sample here has ${S.axis === 'k' ? 'both a score and a reasoning trace' : 'a score'} for ${who(S.model)}.`
        : `${who(S.model)}, ${plural(on.length, 'sample')}.` +
          (rho == null
            ? ''
            : S.axis === 'k'
              ? ` Pearson r = ${signed(rho, 3)}.`
              : ` Rank correlation ${signed(rho, 2)}.`) +
          (line ? ' Line shows binned means.' : '');
    chart.on = on;
    chart.say = p =>
      `${show(p.y, S.metric)} at ${fmt(S.axis === 'x' || S.axis === 'xs' ? +p.x.toFixed(2) : Math.round(p.x))}${unit && !unit.startsWith('of') ? ' ' + unit : ''}`;
  }
  const chart = (() => {
    const svg = sv('svg', { role: 'img' }),
      under = sv('g', {}, svg),
      dim = sv('g', {}, svg),
      pts = sv('g', {}, svg),
      trend = sv('path', { class: 'trend' }, svg),
      fit = sv('path', { class: 'trend' }, svg),
      over = sv('g', {}, svg),
      tip = h('div', { className: 'tip', hidden: true }),
      dots = new Map(ALL.map(r => [r, sv('circle', { r: 4.2, class: 'gone' }, pts)]));
    $('plot').append(svg, tip);
    let near,
      wide = 600,
      edge = 0;
    new ResizeObserver(() => {
      const w = $('plot').clientWidth;
      if (w && w !== wide) plot();
    }).observe($('plot'));
    const leave = () => {
        tip.hidden = true;
        near?.c.classList.remove('near');
        near = null;
        svg.style.cursor = '';
      },
      me = {
        svg,
        under,
        over,
        dots,
        trend,
        fit,
        on: [],
        leave,
        size(ratio, most) {
          wide = $('plot').clientWidth || wide;
          edge = -Infinity;
          const high = Math.round(Math.min(most, Math.max(230, wide * ratio)));
          svg.setAttribute('viewBox', `0 0 ${wide} ${high}`);
          return [wide, high];
        },
        /* a label under the axis: kept inside the chart, left out when it would touch the one before */
        tick(x, y, t) {
          const w = (String(t).length * 7.2) / 2,
            at = Math.min(x, wide - w);
          if (at - w < edge + 8) return;
          edge = at + w;
          sv('text', { x: at, y, 'text-anchor': 'middle' }, under, t);
        },
        place(list, X, Y) {
          const seen = new Set();
          pts.setAttribute('class', list.filter(p => p.on).length < 60 ? 'few' : '');
          for (const p of list) {
            p.px = X(p.x);
            p.py = Y(p.y);
            p.c = dots.get(p.r);
            seen.add(p.r);
            p.c.style.transform = `translate(${p.px.toFixed(1)}px,${p.py.toFixed(1)}px)`;
            p.c.setAttribute('class', p.on ? (p.side ?? '') : 'off');
            const layer = p.on ? pts : dim;
            if (p.c.parentNode !== layer) layer.append(p.c);
          }
          for (const [r, c] of dots) if (!seen.has(r)) c.setAttribute('class', 'gone');
        },
      };
    svg.onpointermove = e => {
      const b = svg.getBoundingClientRect(),
        k = wide / b.width,
        x = (e.clientX - b.left) * k,
        y = (e.clientY - b.top) * k;
      let best = null,
        d = 20 * Math.max(1, k);
      for (const p of me.on) {
        const q = Math.hypot(p.px - x, p.py - y);
        if (q < d) {
          d = q;
          best = p;
        }
      }
      if (best !== near) {
        near?.c.classList.remove('near');
        near = best;
        near?.c.classList.add('near');
        if (near) tip.replaceChildren(h('b', {}, near.r.t), me.say(near));
      }
      tip.hidden = !near;
      svg.style.cursor = near ? 'pointer' : '';
      if (near) {
        tip.style.maxWidth = '290px';
        const w = tip.offsetWidth,
          px = near.px / k,
          ty = near.py / k - tip.offsetHeight - 12;
        tip.style.left = Math.max(0, Math.min(b.width - w, px - w / 2)) + 'px';
        tip.style.top = (ty < 0 ? near.py / k + 14 : ty) + 'px';
      }
    };
    svg.onpointerleave = leave;
    svg.onclick = e => {
      svg.onpointermove(e);
      if (near) go(near.r.id);
    };
    return me;
  })();

  /* ---------- list ---------- */
  const COLS = [
    ['id', '#', r => r.id, 'r'],
    ['t', 'Article', r => r.t],
    ['f', 'Source', r => r.p],
    ['d', 'Published', r => r.d],
    ['w', 'Chars', r => r.c, 'r'],
    ['n', 'Nodes', r => r.n, 'r'],
    ['e', 'Edges', r => r.e, 'r'],
    ['x', 'Explicitness', r => r.x, 'r'],
    ['s', 'Score', r => score(r), 'r'],
    ['o', 'Score', r => other(r), 'r'],
    [
      'gap',
      'Difference',
      r => {
        const g = gap(r);
        return g == null ? null : Math.abs(g);
      },
      'r',
    ],
    [
      'spread',
      'Each model',
      r => {
        const a = MODELS.map((_, k) => one(r, k)).filter(v => v != null);
        return a.length ? Math.max(...a) - Math.min(...a) : 0;
      },
      'r',
    ],
  ];
  const shade = v =>
    `color-mix(in oklab,var(--hit) ${Math.round(4 + 96 * Math.max(0, Math.min(1, lower(S.metric) ? 1 - v / (S.metric === 'normshd' ? 0.4 : 120) : v / 0.85)))}%,var(--soft))`;
  const order = (selection = rows) => {
    const c = COLS.find(c => c[0] === S.sort[0]) ?? COLS[0];
    return [...selection].sort((a, b) => {
      const x = c[2](a),
        y = c[2](b);
      return x == null || y == null
        ? (x == null) - (y == null) || a.id - b.id
        : (x < y ? -1 : x > y ? 1 : a.id - b.id) * S.sort[1];
    });
  };
  const shortNames = {
    opus: 'Opus',
    gpt: 'GPT',
    gempro: 'Pro',
    glm: 'GLM',
    kimi: 'Kimi',
    flash: 'Flash',
    r1: 'R1',
    qwq: 'QwQ',
    qwen: 'Qwen',
    llama: 'Llama',
  };
  const cells = new Map();
  let later,
    head,
    left,
    back = null; // left: the view and the place in it before a sample was opened. back: the place to return to
  function list() {
    head ??= (() => {
      $('list').style.setProperty('--models', MODELS.length);
      const sorts = {},
        top = h(
          'tr',
          {},
          ...COLS.map(([k, name, , cls]) => {
            const b = h('button', { type: 'button' }, h('span'), h('span', { className: 'dir' })),
              th = h('th', { scope: 'col', className: `c-${k} ${cls ?? ''}` }, b);
            if (k === 'gap') {
              b.title = 'First score minus second score. Sort by absolute difference.';
              b.setAttribute('aria-label', 'Signed difference, sort by absolute difference');
            }
            if (k === 'spread') {
              b.title = 'Sort by score range';
              th.append(
                h(
                  'div',
                  { className: 'strip-labels' },
                  ...MODELS.map(({ name, key }) => h('span', { title: name }, shortNames[key] ?? name)),
                ),
              );
            }
            b.onclick = () => {
              S.sort =
                S.sort[0] === k
                  ? [k, -S.sort[1]]
                  : [k, ['s', 'o', 'gap', 'spread', 'd'].includes(k) ? -1 : 1];
              update();
            };
            sorts[k] = [th, b.firstChild, b.lastChild, name];
            if (k === 'gap') b.append(h('small', {}, 'Sort by |Δ|'));
            if (k === 's' || k === 'o') b.append(h('small', { className: 'metric-caption' }));
            return th;
          }),
        );
      $('list').tHead.append(top);
      const q = $('search-article');
      q.oninput = () => {
        S.q = q.value.trim();
        update();
      };
      const sources = ['', ...new Set(ALL.map(r => r.p).sort())].map(src => {
        const b = h('button', { type: 'button', value: src }, src || 'All', h('span'));
        b.onclick = () => {
          S.f = new Set(src ? [src] : []);
          update();
        };
        $('sources').append(b);
        return b;
      });
      // Reuse the chart's model selection while reading the list.
      const dialog = $('pick-model');
      const choose = second => {
        $('pick-title').textContent = second ? 'Compare with' : 'Choose a model';
        const choices = MODELS.flatMap(({ key, name }, k) => {
          if (second && k === S.model) return [];
          const judge = second ? null : parse(S.axis)?.j;
          const v = judge
            ? candidates.filter(r => shared(r, k, judge))
            : rows.map(r => score(r, k)).filter(x => x != null);
          const current = second ? parse(S.axis)?.m === k : S.model === k;
          const button = h(
            'button',
            { type: 'button', 'aria-pressed': String(current) },
            name,
            h(
              'span',
              {},
              judge
                ? v.length
                  ? plural(v.length, 'shared answer')
                  : 'No shared answers'
                : v.length
                  ? 'Mean ' + show(mean(v), S.metric)
                  : 'No scores',
            ),
          );
          button.disabled = !second && !canSelectModel(k);
          button.onclick = () => {
            dialog.close();
            if (second) setAxis('m.' + key);
            else setModel(k);
          };
          return [button];
        });
        if (second) {
          const stop = h('button', { type: 'button' }, 'Stop comparing');
          stop.onclick = () => {
            dialog.close();
            setAxis('x');
          };
          choices.push(stop);
        }
        $('model-choices').replaceChildren(...choices);
        dialog.showModal();
        dialog.querySelector('[aria-pressed=true]')?.focus();
      };
      $('first-model').onclick = () => choose(false);
      $('cmodels').onclick = $('second-model').onclick = () => choose(true);
      const by = $('sort');
      const SORTS = [
        ['id', 1, 'Sample number'],
        ['s', -1, 'Highest score'],
        ['s', 1, 'Lowest score'],
        ['gap', -1, 'Largest absolute difference'],
        ['gap', 1, 'Smallest absolute difference'],
        ['spread', -1, 'Models furthest apart'],
        ['t', 1, 'Title, A to Z'],
        ['d', -1, 'Newest'],
        ['d', 1, 'Oldest'],
        ['w', -1, 'Longest text'],
        ['w', 1, 'Shortest text'],
        ['n', -1, 'Most nodes'],
        ['n', 1, 'Fewest nodes'],
        ['x', -1, 'Highest explicitness'],
        ['x', 1, 'Lowest explicitness'],
      ];
      options(by, [['', 'Column header'], ...SORTS.map(([k, d, t]) => [`${k}.${d}`, t])]);
      by.options[0].hidden = true;
      by.onchange = () => {
        const [k, d] = by.value.split('.');
        S.sort = [k, +d];
        update();
      };
      return { sorts, q, sources, by };
    })();
    const o = parse(S.axis);
    $('list').classList.toggle('vs', !!o);
    for (const x of head.by.options) {
      if (x.value.startsWith('gap')) x.hidden = !o;
      if (x.value.startsWith('s.'))
        x.textContent = (x.value === 's.1' ? 'Lowest ' : 'Highest ') + metricName();
    }
    for (const [k, [th, label, dir, name]] of Object.entries(head.sorts)) {
      if (o?.j && 'so'.includes(k)) label.textContent = JUDGES[k === 's' ? 0 : o.j].name;
      else if (o && 'so'.includes(k)) label.textContent = who(k === 's' ? S.model : o.m);
      else label.textContent = k === 's' ? metricName() : name;
      const caption = th.querySelector('.metric-caption');
      if (caption) {
        caption.hidden = !o;
        caption.textContent = metricName();
      }
      dir.textContent = S.sort[0] === k ? (S.sort[1] > 0 ? ' ↑' : ' ↓') : '';
      if (S.sort[0] === k) th.setAttribute('aria-sort', S.sort[1] > 0 ? 'ascending' : 'descending');
      else th.removeAttribute('aria-sort');
    }
    if (document.activeElement !== head.q) head.q.value = S.q;
    const eligible = judgeRows(
      ALL.filter(r => pass(r, 'f')),
      S.model,
      o?.j,
    );
    for (const b of head.sources) {
      const n = b.value ? eligible.filter(r => r.p === b.value).length : eligible.length;
      b.lastChild.textContent = ' ' + n;
      const all = !S.f.size || S.f.size === head.sources.length - 1;
      b.setAttribute('aria-pressed', all ? !b.value : S.f.has(b.value));
    }
    $('first-model').textContent = who(S.model);
    $('first-model').setAttribute('aria-label', 'Change model, currently ' + who(S.model));
    $('second-model').hidden = $('against').hidden = o?.m == null;
    if (o?.m != null) $('second-model').textContent = who(o.m);
    head.by.value = S.sort.join('.');
    if (head.by.selectedIndex < 0) head.by.value = '';
    const body = $('list').tBodies[0];
    $('nothing').textContent =
      o?.j && candidates.length && !S.allAnswers
        ? 'No shared answers for these filters.'
        : 'No samples match.';
    $('nothing').hidden = rows.length > 0;
    const stamp = [S.metric, S.model, S.cut === 'own', o ? S.axis : ''].join();
    clearTimeout(later);
    const suffix = pack();
    const full = order(),
      make = r => {
        const c =
          cells.get(r) ??
          (() => {
            const td = (k, cls, ...kids) => h('td', { className: `c-${k} ${cls}` }, ...kids),
              strip = h('span', { className: 'strip' }, ...MODELS.map(() => h('i'))),
              a = h('a', { href: '#s=' + r.id }, r.t),
              mine = td('s', 'r'),
              theirs = td('o', 'r'),
              diff = td('gap', 'r');
            const tr = h(
              'tr',
              {},
              td('id', 'r', r.id),
              td('t', 'ti', a, h('span', {}, `${r.a}, ${r.j}`)),
              td('f', '', r.p),
              td('d', '', month(r.d)),
              td('w', 'r', num(r.c)),
              td('n', 'r', r.n),
              td('e', 'r', r.e),
              td('x', 'r', +(r.x * 100).toFixed(2) + '%'),
              mine,
              theirs,
              diff,
              td('spread', 'r', strip),
            );
            tr.onclick = e => {
              if (!e.target.closest('a')) go(r.id);
            };
            const c = { tr, a, mine, theirs, diff, strip };
            cells.set(r, c);
            return c;
          })();
        c.a.href =
          '#s=' +
          r.id +
          '&m=' +
          MODELS[S.model].key +
          (o ? '&vs=' + S.axis : '') +
          (suffix ? '&' + suffix : '');
        if (c.stamp !== stamp) {
          c.stamp = stamp;
          const put = (el, v) => {
            el.textContent = v == null ? '' : show(v, S.metric);
          };
          put(c.mine, score(r));
          put(c.theirs, o ? other(r) : null);
          const g = o ? gap(r) : null;
          c.diff.textContent =
            g == null ? '' : (g > 0 ? '+' : g < 0 ? '−' : '') + show(Math.abs(g), S.metric);
          MODELS.forEach((m, k) => {
            const v = one(r, k),
              i = c.strip.children[k];
            i.title = `${m.name}: ${v == null ? 'no answer' : show(v, S.metric)}`;
            i.setAttribute('role', 'img');
            i.setAttribute('aria-label', i.title);
            i.style.background = v == null ? 'none' : shade(v);
          });
        }
        return c.tr;
      };
    const first = back == null ? 30 : full.length;
    body.replaceChildren(...full.slice(0, first).map(make));
    if (full.length > first) later = setTimeout(() => body.append(...full.slice(first).map(make)), 140);
    if (back != null) {
      scrollTo(0, back);
      back = null;
    }
  }

  /* ---------- address bar ---------- */
  function pack(sample, model) {
    const p = new URLSearchParams();
    if (sample) {
      p.set('s', sample);
      if (model) p.set('m', model);
      if (parse(versus)) {
        p.set('vs', versus);
        if (only) p.set('only', '1');
      }
      if (tab !== 'text') p.set('tab', tab);
    }
    if (S.q) p.set('q', S.q);
    if (S.cut) p.set('cut', S.cut === 'own' ? 'own' : S.cut[0] + '.' + MODELS[S.cut.slice(1)].key);
    if (S.f.size) p.set('source', [...S.f].join('~'));
    for (const k in S.r) p.set(k === 'w' ? 'rc' : 'r' + k, S.r[k].join('-'));
    if (S.r.k) p.set('km', MODELS[S.km].key);
    if (S.loop) p.set('loop', S.loop);
    const nm = k => (k < 0 ? ['any', 'every'][-k - 2] : MODELS[k].key);
    if (S.rules.length)
      p.set(
        'rule',
        S.rules
          .map(r => [nm(r.m), r.op, r.v].join('.'))
          .join('~')
          .replace(/\.(\d*\.?\d*)(?=~|$)/g, '.$1'),
      );
    if (S.metric !== 'F1') p.set('metric', S.metric);
    if (S.axis !== 'x') p.set('axis', S.axis);
    if (S.allAnswers && (parse(S.axis)?.j || (sample && parse(versus)?.j))) p.set('all', '1');
    {
      const x = logx(),
        y = S.ly;
      if (y || x !== usual()) p.set('log', (x ? 'x' : '') + (y ? 'y' : '') || 'none');
    }
    if (S.sort.join() !== 'id,1') p.set('sort', S.sort.join('.'));
    /* the first model is the one with the best F1, which can change, so a view names its model */
    if (S.model || [...p.keys()].some(k => !['s', 'm', 'vs'].includes(k)))
      p.set('model', MODELS[S.model].key);
    return p.toString();
  }
  const link = (id, m) => '#' + pack(id, m);
  function syncNavigation(view) {
    const nav = document.querySelector('.top .pages');
    const suffix = view ? '?view=' + view : '';
    nav.querySelector('a:not([aria-current])').href = 'paper.html' + (view ? '#' + suffix : '');
    const browse = pack();
    nav.querySelector('[aria-current]').href = 'explore.html' + (browse ? '#' + browse : '');
    for (const a of document.querySelectorAll('main a[href^="paper.html#"]')) {
      a.href = 'paper.html' + a.hash.split('?view=')[0] + suffix;
    }
  }
  function unpack() {
    const p = new URLSearchParams(location.hash.slice(1)),
      key = k => MODELS.findIndex(m => m.key === k);
    S = fresh();
    S.q = p.get('q') ?? '';
    const c = p.get('cut');
    if (c === 'own') S.cut = c;
    else if (/^[sb]\./.test(c) && MODELS[key(c.slice(2))]?.cutoff) S.cut = c[0] + key(c.slice(2));
    if (p.get('source')) S.f = new Set(p.get('source').split('~'));
    for (const k in RANGES) {
      const v = p
        .get(k === 'w' ? 'rc' : 'r' + k)
        ?.split('-')
        .map(Number);
      if (v?.length === 2 && v.every(isFinite)) S.r[k] = v;
    }
    if (inTable20(key(p.get('km')))) S.km = key(p.get('km'));
    S.loop = ['0', '1'].includes(p.get('loop')) ? p.get('loop') : '';
    if (METRICS.some(m => m[0] === p.get('metric'))) S.metric = p.get('metric');
    S.model = Math.max(0, key(p.get('model')));
    {
      const a = p.get('axis'),
        o = parse(a);
      if (
        Object.hasOwn(AXES, a) ||
        (o && o.m !== S.model && (!o.j || (judged[S.metric] && reach[o.j][S.model])))
      )
        S.axis = a;
    }
    {
      const l = p.get('log');
      if (l) {
        S.ly = l.includes('y');
        if (!parse(S.axis) && l.includes('x') !== usual()) S.lx = !usual();
      }
    }
    const s = p.get('sort')?.split('.');
    if (s?.length === 2) S.sort = [s[0], +s[1] < 0 ? -1 : 1];
    for (const t of p.get('rule')?.split('~') ?? []) {
      const [m, op, ...v] = t.split('.'),
        k = { any: -2, every: -3 }[m] ?? key(m);
      if (k !== -1 && ['min', 'max'].includes(op) && isFinite(v.join('.')))
        S.rules.push({ m: k, op, v: +v.join('.') });
    }
    const vs = parse(p.get('vs'));
    versus = vs && (!vs.j || judged[S.metric]) ? p.get('vs') : '';
    const selectedTab = p.get('tab');
    tab = p.has('s') && ['nodes', 'links', 'think', 'answer'].includes(selectedTab) ? selectedTab : 'text';
    only = !!versus && p.get('only') === '1';
    S.allAnswers = p.get('all') === '1' && !!(parse(S.axis)?.j || parse(versus)?.j);
    if (isNamed()) delete S.r.k;
    if (S.axis === 'k' && (isNamed() || !inTable20(S.model))) S.axis = 'x';
    return [+p.get('s') || null, p.get('m')];
  }
  const go = (id, m) => {
    clearTimeout(saver);
    if (!cur) history.replaceState(null, '', '#' + pack());
    location.hash = pack(id, m ?? MODELS[S.model].key);
  };
  function chips() {
    const list = [],
      add = (text, off) => list.push([text, off]),
      cutName = () => {
        const c = cutoff();
        return c ? `Published ${c.since ? 'since' : 'before'} ${month(c.at)}` : 'Since each model’s cutoff';
      };
    if (S.q) add(`“${S.q}”`, () => (S.q = ''));
    if (S.cut) add(cutName(), () => (S.cut = ''));
    for (const f of S.f) add(f, () => S.f.delete(f));
    for (const k in S.r) {
      const [a, b] = S.r[k].map(RANGES[k].text),
        name = k === 'k' ? `${MODELS[S.km].name} reasoning` : RANGES[k].name;
      add(
        a === b ? `${name}: ${a}` : `${name}: ${a.split('dx'.includes(k) ? '\n' : ' ')[0]} to ${b}`,
        () => delete S.r[k],
      );
    }
    if (S.loop) add(S.loop === '1' ? 'Has a feedback loop' : 'No feedback loop', () => (S.loop = ''));
    S.rules.forEach((r, i) => add(`${said(r)} ${r.v}`, () => S.rules.splice(i, 1)));
    if (parse(S.axis))
      add(`Compared with ${$('axis').selectedOptions[0].textContent}`, () => {
        S.axis = 'x';
        S.allAnswers = false;
        versus = '';
      });
    $('chips').hidden = !list.length;
    $('chips').replaceChildren(
      ...list.map(([t, off]) => {
        const b = h('button', { type: 'button', ariaLabel: `Remove: ${t}` }, t, h('span', {}, '×'));
        b.onclick = () => {
          off();
          update();
        };
        return b;
      }),
    );
    if (parse(S.axis)?.j) $('chips').append(sharedToggle(() => update()));
  }
  let frame, saver;
  function update(save = true) {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => {
      if (S.axis === 'k' && (isNamed() || !inTable20(S.model))) {
        S.axis = 'x';
        S.lx = null;
      }
      const trace = $('axis').querySelector('[value="k"]');
      trace.disabled = isNamed() || !inTable20(S.model);
      trace.textContent = AXES.k[0] + (trace.disabled ? ' (unavailable)' : '');
      $('cjudges').disabled = !judged[S.metric];
      $('cjudges').title = judged[S.metric] ? '' : 'No judge comparisons for this metric';
      selectRows();
      hits = new Set(rows);
      chart.leave();
      const o = parse(S.axis);
      if (o) versus = S.axis;
      else {
        versus = '';
        if (['o', 'gap'].includes(S.sort[0])) S.sort = ['id', 1];
      }
      for (const x of $('who').options) x.disabled = !canSelectModel(+x.value);
      for (const x of $('axis').options) {
        const rival = parse(x.value);
        if (rival?.m != null) x.disabled = rival.m === S.model;
        if (rival?.j) x.disabled = !hasShared(S.model, rival.j);
      }
      refresh.forEach(f => f());
      $('metric').value = S.metric;
      $('axis').value = S.axis;
      $('who').value = S.model;
      $('count').textContent =
        active() || rows.length !== ALL.length
          ? `${num(rows.length)} of ${ALL.length} samples`
          : `${ALL.length} samples`;
      $('random').disabled = !rows.length;
      $('reset').hidden = !active();
      chips();
      board();
      plot();
      list();
      syncNavigation(pack());
      if (save) {
        clearTimeout(saver);
        saver = setTimeout(() => history.replaceState(null, '', '#' + pack()), 120);
      }
    });
  }
  $('reset').onclick = () => {
    const { metric, model, axis, allAnswers, lx, ly, sort } = S;
    S = { ...fresh(), metric, model, axis, allAnswers, lx, ly, sort };
    document.activeElement.blur();
    update();
  };
  const flash = (b, t) => {
    const o = b.textContent;
    b.textContent = t;
    setTimeout(() => (b.textContent = o), 1800);
  };
  $('copy').onclick = async e => {
    const at = location.href.split('#')[0] + '#' + pack();
    try {
      await navigator.clipboard.writeText(at);
      flash(e.target, 'Copied');
    } catch {
      prompt('Link to this view', at);
    }
  };
  $('csv').onclick = () => {
    const label = METRICS.find(m => m[0] === S.metric)[1],
      primary = isNamed() ? 'Table 4' : JUDGES[0].name,
      q = v => (/[",\n]/.test(v) ? `"${String(v).replace(/"/g, '""')}"` : v),
      head = [
        'id',
        'title',
        'authors',
        'journal',
        'source',
        'published',
        'input_characters',
        'nodes',
        'edges',
        'explicitness_inclusive',
        'mentioned_labels',
        'total_labels',
        'explicitness_strict',
        'feedback_loop',
        ...MODELS.map(m => `${m.name}: ${label} (${primary})`),
        ...(parse(S.axis)?.j ? [`${who(S.model)}: ${label}, ${JUDGES[parse(S.axis).j].name} as judge`] : []),
      ];
    const body = order().map(r => [
      r.id,
      r.t,
      r.a,
      r.j,
      r.p,
      `${Math.floor(r.d / 12)}-${String((r.d % 12) + 1).padStart(2, '0')}`,
      r.c,
      r.n,
      r.e,
      r.x,
      ...r.coverage,
      r.xs,
      r.l,
      ...MODELS.map((_, k) => one(r, k) ?? ''),
      ...(parse(S.axis)?.j ? [other(r) ?? ''] : []),
    ]);
    const a = h('a', {
      href: URL.createObjectURL(
        new Blob([[head, ...body].map(l => l.map(q).join(',')).join('\n') + '\n'], { type: 'text/csv' }),
      ),
      download: 'recite-samples.csv',
    });
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  $('openfilters').onclick = e => {
    const o = $('filters').classList.toggle('open');
    e.target.setAttribute('aria-expanded', o);
    e.target.textContent = o ? 'Hide filters' : 'Filters';
  };

  /* ---------- one sample ---------- */
  const { icon, key, theirs } = RECITE;
  const byId = new Map(ALL.map((r, i) => [r.id, i]));
  let cur = null,
    tab = 'text',
    only = false,
    asked = 0;
  async function sample(id, mk) {
    const mine = ++asked,
      moved = cur?.id !== id,
      had = document.activeElement?.closest?.('.crumb a')?.rel;
    const el = $('sample'),
      r = ALL.find(x => x.id === id);
    if (!r) {
      location.hash = '';
      return;
    }
    $('browse').hidden = true;
    el.hidden = false;
    document.title = `${r.t} | ReCITE`;
    if (cur?.id !== id) {
      el.replaceChildren(h('p', { className: 'empty' }, 'Loading'));
      scrollTo(0, 0);
    }
    let D;
    try {
      D = await RECITE.getSample(id);
    } catch {
      if (mine === asked)
        el.replaceChildren(
          h(
            'p',
            { className: 'empty' },
            'This sample could not be loaded. Check your connection and reload the page.',
          ),
        );
      return;
    }
    if (mine !== asked) return;
    const named = isNamed();
    const source = h('a', {}, r.p);
    const WORDS = named
      ? { ...RECITE.WORDS, e: 'Given node', n: 'Outside the authors’ diagram' }
      : RECITE.WORDS;
    if (named) {
      D = RECITE.namedSample(D);
      if (tab === 'think') tab = 'text';
    }
    const value = k => r.m[k]?.[slot[S.metric]];
    const best =
      [...MODELS.keys()]
        .filter(k => value(k) != null)
        .sort((a, b) => (value(a) - value(b)) * (lower(S.metric) ? 1 : -1))[0] ?? 0;
    const mi = Math.max(0, mk ? MODELS.findIndex(m => m.key === mk) : best);
    if (cur?.id === id && cur.view === pack() && cur.vs === versus) {
      cur.model(mi);
      return;
    }
    let seq = [],
      at = -1;
    const sampleNav = h('nav', { ariaLabel: 'Samples' });
    const back = h('a', {}, 'Back to results');
    const toggle = sharedToggle(() => {
      selectRows();
      updateSequence();
      saveView();
    });
    function updateSequence() {
      const j = parse(versus)?.j;
      const selection = j ? judgeRows(candidates, m.mi, j) : rows;
      seq = order(selection).map(x => x.id);
      at = seq.indexOf(id);
      toggle.hidden = !j;
      toggle.firstChild.checked = !S.allAnswers;
      const jumpTo = h('select', { 'aria-label': 'Jump to a sample' });
      if (at < 0) jumpTo.append(h('option', { value: id, disabled: true }, r.t));
      options(
        jumpTo,
        seq.map((x, i) => [x, `${i + 1}. ${ALL[byId.get(x)].t}`]),
      );
      jumpTo.value = id;
      jumpTo.onchange = () => go(+jumpTo.value, MODELS[m.mi].key);
      const side = d =>
        at >= 0 && seq[at + d] ? [h('a', { rel: d < 0 ? 'prev' : 'next' }, d < 0 ? 'Previous' : 'Next')] : [];
      sampleNav.replaceChildren(
        ...side(-1),
        h('label', { className: 'jump' }, at >= 0 ? `${at + 1} of ${seq.length}` : 'Jump to', jumpTo),
        ...side(1),
      );
      m.view = pack();
      back.href = '#' + m.view;
      const sourceLink = new URLSearchParams(m.view);
      sourceLink.set('source', r.p);
      source.href = '#' + sourceLink;
    }
    function saveView(replace = true) {
      const model = MODELS[m.mi].key;
      const view = pack(id, model);
      if (replace) history.replaceState(null, '', '#' + view);
      syncNavigation(view);
      for (const a of sampleNav.querySelectorAll('a[rel]'))
        a.href = link(seq[at + (a.rel === 'prev' ? -1 : 1)], model);
    }
    const mentions = c => [...D.mention].filter(x => x === c).length,
      m = { id, D, mi, view: pack(), vs: versus };
    cur = m;
    const nodeCounts = [
      ['e', 'explicit'],
      ['i', 'implicit'],
      ['a', 'absent'],
      ['?', 'unlabeled'],
    ]
      .map(([code, label]) => [mentions(code), label])
      .filter(([count]) => count)
      .map(([count, label]) => `${count} ${label}`)
      .join(' · ');
    const metricText = x => (x == null ? ', no answer' : `, ${metricName()}\u00a0${show(x, S.metric)}`),
      option = k => MODELS[k].name + metricText(value(k));
    // Leave the full scored options in the native menu and show only the name above the graph.
    const titleMenu = select => {
      const name = h('span', { 'aria-hidden': 'true' });
      const label = h('label', { className: 'graph-title' }, name, select);
      return { label, name };
    };
    const right = h('select', { className: 'plain title', 'aria-label': 'Model' }),
      add = h('select', { 'aria-label': 'Compare with' }),
      second = h('select', { className: 'plain title', 'aria-label': 'Compared with' });
    options(
      right,
      MODELS.map((_, k) => [k, option(k)]),
    );
    const change = () => {
      if (m.vs !== versus && parse(versus)?.j) S.allAnswers = false;
      m.vs = versus;
      updateSequence();
      saveView();
      render();
    };
    right.onchange = () => {
      const k = +right.value;
      const j = parse(versus)?.j;
      if (j && !rejudged(r, k, j)) {
        right.value = m.mi;
        return;
      }
      if (versus === 'm.' + MODELS[k].key) versus = 'm.' + MODELS[m.mi].key;
      m.mi = k;
      change();
    };
    add.onchange = () => {
      versus = add.value;
      change();
    };
    second.onchange = () => {
      versus = second.value;
      change();
    };
    const menus = () => {
      const judge = parse(versus)?.j;
      for (const item of right.options) {
        const k = +item.value;
        item.disabled = !!judge && k !== m.mi && !rejudged(r, k, judge);
      }
      for (const sel of [add, second]) {
        sel.replaceChildren();
        if (sel === add) sel.append(h('option', { value: '' }, 'Compare with'));
        const mine = !judged[S.metric] ? [] : r.o.filter(x => x[0] === m.mi);
        groups(sel, [
          ['Another model', MODELS.map((x, k) => ['m.' + x.key, option(k)]).filter((_, k) => k !== m.mi)],
        ]);
        if (mine.length)
          groups(sel, [
            [
              'Another judge, same answer',
              mine.map(x => [
                'j.' + JUDGES[x[1]].key,
                `${JUDGES[x[1]].name} as judge${metricText(x[judged[S.metric]])}`,
              ]),
            ],
          ]);
        else if (judged[S.metric])
          sel.append(h('optgroup', { label: `Only ${JUDGES[0].name} judged this answer` }));
        const o = parse(versus);
        if (o?.j && !mine.some(x => x[1] === o.j))
          sel.append(h('option', { value: versus, hidden: true }, `${JUDGES[o.j].name} as judge`));
        if (sel === second) sel.append(h('option', { value: '' }, 'Stop comparing'));
        sel.value = parse(versus) ? versus : '';
      }
    };
    const panel = (title, cls = '') => {
      const c = h('div', { className: 'canvas' }),
        svg = sv('svg', { role: 'img' }, c),
        bar = h('div', { className: 'bar' }, title),
        leg = h('div'),
        says = h('p', { className: 'note' }),
        foot = h('div', { className: 'foot' }, says),
        none = h('p', { className: 'empty', hidden: true }),
        p = h('section', { className: 'panel ' + cls }, bar, c, foot, leg, none),
        g = new RECITE.Graph(svg, { pick: n => pick(n) });
      const z = (t, l, f) => {
          const b = h('button', { type: 'button', ariaLabel: l }, t);
          b.onclick = f;
          return b;
        },
        full = h('button', { type: 'button' }, 'Full screen');
      full.onclick = () => {
        const on = p.classList.toggle('max');
        full.textContent = on ? 'Close' : 'Full screen';
        document.body.style.overflow = on ? 'hidden' : '';
        for (let x = p; x.parentElement && x !== document.body; x = x.parentElement)
          for (const y of x.parentElement.children) if (y !== x) y.inert = on;
        g.fit();
      };
      foot.append(
        h(
          'div',
          { className: 'zoom' },
          z('−', 'Zoom out', () => g.zoom(1 / 1.3)),
          z('+', 'Zoom in', () => g.zoom(1.3)),
          full,
        ),
      );
      let shown = null;
      /* `what` names the graph: the same graph keeps its circles and only changes colour */
      return {
        p,
        full,
        g,
        show(what, label, graph, ns, ls, words, note) {
          c.hidden = foot.hidden = leg.hidden = false;
          none.hidden = true;
          says.replaceChildren(...note.flatMap(t => [h('span', {}, t), ' ']));
          if (what === shown) g.paint(ns, ls);
          else g.draw(graph.n, graph.e, ns, ls);
          g.words = c => words[c];
          shown = what;
          leg.replaceChildren(
            key(
              ns.filter(c => c !== 'x'),
              ls.filter(c => c !== 'x'),
              words,
            ),
          );
          svg.setAttribute('aria-label', label);
          if (picked) g.mark(picked);
        },
        miss(text) {
          if (p.classList.contains('max')) full.click();
          c.hidden = foot.hidden = leg.hidden = true;
          none.hidden = false;
          none.textContent = text;
        },
      };
    };
    let colour = 'model',
      picked = null;
    const seg = h('select', { 'aria-label': 'Colour the authors’ diagram by' });
    seg.onchange = () => {
      colour = seg.value;
      paint();
    };
    const primaryMenu = titleMenu(right),
      secondaryMenu = titleMenu(second);
    const P0 = panel(h('h2', {}, 'The authors’ diagram')),
      P1 = panel(primaryMenu.label),
      P2 = panel(secondaryMenu.label, 'second'),
      trio = h('div', { className: 'pair' }, P0.p, P1.p, P2.p);
    P0.p.firstChild.append(seg);
    for (const P of [P1, P2]) P.p.firstChild.prepend(h('h2', {}, 'Scored graph'));
    P1.p.firstChild.append(add);
    const T = [
        ['text', 'Text'],
        ['nodes', 'Nodes'],
        ['links', named ? 'Edge comparison' : 'Edges'],
        ...(named ? [] : [['think', 'Reasoning']]),
        ['answer', named ? 'Scored edge list' : 'Raw answer'],
      ],
      tabs = h('div', { className: 'tabs', role: 'tablist' }),
      pane = h('div', { role: 'tabpanel' });
    for (const [k, t] of T) {
      const b = h('button', { type: 'button', role: 'tab' }, t);
      b.dataset.k = k;
      b.onclick = () => {
        tab = k;
        saveView();
        body();
      };
      tabs.append(b);
    }
    tabs.onkeydown = e => {
      const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
      if (!d) return;
      e.stopPropagation();
      const b = tabs.children[([...tabs.children].indexOf(e.target) + d + T.length) % T.length];
      b.focus();
      b.click();
    };

    /* what is on screen: one answer with its judge's labels, and maybe a second */
    const look = (k, j = 0) => {
      const a = D.m[MODELS[k].key],
        l = a && (j ? a.j[JUDGES[j].key] : a),
        x = j ? rejudged(r, k, j)?.slice(2) : r.m[k];
      return l ? { k, j, l, graph: a, what: MODELS[k].key, score: x, name: MODELS[k].name } : null;
    };
    const pairUp = () => {
      const o = parse(versus),
        one = look(m.mi),
        two = !o ? null : o.m != null ? look(o.m) : look(m.mi, o.j);
      if (one && two) [one.as, two.as] = o.j ? [JUDGES[0].name, JUDGES[o.j].name] : [one.name, two.name];
      return { o, one, two };
    };
    const hit = c => 'hw'.includes(c),
      both = (a, b) =>
        [...a].map((c, i) =>
          c === '?' || b[i] === '?' ? '?' : hit(c) ? (hit(b[i]) ? 'B' : '1') : hit(b[i]) ? '2' : '0',
        );
    const size = g => `${plural(g.n.length, 'node')}, ${plural(g.e.length, 'edge')}`;
    const paint = () => {
      const { o, one, two } = pairUp(),
        pair = one && two,
        available = one ?? two,
        text = colour === 'text',
        blank = n => Array(n).fill('x');
      seg.replaceChildren();
      options(seg, [
        [
          'model',
          pair
            ? o.j
              ? 'Judge agreement'
              : 'Model agreement'
            : available
              ? `Found by ${available.name}`
              : 'Reference graph',
        ],
        ['text', 'Mentioned in the text'],
      ]);
      seg.value = colour;
      const ns = text
          ? [...D.mention]
          : named
            ? D.n.map(() => 'e')
            : pair
              ? both(one.l.nr, two.l.nr)
              : available
                ? [...available.l.nr]
                : blank(D.n.length),
        ls = text
          ? D.e.map(() => 'x')
          : pair
            ? both(one.l.er, two.l.er)
            : available
              ? [...available.l.er]
              : blank(D.e.length);
      P0.show(
        'authors',
        'The authors’ causal diagram',
        D,
        ns,
        ls,
        text
          ? { ...RECITE.WORDS, '?': 'No label in the dataset' }
          : pair
            ? {
                ...WORDS,
                B: 'Found by both',
                1: `Only ${one.as}`,
                2: `Only ${two.as}`,
                0: ls.some((c, i) => c === '0' && (one.l.er[i] === 'r' || two.l.er[i] === 'r'))
                  ? 'Found by neither, or reversed'
                  : 'Found by neither',
              }
            : WORDS,
        [size(D)],
      );
    };
    const answer = (P, x, note) => {
      const a = x.score;
      const [f, p, r, d] = named ? [a[6], a[15], a[16], a[7]] : [a[0], a[1], a[2], x.j ? null : a[5]];
      const ns = [...x.l.np].map(theirs),
        ls = [...x.l.ep].map(theirs);
      const extraMetric = ['nodep', 'noder', 'edgep', 'edger', 'vars', 'links', 'normshd'].includes(S.metric)
        ? [`${metricName()}\u00a0${show(a[slot[S.metric]], S.metric)}`]
        : [];
      P.show(x.what, `${x.name}’s scored graph.`, x.graph, ns, ls, WORDS, [
        note + '.',
        `${named ? 'F₁' : 'Overall F₁'}\u00a0${f.toFixed(3)}, precision\u00a0${p.toFixed(3)}, recall\u00a0${r.toFixed(3)}${d == null ? '' : ', SHD\u00a0' + d}`,
        ...extraMetric,
      ]);
    };
    const render = () => {
      const { o, one, two } = pairUp(),
        gone = k => `${MODELS[k].name} has no answer for this sample.`;
      right.value = m.mi;
      primaryMenu.name.textContent = who(m.mi);
      secondaryMenu.name.textContent = o?.j ? JUDGES[o.j].name + ' as judge' : o ? who(o.m) : '';
      menus();
      add.hidden = !!o;
      P2.p.hidden = !o;
      trio.classList.toggle('three', !!o);
      paint();
      if (one) answer(P1, one, o?.j ? `Judged by ${JUDGES[0].name}` : size(one.graph));
      else P1.miss(gone(m.mi));
      if (o) {
        if (two) answer(P2, two, o.j ? `Judged by ${two.as}` : size(two.graph));
        else P2.miss(o.j && one ? `${JUDGES[o.j].name} did not judge this answer.` : gone(o.j ? m.mi : o.m));
      }
      if (
        tab !== 'text' ||
        !pane.childElementCount ||
        !tabs.querySelector('[data-k=text][aria-selected=true]')
      )
        body();
    };
    m.model = k => {
      m.mi = k;
      updateSequence();
      saveView(false);
      render();
    };

    let marks = [],
      now = -1;
    const pick = name => {
      picked = name === picked ? null : name;
      for (const P of [P0, P1, P2]) P.g.mark(picked);
      if (picked && ['links', 'nodes'].includes(tab)) {
        tab = 'text';
        saveView();
      }
      body();
    };
    const start = '(?<![\\p{L}\\d])'; // only from the start of a word: “AI” is not in “maintain”
    const finder = () => {
      if (!picked) return null;
      const esc = s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&').replace(/[\s_-]+/g, '[\\s_-]+');
      return new RegExp(start + esc(picked) + (picked.length < 4 ? '(?![\\p{L}\\d])' : ''), 'giu');
    };
    const words = () =>
      (picked.match(/[\p{L}\d]{4,}/gu) ?? []).filter((w, i, a) => a.indexOf(w) === i).map(w => start + w);
    const fill = (el, text, re) => {
      if (!re) {
        el.textContent = text;
        return;
      }
      let i = 0;
      re.lastIndex = 0;
      for (let x; (x = re.exec(text));) {
        if (!x[0]) {
          re.lastIndex++;
          continue;
        }
        el.append(text.slice(i, x.index));
        const k = h('mark', {}, x[0]);
        marks.push(k);
        el.append(k);
        i = x.index + x[0].length;
      }
      el.append(text.slice(i));
    };
    const jump = d => {
      if (now < 0 && d < 0) now = 0;
      if (!marks.length) return;
      marks[now]?.classList.remove('now');
      now = (now + d + marks.length) % marks.length;
      marks[now].classList.add('now');
      const box = marks[now].closest('.read'),
        behavior = calm.matches ? 'auto' : 'smooth';
      box.scrollTo({
        top:
          marks[now].getBoundingClientRect().top -
          box.getBoundingClientRect().top +
          box.scrollTop -
          box.clientHeight / 2,
        behavior,
      });
      box.scrollIntoView({ block: 'nearest', behavior });
    };
    /* one or two texts, with the picked node highlighted */
    const reader = (texts, md, about) => {
      marks = [];
      now = -1;
      let re = finder(),
        exact = true;
      const all = texts.map(t => t[1]).join('\n');
      if (re && !re.test(all)) {
        exact = false;
        const w = words().filter(w => new RegExp(w, 'iu').test(all));
        re = w.length ? new RegExp(w.join('|'), 'giu') : null;
      }
      const showNames = texts.length > 1 || (!md && parse(versus)?.m != null);
      const boxes = texts.map(([name, text]) => {
        const doc = h('div', { className: 'doc' + (md ? '' : ' raw') });
        if (md)
          for (const part of text.split(/\n+/)) {
            const t = part.trim();
            if (!t) continue;
            const g = t.match(/^(#+)\s+(.*)/),
              x = h(g ? 'h3' : 'p', { className: g && g[1].length > 2 ? 'sub' : '' });
            fill(x, g ? g[2] : t, re);
            doc.append(x);
          }
        else fill(doc, text, re);
        const read = h('div', { className: 'read', tabIndex: 0 }, doc);
        read.setAttribute('role', 'region');
        read.setAttribute('aria-label', name);
        return showNames ? h('div', {}, h('h3', {}, name), read) : read;
      });
      const b = (t, f) => {
          const x = h('button', { type: 'button' }, t);
          x.onclick = f;
          return x;
        },
        n = marks.length;
      const bar = picked
        ? h(
            'div',
            { className: 'find' },
            h('b', {}, picked),
            h(
              'span',
              {},
              exact
                ? plural(n, 'mention')
                : n
                  ? `not written this way here, its words appear ${n === 1 ? 'once' : num(n) + ' times'}`
                  : 'not found here',
            ),
            ...(n ? [b('Next', () => jump(1)), b('Previous', () => jump(-1))] : []),
            b('Clear', () => pick(picked)),
          )
        : about
          ? h('p', { className: 'note' }, about)
          : null;
      pane.replaceChildren(
        ...[bar, texts.length > 1 ? h('div', { className: 'links' }, ...boxes) : boxes[0]].filter(Boolean),
      );
    };
    /* every node or edge with its label, or both labels */
    const lists = edges => {
      const { o, one, two } = pairUp(),
        pair = one && two,
        [G, X] = edges ? ['er', 'ep'] : ['nr', 'np'],
        answers = Object.values(D.m),
        noun = edges ? 'edge' : 'node';
      let differ = 0;
      const name = x => {
          const b = h('button', { type: 'button', className: 'txt', title: 'Find it in the text' }, x);
          b.onclick = () => pick(x);
          return b;
        },
        label = (g, i) =>
          edges ? [name(g.n[g.e[i][0]][0]), ' → ', name(g.n[g.e[i][1]][0])] : [name(g.n[i][0])];
      const line = (g, i, c, text) =>
          h(
            'li',
            {},
            icon(c, edges ? 'l' : 'n'),
            h('div', {}, ...label(g, i), text ? h('span', {}, text) : null),
          ),
        size = g => (edges ? g.e.length : g.n.length),
        range = g => [...Array(size(g)).keys()];
      const two2 = (g, a, b, cap) => {
        const c = both(a, b);
        return range(g)
          .map(i => {
            const off = o.j ? a[i] !== b[i] && a[i] !== '?' && b[i] !== '?' : '12'.includes(c[i]);
            if (off) differ++;
            return only && !off
              ? null
              : line(
                  g,
                  i,
                  c[i],
                  a[i] === b[i]
                    ? `${o.j ? 'Both judges' : 'Both'}: ${WORDS[cap(a[i])].toLowerCase()}`
                    : `${one.as}: ${WORDS[cap(a[i])].toLowerCase()}. ${two.as}: ${WORDS[cap(b[i])].toLowerCase()}`,
                );
          })
          .filter(Boolean);
      };
      const tally = (i, c) => {
          if (named && !edges) return '';
          const n = answers.filter(x => hit(x[G][i])).length;
          return ` (${n ? `${n} of ${answers.length} models` : 'no model'}${hit(c) ? '' : ' found it'})`;
        },
        col = (title, items, cls = '', empty = 'No differences') =>
          h(
            'div',
            { className: cls },
            h('h3', {}, title),
            items.length ? h('ul', {}, ...items) : h('p', { className: 'empty' }, empty),
          );
      const theirsOf = (x, cls) =>
        col(
          `${x.name}’s ${plural(size(x.graph), noun)}`,
          range(x.graph).map(i => line(x.graph, i, theirs(x.l[X][i]), WORDS[theirs(x.l[X][i])])),
          cls,
          edges ? 'No predicted edges' : 'No predicted nodes',
        );
      if (named && !edges) {
        pane.replaceChildren(
          h(
            'div',
            { className: 'links' },
            col(
              'Node names provided to each model',
              range(D).map(i => line(D, i, 'e')),
            ),
            ...[one, two]
              .filter(x => x?.graph.n.length > D.n.length)
              .map(x =>
                col(
                  x.name + ' · Other endpoints',
                  range(x.graph)
                    .slice(D.n.length)
                    .map(i => line(x.graph, i, 'n', WORDS.n)),
                ),
              ),
          ),
        );
        return;
      }
      const available = one ?? two;
      const gold = `The authors’ ${plural(size(D), noun)}`,
        cols = !pair
          ? [
              col(
                gold,
                range(D).map(i =>
                  line(
                    D,
                    i,
                    available ? available.l[G][i] : '?',
                    (available ? WORDS[available.l[G][i]] : 'No answer') +
                      tally(i, available ? available.l[G][i] : 'm'),
                  ),
                ),
              ),
              available && theirsOf(available, !one && two ? 'second' : ''),
            ]
          : [
              col(
                gold,
                two2(D, one.l[G], two.l[G], c => c),
              ),
              ...(o.j
                ? [
                    col(
                      `${one.name}’s ${plural(size(one.graph), noun)}`,
                      two2(one.graph, one.l[X], two.l[X], theirs),
                    ),
                  ]
                : only
                  ? []
                  : [theirsOf(one, 'first'), theirsOf(two, 'second')]),
            ];
      const box = h('input', { type: 'checkbox', checked: only });
      box.onchange = () => {
        only = box.checked;
        saveView();
        body();
      };
      pane.replaceChildren(
        ...(pair
          ? [
              h(
                'label',
                { className: 'only' },
                box,
                `${o.j ? 'Different judge labels' : 'Found by only one model'} (${differ})`,
              ),
            ]
          : []),
        h('div', { className: 'links' + (cols.length > 2 ? ' three' : '') }, ...cols.filter(Boolean)),
      );
    };
    async function body() {
      for (const b of tabs.children) b.setAttribute('aria-selected', b.dataset.k === tab);
      if (tab === 'text') return reader([['Source text', D.text]], true);
      if (tab === 'links' || tab === 'nodes') return lists(tab === 'links');
      const { o, one, two } = pairUp(),
        asked = [...new Set([m.mi, o?.m ?? m.mi])],
        have = asked.filter(k => D.m[MODELS[k].key]);
      if (!have.length) {
        pane.replaceChildren(
          h('p', { className: 'empty' }, `${MODELS[m.mi].name} has no answer for this sample.`),
        );
        return;
      }
      if (named) {
        const texts = have.map(k => {
          const g = D.m[MODELS[k].key];
          return [who(k), g.e.map(([a, b]) => `${g.n[a][0]} → ${g.n[b][0]}`).join('\n') || 'No edges'];
        });
        reader(texts, false, 'Directed edges used for Table 4. Repeated pairs count once.');
        const links = h('p', { className: 'note' });
        for (const k of have) {
          const g = D.m[MODELS[k].key];
          links.append(
            h(
              'a',
              {
                href: `https://huggingface.co/datasets/RyanSaklad/ReCITE/viewer/responses/test?row=${g.row}`,
              },
              who(k) + ' response',
            ),
            ' ',
          );
        }
        pane.append(links);
        return;
      }
      pane.replaceChildren(h('p', { className: 'empty' }, 'Loading'));
      const at = [m.mi, versus, tab].join();
      try {
        const raw = await RECITE.getRaw(id);
        if (cur !== m || [m.mi, versus, tab].join() !== at) return;
        const think = tab === 'think',
          texts = have.map(k => [
            MODELS[k].name,
            raw[MODELS[k].key][think ? 0 : 1].replace(think ? /^\s*<think>|<\/think>\s*$/g : /^$/, '').trim(),
          ]);
        if (texts.length === 1 && !texts[0][1] && o?.m == null)
          pane.replaceChildren(
            h(
              'p',
              { className: 'empty' },
              think ? `No reasoning was returned with ${texts[0][0]}’s answer.` : 'Empty answer.',
            ),
          );
        else
          reader(
            texts.map(([n, t]) => [
              n,
              t || (think ? 'No reasoning was returned with this answer.' : 'Empty answer.'),
            ]),
            false,
            think &&
              have
                .filter(k => MODELS[k].hidden)
                .map(
                  k =>
                    `The reasoning of ${MODELS[k].name} is summarized or synthetic, not the original trace.`,
                )
                .join(' '),
          );
      } catch {
        pane.replaceChildren(
          h('p', { className: 'empty' }, 'This could not be loaded. Check your connection and try again.'),
        );
      }
    }
    const people = D.authors.length > 6 ? D.authors.slice(0, 5).join(', ') + ' et al' : D.authors.join(', ');
    el.replaceChildren(
      h('div', { className: 'crumb' }, back, toggle, sampleNav),
      h('h1', { tabIndex: -1 }, r.t),
      h(
        'p',
        { className: 'meta' },
        `${people}. `,
        h('i', {}, D.journal),
        `, ${month(r.d)}. `,
        h('a', { href: D.url }, 'Read the article'),
        ' (CC BY) · ',
        h(
          'a',
          {
            href: `https://huggingface.co/datasets/RyanSaklad/ReCITE/viewer/default/test?row=${byId.get(id)}`,
          },
          'Dataset row',
        ),
      ),
      h(
        'p',
        { className: 'meta' },
        `Sample ${id} · `,
        source,
        ` · ${plural(r.c, 'character')} · ${nodeCounts} · `,
        h(
          'a',
          { href: named ? 'paper.html#named' : 'paper.html#main' },
          named ? 'Table 4 · Node names given' : 'Table 3 · Node count given',
        ),
      ),
      trio,
      tabs,
      pane,
    );
    m.close = () => {
      for (const p of [P0, P1, P2]) if (p.p.classList.contains('max')) p.full.click();
    };
    m.model(mi);
    if (moved)
      ((had && el.querySelector(`.crumb a[rel=${had}]`)) || el.querySelector('h1')).focus({
        preventScroll: true,
      });
    for (const d of [1, -1]) if (seq[at + d] && at >= 0) RECITE.getSample(seq[at + d]).catch(() => {});
  }
  history.scrollRestoration = 'manual';
  function route() {
    cur?.close();
    const y = cur ? null : scrollY,
      [id, mk] = unpack();
    if (id && y != null) left = [pack(), y];
    if (!id) back = cur ? (left?.[0] === pack() ? left[1] : 0) : null;
    if (id) {
      syncNavigation(pack(id, mk));
      selectRows();
      sample(id, mk);
    } else {
      cur = null;
      asked++;
      $('sample').hidden = true;
      $('browse').hidden = false;
      document.title = 'Explore ReCITE';
      update(false);
    }
  }
  addEventListener('hashchange', route);
  addEventListener('keydown', e => {
    if (!cur || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === 'Escape') cur.close();
    else if (!e.target.matches('input,select,textarea') && (e.key === 'ArrowLeft' || e.key === 'ArrowRight'))
      document.querySelector(`.crumb a[rel=${e.key === 'ArrowLeft' ? 'prev' : 'next'}]`)?.click();
  });
  route();
})().catch(e => {
  console.error(e);
  document.getElementById('count').textContent = 'The data could not be loaded';
});
