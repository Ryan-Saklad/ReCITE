{
  const $ = i => document.getElementById(i),
    opt = (s, l) => l.forEach(([v, t]) => s.add(new Option(t, v))),
    mk = (t, c, x) => {
      const e = document.createElement(t);
      if (c) e.className = c;
      if (x != null) e.textContent = x;
      return e;
    };
  const PAPERS = [
    [144, 'Towards a Systemic Assessment of Gendered Energy Transition in Urban Households'],
    [226, 'Defining a Cyber Resilience Investment Strategy in an Industrial Internet of Things Context'],
    [
      129,
      'Disinformation in Social Networks and Bots: Simulated Scenarios of Its Spread from System Dynamics',
    ],
    [
      36,
      'Leadership in Private Universities for the Sustainable Performance of Research: A System Dynamics Approach',
    ],
  ];

  /* two graphs */
  const A = new RECITE.Graph($('a'), { zoom: false, pick: n => mark(n) }),
    B = new RECITE.Graph($('b'), { zoom: false, pick: n => mark(n) });
  let D,
    at,
    data = null;
  const mark = n => {
    at = n === at ? null : n;
    A.mark(at);
    B.mark(at);
  };
  const model = () => {
    if (!D || !data) return;
    $('examples').hidden = false;
    for (const o of $('model').options) o.disabled = !D.m[o.value];
    if (!D.m[$('model').value]) $('model').value = data.models.find(m => D.m[m.key]).key;
    const k = $('model').value,
      a = D.m[k],
      n = [...a.nr],
      e = [...a.er],
      p = [...a.np].map(RECITE.theirs),
      q = [...a.ep].map(RECITE.theirs);
    A.of === D.id ? A.paint(n, e) : A.draw(D.n, D.e, n, e);
    A.of = D.id;
    B.draw(a.n, a.e, p, q);
    if (at) B.mark(at);
    $('ak').replaceChildren(RECITE.key(n, e));
    $('bk').replaceChildren(RECITE.key(p, q));
    $('b').setAttribute(
      'aria-label',
      `Causal graph by ${data.models.find(m => m.key === k).name}: ${a.n.length} nodes, ${a.e.length} edges`,
    );
    $('open').href = `explore.html#s=${D.id}&m=${k}`;
    $('open').hidden = false;
  };
  let request = 0;
  const load = async () => {
    const ticket = ++request;
    const id = +$('paper').value;
    D = null;
    at = null;
    $('title').textContent = $('paper').selectedOptions[0].text;
    $('examples').hidden = $('open').hidden = true;
    $('open').removeAttribute('href');
    $('src').textContent = 'Loading…';
    try {
      const d = await RECITE.getSample(id);
      if (ticket !== request) return;
      D = d;
      $('title').textContent = d.title;
      const authors = d.authors.length > 2 ? d.authors[0] + ' et al.' : d.authors.join(' and ');
      const source = mk('a', '', authors);
      source.href = d.url;
      source.title = d.title;
      $('src').replaceChildren(
        'Redrawn from ',
        source,
        ', ',
        mk('i', '', d.journal),
        ` (${d.date.slice(0, 4)}). CC BY 4.0.`,
      );
      $('a').setAttribute(
        'aria-label',
        `The authors’ causal diagram: ${d.n.length} nodes, ${d.e.length} edges`,
      );
      model();
    } catch {
      if (ticket !== request) return;
      D = null;
      $('examples').hidden = $('open').hidden = true;
      const retry = mk('button', '', 'Retry');
      retry.onclick = load;
      $('src').replaceChildren('Could not load this sample.', retry);
    }
  };
  opt($('paper'), PAPERS);
  $('paper').onchange = load;
  $('model').onchange = model;
  load();

  /* results: sorted and filtered in place */
  const COLS = [
    ['Model'],
    ['F1', 'f1'],
    ['Node P', 'num'],
    ['Node R', 'num'],
    ['SHD', 'num'],
    ['>90%', 'cell'],
    ['(50%, 90%]', 'cell'],
    ['≤50%', 'cell'],
  ];
  let sort = [1, -1],
    most;
  const rows = {},
    ths = COLS.map(([n, c], i) => {
      const th = mk('th', c),
        b = mk('button', '', n);
      if (i === 1) b.innerHTML = 'F<sub>1</sub>';
      b.type = 'button';
      b.append(mk('span'));
      b.onclick = () => {
        sort = sort[0] === i ? [i, -sort[1]] : [i, i === 0 || i === 4 ? 1 : -1];
        if (data) show();
      };
      th.scope = 'col';
      th.append(b);
      $('res').tHead.rows[1].append(th);
      return th;
    });
  const row = m => {
    const tr = mk('tr'),
      th = mk('th'),
      a = mk('a', '', m.name);
    th.scope = 'row';
    a.title = 'See this model in the explorer';
    th.append(a);
    tr.append(th);
    const td = mk('td', 'f1'),
      bar = mk('div', 'bar'),
      i = mk('i'),
      v = mk('span');
    bar.append(i, v);
    td.append(bar);
    tr.append(td);
    const num = [0, 1, 2].map(() => {
        const t = mk('td', 'num');
        tr.append(t);
        return t;
      }),
      cell = [0, 1, 2].map(() => {
        const t = mk('td', 'cell'),
          l = mk('a');
        t.append(l);
        tr.append(t);
        return [t, l];
      });
    $('res').tBodies[0].append(tr);
    rows[m.key] = { tr, a, i, v, num, cell };
  };
  const pick = { ff: '', fd: '', fw: '', fn: '' },
    dark = () => getComputedStyle(document.body).backgroundColor !== 'rgb(255, 255, 255)',
    mean = a => (a.length ? a.reduce((x, y) => x + y) / a.length : null);
  const W = { '': null, a: [0, 25000], b: [25000, 50000], c: [50000, 1e9] },
    N = { '': null, a: [0, 15], b: [16, 30], c: [31, 1e9] };
  const calc = () => {
    const c = pick.fd && data.models.find(m => m.key === pick.fd).cutoff,
      on = data.samples.filter(
        r =>
          (!pick.ff || r.p === pick.ff) &&
          (!c || r.d >= c) &&
          (!W[pick.fw] || (r.c >= W[pick.fw][0] && r.c < W[pick.fw][1])) &&
          (!N[pick.fn] || (r.n >= N[pick.fn][0] && r.n <= N[pick.fn][1])),
      ),
      bins = [r => r.x > 0.9, r => r.x > 0.5 && r.x <= 0.9, r => r.x <= 0.5];
    return [
      data.models.map(({ key, name }, i) => {
        const s = on.filter(r => r.m[i]);
        return [
          key,
          name,
          ...[0, 10, 11, 5].map(j => mean(s.map(r => r.m[i][j]))),
          ...bins.map(f => mean(s.filter(f).map(r => r.m[i][0]))),
          s.length,
        ];
      }),
      on.length,
      bins.map(f => on.filter(f).length),
    ];
  };
  const hash = (m, x, axis) => {
    const p = new URLSearchParams();
    if (pick.fd) p.set('cut', 's.' + pick.fd);
    if (pick.ff) p.set('source', pick.ff);
    const w = W[pick.fw],
      n = N[pick.fn];
    if (w) p.set('rc', `${w[0]}-${Math.min(w[1] - 1, most.c)}`);
    if (n) p.set('rn', `${n[0]}-${Math.min(n[1], most.n)}`);
    if (x) p.set('rx', x);
    if (m) p.set('model', m);
    if (axis) {
      p.set('axis', axis);
      p.set('sort', 'gap.-1');
    }
    const s = p.toString();
    return 'explore.html' + (s && '#' + s);
  };
  const show = () => {
    const [list, n, bins] = calc(),
      j = sort[0] ? sort[0] + 1 : 1,
      o = [...list].sort(
        (a, b) => (a[j] == null) - (b[j] == null) || (a[j] < b[j] ? -1 : a[j] > b[j] ? 1 : 0) * sort[1],
      ),
      top = Math.max(...list.map(m => m[2] ?? 0), 0.01),
      night = dark(),
      was = new Map(list.map(([k]) => [k, rows[k].tr.offsetTop]));
    for (const m of o) {
      const r = rows[m[0]],
        f = (v, d = 3) => (v == null ? '–' : v.toFixed(d));
      r.a.href = hash(m[0]);
      r.i.style.width = `calc((100% - 52px) * ${(m[2] ?? 0) / top})`;
      r.v.textContent = f(m[2]);
      [3, 4, 5].forEach((q, i) => (r.num[i].textContent = f(m[q], q === 5 ? 1 : 3)));
      ['90.1-100', '50.1-90', '0-50'].forEach((x, i) => {
        const v = m[6 + i],
          [t, l] = r.cell[i],
          p = v == null ? 0 : Math.round(Math.max(4, Math.min(94, 6 + ((v - 0.1) / 0.5) * 88)));
        l.textContent = f(v);
        l.href = hash(m[0], x);
        t.style.background = `color-mix(in oklab,var(--hit) ${p}%,var(--soft))`;
        t.style.color = night ? (p > 80 ? '#000' : '#fff') : p > 79 ? '#fff' : '#000';
      });
      $('res').tBodies[0].append(r.tr);
    }
    if (!matchMedia('(prefers-reduced-motion:reduce)').matches)
      for (const [k, y] of was) {
        const e = rows[k].tr,
          d = y - e.offsetTop;
        if (d)
          e.animate([{ transform: `translateY(${d}px)` }, { transform: 'none' }], {
            duration: 320,
            easing: 'cubic-bezier(.2,.8,.2,1)',
          });
      }
    ths.forEach((th, i) => {
      const on = sort[0] === i;
      th.querySelector('span').textContent = on ? (sort[1] > 0 ? ' ↑' : ' ↓') : '';
      if (on) th.setAttribute('aria-sort', sort[1] > 0 ? 'ascending' : 'descending');
      else th.removeAttribute('aria-sort');
      if (i > 4) th.title = `${bins[i - 5]} samples`;
    });
    const part = list.filter(m => m[9] < n);
    $('qn').textContent = part.map(m => `${m[1]} · n = ${m[9]}`).join('  /  ');
    $('n').textContent = n === 1 ? '1 sample' : n + ' samples';
    $('same').href = hash();
    $('models').href = hash('opus', null, 'm.gpt');
    $('judges').href = hash('r1', null, 'j.flash');
    for (const id in pick) highlight(id, pick[id]);
    const restrictions = ['fd', 'fw', 'fn']
      .filter(id => pick[id])
      .map(id => {
        const choice = $(id).querySelector('[aria-pressed="true"]');
        const label = choice.firstChild.textContent;
        const text = id === 'fd' ? 'Since ' + label : label + (id === 'fw' ? ' characters' : ' nodes');
        const remove = mk('button', '', text);
        remove.type = 'button';
        remove.setAttribute('aria-label', 'Remove ' + text);
        remove.append(mk('span', '', ' ×'));
        remove.onclick = () => {
          pick[id] = '';
          show();
          $('filters').focus();
        };
        return remove;
      });
    $('active-filters').replaceChildren(...restrictions);
    $('reset').hidden = !restrictions.length && !pick.ff;
  };
  function highlight(id, value) {
    for (const b of $(id).children) b.setAttribute('aria-pressed', String(b.value === value));
  }
  function choices(id, items) {
    for (const [value, label, detail] of items) {
      const b = mk('button', '', label);
      b.type = 'button';
      b.value = value;
      if (detail) b.append(mk('small', '', detail));
      b.onclick = () => {
        if (id === 'cols') {
          $('res').dataset.show = value;
          highlight(id, value);
        } else {
          pick[id] = value;
          show();
        }
      };
      $(id).append(b);
    }
  }
  $('filters').onclick = () => {
    $('options').hidden = !$('options').hidden;
    $('active-filters').hidden = !$('options').hidden;
    $('filters').setAttribute('aria-expanded', String(!$('options').hidden));
  };
  $('reset').onclick = () => {
    for (const k in pick) pick[k] = '';
    show();
    $('ff').firstChild.focus();
  };
  RECITE.getIndex()
    .then(d => {
      data = d;
      most = { c: Math.max(...d.samples.map(r => r.c)), n: Math.max(...d.samples.map(r => r.n)) };
      d.models.forEach(row);
      opt(
        $('model'),
        d.models.map(m => [m.key, m.name]),
      );
      model();
      choices('ff', [['', 'All sources'], ...[...new Set(d.samples.map(r => r.p))].sort().map(f => [f, f])]);
      const month = new Intl.DateTimeFormat('en-US', { month: 'short', year: 'numeric' });
      const cutoffs = d.models
        .filter(m => m.cutoff && d.samples.some(r => r.d >= m.cutoff))
        .sort((a, b) => a.cutoff - b.cutoff);
      choices('fd', [
        ['', 'Any date'],
        ...cutoffs.map(m => [
          m.key,
          month.format(new Date(Math.floor(m.cutoff / 12), m.cutoff % 12, 1)),
          m.name,
        ]),
      ]);
      choices('fw', [
        ['', 'Any'],
        ['a', '<25k'],
        ['b', '25k to <50k'],
        ['c', '≥50k'],
      ]);
      choices('fn', [
        ['', 'Any'],
        ['a', '≤15'],
        ['b', '16–30'],
        ['c', '>30'],
      ]);
      choices('cols', [
        ['pr', 'Scores'],
        ['ex', 'F₁ by explicitness'],
      ]);
      highlight('cols', 'pr');
      show();
    })
    .catch(() => {
      $('n').textContent = 'Could not load scores. Reload the page.';
    });

  matchMedia('(prefers-color-scheme:dark)').addEventListener('change', () => {
    if (data) show();
  });

  /* a line that does not fit continues indented, so it still reads as one line */
  for (const c of [$('code'), $('bib')])
    c.replaceChildren(
      ...c.textContent.split('\n').map((l, i, a) => mk('span', '', l + (i < a.length - 1 ? '\n' : ''))),
    );
  const copy = (b, from) => {
    const name = b.textContent;
    b.onclick = async () => {
      try {
        await navigator.clipboard.writeText(from.textContent);
        b.textContent = 'Copied';
      } catch {
        getSelection().selectAllChildren(from);
        b.textContent = 'Selected, press Ctrl+C';
      }
      setTimeout(() => (b.textContent = name), 2500);
    };
  };
  copy($('copy'), $('bib'));
  copy($('copycode'), $('code'));
}
