/* Shared by both pages: data loading and the graph drawing. */
const RECITE = (() => {
  const done = {},
    wait = {};
  const load = (key, src) =>
    done[key] ??
    (done[key] = new Promise((ok, no) => {
      wait[key] = ok;
      const s = document.createElement('script');
      s.src = src;
      s.onerror = () => {
        delete done[key];
        no(new Error(src));
      };
      document.head.append(s);
    }));
  const NS = 'http://www.w3.org/2000/svg';
  const el = (tag, attrs = {}, parent) => {
    const x = document.createElementNS(NS, tag);
    for (const k in attrs) x.setAttribute(k, attrs[k]);
    parent?.append(x);
    return x;
  };

  // What each status letter means, for circles and links
  const WORDS = {
    h: 'Found',
    w: 'Partly found',
    r: 'Found, but reversed',
    m: 'Missed',
    '?': 'No clear label from the judge',
    H: 'In the authors’ diagram',
    W: 'Partly matches the diagram',
    R: 'In the diagram, but reversed',
    t: 'Not in the diagram, but supported by the text',
    n: 'Not in the diagram or the text',
    e: 'Named in the text',
    i: 'Implied by the text',
    a: 'Absent from the text',
  };

  class Graph {
    /* nodes: [name, x, y, radius, font size, label], links: [from, to, bend] */
    constructor(svg, { pick, zoom = true } = {}) {
      this.svg = svg;
      this.pick = pick;
      this.view = null;
      svg.classList.add('graph');
      this.root = el('g', {}, svg);
      this.tip = Object.assign(document.createElement('div'), { className: 'tip', hidden: true });
      svg.after(this.tip);
      svg.addEventListener('pointerdown', e => this.down(e));
      svg.addEventListener('pointermove', e => this.move(e));
      for (const t of ['pointerup', 'pointercancel']) svg.addEventListener(t, e => this.up(e));
      svg.addEventListener('pointerleave', e => {
        if (!this.held && e.pointerType !== 'touch') this.hover(null);
      });
      this.touches = new Map();
      this.zoomable = zoom;
      // on paper the frame has another size, so the drawing is scaled as a whole
      addEventListener(
        'beforeprint',
        () => svg.clientWidth && svg.setAttribute('viewBox', `0 0 ${svg.clientWidth} ${svg.clientHeight}`),
      );
      addEventListener('afterprint', () => svg.removeAttribute('viewBox'));
      if (zoom)
        svg.addEventListener(
          'wheel',
          e => {
            if (!e.ctrlKey && !e.metaKey) return;
            e.preventDefault();
            this.zoom(Math.exp(-e.deltaY * 0.01), e);
          },
          { passive: false },
        );
      new ResizeObserver(() => this.fitted && this.fit()).observe(svg);
      this.frame = null;
    }
    draw(nodes, links, nodeState, linkState, words = c => WORDS[c]) {
      const was = new Map(this.nodes?.map(n => [n.name.toLowerCase(), n])),
        first = !this.nodes,
        calm = matchMedia('(prefers-reduced-motion:reduce)').matches || !this.svg.clientWidth;
      const all = nodes.map(n => n[1] + n[3]),
        mid = [
          (Math.min(...nodes.map(n => n[1] - n[3])) + Math.max(...all)) / 2,
          (Math.min(...nodes.map(n => n[2] - n[3])) + Math.max(...nodes.map(n => n[2] + n[3]))) / 2,
        ];
      // hx, hy: where the circle rests. x, y: where it is now. A circle that was already on screen glides from its old place.
      this.nodes = nodes.map(([name, x, y, r, size, label]) => {
        const o = was.get(name.toLowerCase()),
          from = calm
            ? [x, y]
            : o
              ? [o.x, o.y]
              : [mid[0] + (x - mid[0]) * 0.55, mid[1] + (y - mid[1]) * 0.55];
        return {
          name,
          hx: x,
          hy: y,
          x: from[0],
          y: from[1],
          vx: 0,
          vy: 0,
          r,
          size,
          grow: calm || o ? 1 : 0,
          lines: label.split('\n'),
        };
      });
      this.links = links;
      this.nodeState = nodeState;
      this.linkState = linkState;
      this.words = words;
      this.over = undefined;
      this.tip.hidden = true;
      this.svg.classList.remove('focus');
      this.root.replaceChildren();
      const lg = el('g', {}, this.root),
        ng = el('g', {}, this.root);
      this.L = links.map((l, i) => {
        const g = el('g', { class: 'link s-' + this.cls(linkState[i]) }, lg);
        g.dataset.l = i;
        return {
          g,
          hit: el('path', { class: 'hit' }, g),
          line: el('path', { class: 'line' }, g),
          head: el('path', { class: 'head' }, g),
        };
      });
      this.N = this.nodes.map((n, i) => {
        const g = el('g', { class: 'node s-' + this.cls(nodeState[i]) }, ng);
        g.dataset.n = i;
        el('circle', { r: n.r }, g);
        const t = el('text', { 'font-size': n.size }, g),
          h = n.size * 1.17;
        n.lines.forEach(
          (l, k) =>
            (el(
              'tspan',
              { x: 0, y: ((k - (n.lines.length - 1) / 2) * h + n.size * 0.35).toFixed(1) },
              t,
            ).textContent = l),
        );
        return g;
      });
      this.near = this.nodes.map(() => []);
      links.forEach(([a, b]) => {
        if (a !== b) {
          const d = Math.hypot(this.nodes[a].hx - this.nodes[b].hx, this.nodes[a].hy - this.nodes[b].hy);
          this.near[a].push([b, d]);
          this.near[b].push([a, d]);
        }
      });
      this.place();
      this.fit(!first && !calm);
      if (!calm) this.wake();
    }
    /* --- motion: springs hold every circle at its resting place; while one is dragged its neighbours follow --- */
    wake() {
      if (this.frame) return;
      let last = performance.now();
      const tick = now => {
        let t = Math.min(0.034, (now - last) / 1000);
        last = now;
        for (; t > 0; t -= 0.0085) this.step(Math.min(t, 0.0085));
        this.place();
        if (this.still()) {
          this.frame = null;
          this.rest?.();
          return;
        }
        this.frame = requestAnimationFrame(tick);
      };
      this.frame = requestAnimationFrame(tick);
    }
    step(dt) {
      const N = this.nodes,
        d = this.held?.moved && this.held.n !== undefined ? this.held.n : -1,
        home = d >= 0 ? 16 : 130,
        damp = d >= 0 ? 11 : 17;
      for (const n of N) {
        n.ax = (n.hx - n.x) * home - n.vx * damp;
        n.ay = (n.hy - n.y) * home - n.vy * damp;
        n.grow += (1 - n.grow) * Math.min(1, dt * 11);
      }
      if (d >= 0) {
        for (let i = 0; i < N.length; i++)
          for (const [j, rest] of this.near[i])
            if (j > i) {
              const a = N[i],
                b = N[j],
                dx = b.x - a.x,
                dy = b.y - a.y,
                l = Math.hypot(dx, dy) || 1,
                f = ((l - rest) / l) * 85;
              a.ax += dx * f;
              a.ay += dy * f;
              b.ax -= dx * f;
              b.ay -= dy * f;
            }
        for (let i = 0; i < N.length; i++)
          for (let j = i + 1; j < N.length; j++) {
            const a = N[i],
              b = N[j],
              dx = b.x - a.x,
              m = a.r + b.r + 12;
            if (Math.abs(dx) > m) continue;
            const dy = b.y - a.y,
              l = Math.hypot(dx, dy) || 1;
            if (l < m) {
              const f = ((m - l) / l) * 420;
              a.ax -= dx * f;
              a.ay -= dy * f;
              b.ax += dx * f;
              b.ay += dy * f;
            }
          }
      }
      N.forEach((n, i) => {
        if (i === d) {
          n.vx = n.vy = 0;
          n.x = this.held.at[0];
          n.y = this.held.at[1];
          return;
        }
        n.vx += n.ax * dt;
        n.vy += n.ay * dt;
        n.x += n.vx * dt;
        n.y += n.vy * dt;
      });
      if (this.goal) {
        const v = this.view,
          g = this.goal,
          k = Math.min(1, dt * 9);
        v.k += (g.k - v.k) * k;
        v.x += (g.x - v.x) * k;
        v.y += (g.y - v.y) * k;
        if (Math.abs(g.k - v.k) < 0.001 && Math.hypot(g.x - v.x, g.y - v.y) < 0.3) {
          this.view = { ...g };
          this.goal = null;
        }
        this.apply();
      }
    }
    still() {
      if (this.goal || (this.held?.moved && this.held.n !== undefined)) return false;
      for (const n of this.nodes)
        if (
          Math.abs(n.vx) + Math.abs(n.vy) > 1.5 ||
          Math.abs(n.hx - n.x) + Math.abs(n.hy - n.y) > 0.4 ||
          n.grow < 0.995
        )
          return false;
      for (const n of this.nodes) {
        n.x = n.hx;
        n.y = n.hy;
        n.vx = n.vy = 0;
        n.grow = 1;
      }
      this.place();
      return true;
    }
    cls(c) {
      return c === '?' ? 'u' : c;
    }
    paint(nodeState, linkState) {
      this.nodeState = nodeState;
      this.linkState = linkState;
      this.N.forEach((g, i) => g.setAttribute('class', 'node s-' + this.cls(nodeState[i])));
      this.L.forEach((l, i) => l.g.setAttribute('class', 'link s-' + this.cls(linkState[i])));
    }
    place() {
      this.nodes.forEach((n, i) =>
        this.N[i].setAttribute(
          'transform',
          `translate(${n.x.toFixed(2)} ${n.y.toFixed(2)})${n.grow < 1 ? ` scale(${n.grow.toFixed(3)})` : ''}`,
        ),
      );
      this.links.forEach(([a, b, bend], i) => {
        const A = this.nodes[a],
          B = this.nodes[b],
          ra = A.r * A.grow,
          rb = B.r * B.grow,
          { hit, line, head } = this.L[i];
        let d, tip, back;
        if (a === b) {
          const r = A.r;
          d = `M${A.x - 9} ${A.y - r - 2}C${A.x - 30} ${A.y - r - 40} ${A.x + 30} ${A.y - r - 40} ${A.x + 11} ${A.y - r - 9}`;
          tip = [A.x + 8, A.y - r - 2];
          back = [A.x + 13, A.y - r - 14];
        } else {
          const dx = B.x - A.x,
            dy = B.y - A.y,
            mx = (A.x + B.x) / 2 - dy * bend,
            my = (A.y + B.y) / 2 + dx * bend;
          const at = t => {
            const u = 1 - t;
            return [u * u * A.x + 2 * u * t * mx + t * t * B.x, u * u * A.y + 2 * u * t * my + t * t * B.y];
          };
          const cut = (C, r, gap, from, to) => {
            for (let k = 0; k < 10; k++) {
              const m = (from + to) / 2,
                p = at(m);
              (p[0] - C.x) ** 2 + (p[1] - C.y) ** 2 < (r + gap) ** 2 ? (from = m) : (to = m);
            }
            return to;
          };
          const s = cut(A, ra, 1, 0, 0.5),
            e = cut(B, rb, 2, 1, 0.5),
            q = cut(B, rb, 11, 1, 0.5),
            pts = [];
          tip = at(e);
          back = at(q);
          for (let k = 0; k <= 14; k++)
            pts.push(
              at(s + ((q - s) * k) / 14)
                .map(v => v.toFixed(1))
                .join(' '),
            );
          d = 'M' + pts.join('L');
        }
        hit.setAttribute('d', d);
        line.setAttribute('d', d);
        const l = Math.hypot(tip[0] - back[0], tip[1] - back[1]) || 1,
          ux = (tip[0] - back[0]) / l,
          uy = (tip[1] - back[1]) / l,
          bx = tip[0] - ux * 10,
          by = tip[1] - uy * 10;
        head.setAttribute(
          'd',
          `M${tip.map(v => v.toFixed(1)).join(' ')}L${(bx - uy * 4.6).toFixed(1)} ${(by + ux * 4.6).toFixed(1)}L${(bx + uy * 4.6).toFixed(1)} ${(by - ux * 4.6).toFixed(1)}Z`,
        );
      });
    }
    /* --- view --- */
    fit(glide) {
      if (!this.nodes?.length) return;
      const { clientWidth: w, clientHeight: h } = this.svg;
      if (!w || !h) return;
      const box = this.nodes.map(n => [n.hx - n.r, n.hy - n.r, n.hx + n.r, n.hy + n.r]); // and the edges that leave the box of the circles
      for (const [a, b, bend] of this.links) {
        const A = this.nodes[a],
          B = this.nodes[b],
          x = (A.hx + B.hx - (B.hy - A.hy) * bend) / 2,
          y = (A.hy + B.hy + (B.hx - A.hx) * bend) / 2;
        box.push(a === b ? [A.hx - 18, A.hy - A.r - 33, A.hx + 18, A.hy] : [x, y, x, y]);
      }
      const [x0, y0, x1, y1] = [0, 1, 2, 3].map(i => Math[i < 2 ? 'min' : 'max'](...box.map(b => b[i])));
      const k = Math.min((w - 20) / (x1 - x0), (h - 20) / (y1 - y0), 1.35),
        v = { k, x: (w - (x0 + x1) * k) / 2, y: (h - (y0 + y1) * k) / 2 };
      this.fitted = true;
      if (glide && this.view) {
        this.goal = v;
        this.wake();
      } else {
        this.goal = null;
        this.view = v;
        this.apply();
      }
    }
    apply() {
      const { k, x, y } = this.view;
      this.root.setAttribute(
        'transform',
        `translate(${x.toFixed(2)} ${y.toFixed(2)}) scale(${k.toFixed(4)})`,
      );
      this.svg.classList.toggle('small', k < 0.5);
      this.svg.classList.toggle('tiny', k < 0.36);
    }
    zoom(f, e) {
      const b = this.svg.getBoundingClientRect(),
        px = e ? e.clientX - b.left : b.width / 2,
        py = e ? e.clientY - b.top : b.height / 2,
        v = this.view,
        k = Math.min(4, Math.max(0.08, v.k * f));
      v.x = px - ((px - v.x) * k) / v.k;
      v.y = py - ((py - v.y) * k) / v.k;
      v.k = k;
      this.goal = null;
      this.fitted = false;
      this.apply();
    }
    /* --- pointer --- */
    hit(e) {
      const g = e.target.closest?.('[data-n],[data-l]');
      return g && this.svg.contains(g)
        ? g.dataset.n !== undefined
          ? { n: +g.dataset.n }
          : { l: +g.dataset.l }
        : null;
    }
    down(e) {
      const h = this.hit(e);
      if (e.pointerType === 'touch') this.touches.set(e.pointerId, [e.clientX, e.clientY]);
      if (this.touches.size === 2) {
        this.held = null;
        this.pinch = this.gap();
        return;
      }
      if (h?.n === undefined && (!this.zoomable || e.pointerType === 'touch')) {
        this.held = { tap: true };
        return;
      }
      this.held = { n: h?.n, x: e.clientX, y: e.clientY, moved: false };
      this.svg.setPointerCapture(e.pointerId);
    }
    gap() {
      const [a, b] = [...this.touches.values()];
      return Math.hypot(a[0] - b[0], a[1] - b[1]);
    }
    move(e) {
      if (this.touches.has(e.pointerId)) this.touches.set(e.pointerId, [e.clientX, e.clientY]);
      if (this.touches.size === 2 && this.pinch && this.zoomable) {
        const g = this.gap(),
          [a, b] = [...this.touches.values()];
        this.zoom(g / this.pinch, { clientX: (a[0] + b[0]) / 2, clientY: (a[1] + b[1]) / 2 });
        this.pinch = g;
        return;
      }
      const d = this.held;
      if (!d || d.tap) {
        if (e.pointerType !== 'touch') this.hover(this.hit(e), e);
        return;
      }
      const dx = e.clientX - d.x,
        dy = e.clientY - d.y;
      if (!d.moved && Math.hypot(dx, dy) < 4) return;
      d.moved = true;
      d.x = e.clientX;
      d.y = e.clientY;
      this.tip.hidden = true;
      if (d.n !== undefined) {
        d.at ??= [this.nodes[d.n].x, this.nodes[d.n].y];
        d.at[0] += dx / this.view.k;
        d.at[1] += dy / this.view.k;
        this.fitted = false;
        this.goal = null;
        this.wake();
      } else {
        this.view.x += dx;
        this.view.y += dy;
        this.fitted = false;
        this.apply();
      }
      this.svg.classList.add('dragging');
    }
    up(e) {
      this.touches.delete(e.pointerId);
      this.pinch = null;
      const d = this.held;
      this.held = null;
      this.svg.classList.remove('dragging');
      if (d?.moved && d.n !== undefined) this.settle(d.n);
      if (!d || d.moved) return;
      const h = d.n !== undefined ? { n: d.n } : this.hit(e);
      if (e.pointerType === 'touch') {
        this.hover(h, e);
        if (h)
          addEventListener('pointerdown', t => this.svg.contains(t.target) || this.hover(null), {
            once: true,
          });
      }
      if (e.type === 'pointerup') this.pick?.(h?.n !== undefined ? this.nodes[h.n].name : null, h);
    }
    settle(d) {
      // the new arrangement becomes the resting one, with any overlaps pushed apart
      const N = this.nodes;
      for (const n of N) {
        n.hx = n.x;
        n.hy = n.y;
      }
      for (let k = 0; k < 60; k++)
        for (let i = 0; i < N.length; i++)
          for (let j = i + 1; j < N.length; j++) {
            const a = N[i],
              b = N[j],
              dx = b.hx - a.hx,
              dy = b.hy - a.hy,
              l = Math.hypot(dx, dy) || 1,
              m = a.r + b.r + 12;
            if (l < m) {
              const f = ((m - l) / l) * (i === d || j === d ? 1 : 0.5);
              if (i !== d) {
                a.hx -= dx * f;
                a.hy -= dy * f;
              }
              if (j !== d) {
                b.hx += dx * f;
                b.hy += dy * f;
              }
            }
          }
      this.near = N.map(() => []);
      this.links.forEach(([a, b]) => {
        if (a !== b) {
          const l = Math.hypot(N[a].hx - N[b].hx, N[a].hy - N[b].hy);
          this.near[a].push([b, l]);
          this.near[b].push([a, l]);
        }
      });
      this.wake();
    }
    hover(h, e) {
      const key = h ? (h.n ?? 'l' + h.l) : null;
      if (key !== this.over) {
        this.over = key;
        const on = new Set(),
          links = new Set();
        if (h?.n !== undefined) {
          on.add(h.n);
          this.links.forEach(([a, b], i) => {
            if (a === h.n || b === h.n) {
              links.add(i);
              on.add(a);
              on.add(b);
            }
          });
        } else if (h) {
          const [a, b] = this.links[h.l];
          on.add(a);
          on.add(b);
          links.add(h.l);
        }
        this.svg.classList.toggle('focus', !!h);
        this.N.forEach((g, i) => g.classList.toggle('on', on.has(i)));
        this.L.forEach((l, i) => l.g.classList.toggle('on', links.has(i)));
        if (h) {
          const b = document.createElement('b');
          b.textContent =
            h.n !== undefined
              ? this.nodes[h.n].name
              : `${this.nodes[this.links[h.l][0]].name} → ${this.nodes[this.links[h.l][1]].name}`;
          this.tip.replaceChildren(
            b,
            this.words(h.n !== undefined ? this.nodeState[h.n] : this.linkState[h.l], h.n === undefined) ??
              '',
          );
        }
      }
      this.tip.hidden = !h;
      if (!h || !e) return;
      const b = this.svg.parentElement.getBoundingClientRect();
      this.tip.style.maxWidth = Math.min(280, b.width - 16) + 'px';
      const t = this.tip.getBoundingClientRect();
      this.tip.style.left =
        Math.max(4, Math.min(b.width - t.width - 4, e.clientX - b.left - t.width / 2)) + 'px';
      const top = e.clientY - b.top - t.height - 16;
      this.tip.style.top = (top < 0 ? e.clientY - b.top + 20 : top) + 'px';
    }
    mark(name) {
      this.N?.forEach((g, i) => g.classList.toggle('picked', this.nodes[i].name === name));
    }
  }

  // A small sample of a circle or an arrow, and the counted legend made from them
  const icon = (c, what) => {
    const s = el('svg', {
        viewBox: what === 'n' ? '0 0 18 16' : '0 0 30 16',
        class: 'graph ' + what,
        'aria-hidden': 'true',
      }),
      u = c === '?' ? 'u' : c;
    if (what === 'n') el('circle', { cx: 9, cy: 8, r: 7 }, el('g', { class: 'node s-' + u }, s));
    else el('path', { class: 'line', d: 'M1 8H29' }, el('g', { class: 'link s-' + u }, s));
    return s;
  };
  const key = (nodes, links, words = WORDS) => {
    const count = a => a.reduce((o, c) => ((o[c] = (o[c] ?? 0) + 1), o), {}),
      n = count(nodes),
      l = count(links),
      ul = Object.assign(document.createElement('ul'), { className: links.length ? 'key' : 'key solo' }),
      make = t => document.createElement(t);
    for (const c of 'hwrmHWRtneiaB120?')
      if (n[c] || l[c]) {
        const li = make('li');
        for (const [k, what, unit] of [[n[c], 'n', 'node'], ...(links.length ? [[l[c], 'l', 'edge']] : [])]) {
          const b = make('b');
          if (k) {
            b.textContent = k;
            b.title = `${k} ${unit}${k === 1 ? '' : 's'}`;
          }
          li.append(k ? icon(c, what) : make('i'), b);
        }
        li.append(Object.assign(make('span'), { textContent: words[c] }));
        ul.append(li);
      }
    return ul;
  };
  // Table 4 gives every model the same node names. Keep these layouts aligned.
  // Its scorer compares sets of directed edges, even when the source repeats a pair.
  function namedSample(d) {
    const id = ([a, b]) => a + ',' + b;
    const ref = new Map(d.e.map(e => [id(e), e]));
    const e = [...ref.values()];
    const m = {};
    for (const [model, { edges, row }] of Object.entries(d.named)) {
      const n = [...d.n],
        extras = new Map();
      function endpoint(v) {
        if (typeof v === 'number') return v;
        if (!extras.has(v)) {
          const x = Math.max(...n.map(a => a[1] + a[3])) + 60;
          extras.set(v, n.length);
          n.push([v, x, d.n[0][2], 46, 10, v.replaceAll('_', ' ')]);
        }
        return extras.get(v);
      }
      const pairs = edges.map(([a, b]) => [endpoint(a), endpoint(b)]);
      const pred = new Set(pairs.map(id));
      m[model] = {
        n,
        row,
        j: {},
        e: pairs.map(([a, b]) => [a, b, ref.get(id([a, b]))?.[2] ?? (pred.has(id([b, a])) ? 0.22 : 0.1)]),
        nr: 'e'.repeat(d.n.length),
        np: 'e'.repeat(d.n.length) + 'n'.repeat(extras.size),
        er: e.map(edge => (pred.has(id(edge)) ? 'h' : 'm')).join(''),
        ep: pairs.map(edge => (ref.has(id(edge)) ? 'h' : 'n')).join(''),
      };
    }
    return { ...d, m, e };
  }
  // The model's side uses capital letters for the same statuses, because the wording differs
  const theirs = c => ({ h: 'H', w: 'W', r: 'R' })[c] ?? c;

  return {
    Graph,
    WORDS,
    icon,
    key,
    theirs,
    namedSample,
    index: d => wait.index(d),
    sample: d => wait['s' + d.id](d),
    raw: (id, d) => wait['r' + id](d),
    getIndex: () => load('index', 'data/index.js'),
    getSample: id => load('s' + id, `data/s/${id}.js`),
    getRaw: id => load('r' + id, `data/r/${id}.js`),
  };
})();
