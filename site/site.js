// Every number drawn here comes from data.js (measured) or is calculated on the spot.
{
const $ = (s, el = document) => el.querySelector(s), $$ = (s) => [...document.querySelectorAll(s)];
const pct = v => (v * 100).toFixed(v > 0 && v < .1 ? 1 : 0) + '%', num = n => n.toLocaleString('en-US');
const p = 97, turn = 2 * Math.PI;

// ---- line charts: <div class="chart" data-lines="main:train,main:test" data-max="10000">
const names = {train: 'Training questions', test: 'Hidden questions', circles: 'Four circles, share of the number table'};
function series(spec) {
  const [run, what] = spec.split(':');
  if (what === 'circles') return {what, run, x: Object.keys(DATA.circles).map(Number), y: Object.values(DATA.circles)};
  return {what, run, x: DATA.runs[run].step, y: DATA.runs[run][what]};
}
function lines(el) {
  const all = el.dataset.lines.split(',').map(series), max = +el.dataset.max || 20000;
  const seeds = el.dataset.seeds !== undefined;
  const colour = s => s.what === 'train' ? 'var(--train)' : s.what === 'circles' ? 'var(--ink)' : 'var(--test)';
  const draw = () => {
    const W = Math.max(260, el.clientWidth), H = Math.min(320, Math.max(210, W * .5)), L = 44, R = 14, T = 12, B = 42;
    const X = v => L + v / max * (W - L - R), Y = v => T + (1 - v) * (H - T - B);
    let s = '';
    for (const v of [0, .25, .5, .75, 1]) s += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)"/><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${v * 100}%</text>`;
    for (let i = 0; i <= 4; i++) if (W > 380 || i % 2 === 0) s += `<text x="${X(max * i / 4)}" y="${H - 22}" text-anchor="${i === 4 ? 'end' : 'middle'}">${num(max * i / 4)}</text>`;
    s += `<text x="${(L + W - R) / 2}" y="${H - 4}" text-anchor="middle">Training step</text>`;
    for (const q of all) {
      const pts = q.x.map((x, i) => [x, q.y[i]]).filter(([x]) => x <= max);
      s += `<polyline fill="none" stroke="${colour(q)}" stroke-width="2" ${q.what === 'circles' ? 'stroke-dasharray="5 4"' : ''} points="${pts.map(([x, y]) => X(x).toFixed(1) + ',' + Y(y).toFixed(1)).join(' ')}"/>`;
    }
    s += `<line class="hair" y1="${T}" y2="${H - B}" stroke="var(--soft)" visibility="hidden"/>`;
    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${el.dataset.label}">${s}</svg><div class="tip"></div>`;
    const svg = $('svg', el), tip = $('.tip', el), hair = $('.hair', el);
    svg.onpointermove = e => {
      const box = svg.getBoundingClientRect(), at = Math.max(0, Math.min(max, ((e.clientX - box.left) * W / box.width - L) / (W - L - R) * max));
      const step = Math.round(at / 100) * 100;
      hair.setAttribute('x1', X(step)); hair.setAttribute('x2', X(step)); hair.setAttribute('visibility', 'visible');
      tip.textContent = ''; tip.append('Step ' + num(step));
      for (const q of all) {
        let i = 0; q.x.forEach((x, j) => { if (x <= step) i = j; });
        tip.append(document.createElement('br'), (seeds ? (q.run === 'main' ? 'Start 0' : 'Start ' + q.run.slice(4)) : q.what === 'circles' ? 'Circles' : q.what === 'train' ? 'Training' : 'Hidden') + ': ' + (q.y[i] * 100).toFixed(1) + '%');
      }
      tip.style.display = 'block';
      tip.style.top = '14px';
      const left = X(step) + 12; tip.style.left = Math.max(0, left + tip.offsetWidth > W ? X(step) - tip.offsetWidth - 12 : left) + 'px';
    };
    svg.onpointerleave = () => { tip.style.display = 'none'; hair.setAttribute('visibility', 'hidden'); };
  };
  if (!seeds) {
    const key = document.createElement('div'); key.className = 'key';
    key.innerHTML = [...new Set(all.map(s => s.what))].map(w => `<span><i style="background:${colour({what: w})}"></i>${names[w]}</span>`).join('');
    el.before(key);
  }
  let last = 0; const watch = new ResizeObserver(() => { if (el.clientWidth !== last) { last = el.clientWidth; draw(); } });
  watch.observe(el);
}
$$('[data-lines]').forEach(lines);

// ---- the learned circles, at any training step
$$('[data-dial]').forEach(el => {
  const steps = Object.keys(DATA.views[1]).map(Number), few = el.dataset.dial === 'one';
  let k = 1, i = steps.length - 1, timer;
  el.innerHTML = `<svg class="dial" viewBox="-115 -115 230 230" role="img" aria-label="The 97 numbers as the network stores them, seen flat"></svg>
    ${few ? '' : `<div class="controls">${Object.keys(DATA.views).map(v => `<button data-k="${v}" aria-pressed="${v === '1'}"><span>Circle ${v}</span></button>`).join('')}</div>`}
    <div class="controls"><button class="play">Play</button><input type="range" min="0" max="${steps.length - 1}" value="${i}" aria-label="Training step"><span class="say" style="flex-basis:100%"></span></div>`;
  const svg = $('svg', el), range = $('input', el), say = $('.say', el), play = $('.play', el);
  const draw = () => {
    const last = DATA.views[k][steps.at(-1)], r = Math.max(...last.map(([x, y]) => Math.hypot(x, y)));
    const at = DATA.views[k][steps[i]].map(([x, y]) => [x / r * 98, -y / r * 98]);
    svg.innerHTML = `<polygon points="${at.map(q => q.map(v => v.toFixed(1)).join()).join(' ')}" fill="none" stroke="currentColor" stroke-width=".5" opacity=".45"/>`
      + at.map(([x, y], n) => `<circle cx="${x}" cy="${y}" r="${n % 10 ? 1.7 : 3}" fill="currentColor"><title>${n}</title></circle>`).join('')
      + at.map(([x, y], n) => { if (n % 10) return ''; const l = Math.hypot(x, y) || 1, far = Math.max(l + 11, i > 12 ? 107 : 0); return `<text x="${x / l * far}" y="${y / l * far + 3}" text-anchor="middle" style="font-size:9px">${n}</text>`; }).join('');
    const j = DATA.runs.main.step.indexOf(steps[i]);
    say.textContent = `Step ${num(steps[i])}: training questions ${pct(DATA.runs.main.train[j])}, hidden questions ${pct(DATA.runs.main.test[j])}`;
    range.value = i;
  };
  const stop = () => { clearInterval(timer); timer = 0; play.textContent = 'Play'; };
  range.oninput = () => { stop(); i = +range.value; draw(); };
  play.onclick = () => {
    if (timer) return stop();
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) { i = (i + 1) % steps.length; return draw(); }
    if (i === steps.length - 1) i = 0;
    play.textContent = 'Pause'; draw();
    timer = setInterval(() => { if (i >= steps.length - 1) return stop(); i++; draw(); }, 350);
  };
  el.querySelectorAll('[data-k]').forEach(b => b.onclick = () => {
    k = b.dataset.k; el.querySelectorAll('[data-k]').forEach(o => o.setAttribute('aria-pressed', o === b)); draw();
  });
  draw();
});

// ---- adding on the 97-hour clock
const clock = $('#clock');
if (clock) {
  const A = $('#a'), B = $('#b'), spot = (n, r) => [Math.sin(n / p * turn) * r, -Math.cos(n / p * turn) * r];
  const draw = () => {
    const a = Math.min(96, Math.max(0, Math.trunc(+A.value || 0))), b = Math.min(96, Math.max(0, Math.trunc(+B.value || 0))), c = (a + b) % p;
    const arc = (from, len, r) => len ? `M${spot(from, r)} ` + Array.from({length: len}, (_, i) => 'L' + spot(from + i + 1, r)).join(' ') : '';
    clock.innerHTML = Array.from({length: p}, (_, n) => { const [x, y] = spot(n, 92); return `<circle cx="${x}" cy="${y}" r="${n % 10 ? 1.4 : 2.6}" fill="currentColor"/>` + (n % 10 ? '' : (([tx, ty]) => `<text x="${tx}" y="${ty + 3}" text-anchor="middle" style="font-size:9px">${n}</text>`)(spot(n, 104))); }).join('')
      + `<path d="${arc(0, a, 78)}" fill="none" stroke="var(--train)" stroke-width="5"/><path d="${arc(a, b, 68)}" fill="none" stroke="var(--test)" stroke-width="5"/>`
      + (([x, y]) => `<line x2="${x}" y2="${y}" stroke="currentColor" stroke-width="2.5"/>`)(spot(c, 88)) + '<circle r="4" fill="currentColor"/>';
    $('#sum').textContent = a + b < p ? `${a} + ${b} = ${c}, no wrap` : `${a} + ${b} = ${a + b}, wraps to ${a + b} − 97 = ${c}`;
  };
  A.oninput = B.oninput = draw; draw();
}

// ---- a walkthrough that adds one step per click (without this script, all steps show)
$$('[data-steps]').forEach(list => {
  const items = [...list.children], bar = document.createElement('div'); let shown = 1;
  bar.className = 'controls';
  bar.innerHTML = '<button id="step-next"></button><button id="step-all">Show all</button>';
  list.after(bar);
  const [next, all] = bar.children;
  const draw = () => {
    items.forEach((li, i) => li.hidden = i >= shown);
    const done = shown >= items.length;
    next.textContent = done ? 'Start over' : `Next step (${shown} of ${items.length})`;
    all.hidden = done;
  };
  next.onclick = () => {
    shown = shown >= items.length ? 1 : shown + 1; draw();
    const h = $('h3', items[shown - 1]); h.tabIndex = -1; h.focus({preventScroll: true});
    h.scrollIntoView({block: 'start', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth'});
  };
  all.onclick = () => { shown = items.length; draw(); };
  draw();
});

// ---- one knob, trained by hand
const knob = $('#knob');
if (knob) {
  let w, round; const rows = $('#rounds');
  const add = () => { const g = w * 2, slope = 2 * (g - 6) * 2, tr = rows.insertRow(); round++;
    for (const v of [round, w, g, (g - 6) ** 2, slope]) tr.insertCell().textContent = +(+v).toFixed(4); return slope; };
  let slope; const reset = () => { rows.textContent = ''; round = 0; w = Number.isFinite(parseFloat($('#w').value)) ? +$('#w').value : 1; slope = add(); };
  $('#nudge').onclick = () => { w -= .1 * slope; slope = add(); if (rows.rows.length > 8) rows.deleteRow(0); };
  $('#restart').onclick = reset; $('#w').onchange = reset; reset();
}

// ---- how strong each possible circle is
$$('[data-strength]').forEach(el => {
  const v = DATA.strength[el.dataset.strength], W = 480, H = 170, top = .3, bw = (W - 40) / 48;
  let s = [0, .1, .2, .3].map(t => `<line x1="34" x2="${W}" y1="${H - 24 - t / top * 130}" y2="${H - 24 - t / top * 130}" stroke="var(--line)"/><text x="28" y="${H - 20 - t / top * 130}" text-anchor="end">${t * 100}%</text>`).join('');
  v.forEach((q, i) => { const h = q / top * 130, x = 36 + i * bw; s += `<rect x="${x}" y="${H - 24 - h}" width="${bw - 2}" height="${h}" rx="1.5" fill="var(--train)"><title>Circle ${i + 1}: ${pct(q)}</title></rect>`; if (q > .05) s += `<text class="name" x="${x + bw / 2}" y="${H - 30 - h}" text-anchor="middle">${i + 1}</text>`; });
  s += [1, 12, 24, 36, 48].map(k => `<text x="${36 + (k - .5) * bw}" y="${H - 6}" text-anchor="middle">${k}</text>`).join('');
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${el.dataset.label}">${s}</svg>`;
});

// ---- why several circles beat one
const votes = $('#votes');
if (votes) {
  const on = new Set([1]);
  const draw = () => {
    const W = 640, H = 220, mid = 110, bw = W / p, ks = [...on];
    const v = Array.from({length: p}, (_, c) => ks.reduce((s, k) => s + Math.cos(turn * k * (c - 44) / p), 0) / (ks.length || 1));
    const rival = Math.max(...v.filter((_, c) => c !== 44));
    votes.innerHTML = `<svg viewBox="0 0 ${W} ${H + 20}" role="img" aria-label="Score for each possible answer">` + v.map((q, c) => `<rect x="${c * bw + .5}" width="${bw - 1.5}" y="${q > 0 ? mid - q * 88 : mid}" height="${Math.abs(q) * 88}" fill="${c === 44 ? 'var(--test)' : 'var(--train)'}"><title>${c}: ${q.toFixed(3)}</title></rect>`).join('') + `<text class="name" x="${44.5 * bw}" y="14" text-anchor="middle">44</text><text x="0" y="${H + 14}">Answer 0</text><text x="${W}" y="${H + 14}" text-anchor="end">Answer 96</text></svg>`;
    $('#rival').textContent = ks.length ? `Right answer: 1.000. Closest wrong answer: ${rival.toFixed(3)}.` : 'Turn on at least one circle.';
  };
  $$('[data-vote]').forEach(b => b.onclick = () => { const k = +b.dataset.vote; on.has(k) ? on.delete(k) : on.add(k); b.setAttribute('aria-pressed', on.has(k)); draw(); });
  draw();
}
}
