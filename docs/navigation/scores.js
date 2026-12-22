import bins from './score-bins.js';

const methods = [
  {key: 'microvla', name: 'MicroVLA', lines: ['MicroVLA'], color: '#0053D6', ink: '#0053D6'},
  {key: 'ppo', name: 'PPO', lines: ['PPO'], color: '#32E0C8', ink: '#087465'},
  {key: 'diffusion', name: 'OpenVLA diffusion', lines: ['OpenVLA', 'diffusion'], color: '#A261FF', ink: '#7039B6'},
  {key: 'l1', name: 'OpenVLA L1', lines: ['OpenVLA', 'L1'], color: '#FF8A3D', ink: '#A44C12'}
];
const cohorts = [
  {key: 'in_distribution', name: 'In-distribution', layouts: 10, start: 1},
  {key: 'zero_shot', name: 'Zero-shot', layouts: 5, start: 11}
];

function percentile(sorted, fraction) {
  const index = (sorted.length - 1) * fraction;
  const low = Math.floor(index);
  return sorted[low] + (sorted[Math.ceil(index)] - sorted[low]) * (index - low);
}

function boxStats(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const q1 = percentile(sorted, 0.25);
  const q3 = percentile(sorted, 0.75);
  const fence = 1.5 * (q3 - q1);
  return [sorted.find(x => x >= q1 - fence), q1, percentile(sorted, 0.5), q3,
    sorted.findLast(x => x <= q3 + fence)];
}

// Only horizontal displacement is decorative; the vertical coordinate always comes from the data.
function jitter(index) {
  const sample = Math.sin((index + 1) * 317.29) * 13132.417;
  return 2 * (sample - Math.floor(sample)) - 1;
}

function makeChart(svg, cohort) {
  const w = Math.max(225, Math.round(svg.getBoundingClientRect().width));
  const h = w < 420 ? 246 : 280;
  const left = 38, right = 4, top = 30, bottom = h - 42;
  const slot = (w - left - right) / methods.length;
  const y = rate => bottom - (bottom - top) * rate;
  svg.setAttribute('viewBox', '0 0 ' + w + ' ' + h);
  svg.setAttribute('height', h);
  const grid = [0, 0.25, 0.5, 0.75, 1].map(tick =>
    `<line class="sc-grid" x1="${left}" x2="${w - right}" y1="${y(tick)}" y2="${y(tick)}"/>
    <text class="sc-tick" x="${left - 6}" y="${y(tick) + 4}" text-anchor="end">${100 * tick}%</text>`
  ).join('');
  svg.innerHTML = grid;
  const renderGroups = methods.map((method, methodIndex) => {
    const record = bins[cohort.key][method.key];
    const perLayout = record.successes.length / cohort.layouts;
    // Reveal one bin from each layout in turn; every dot retains its original identity.
    const samples = [];
    for (let bin = 0; bin < perLayout; bin++) {
      for (let i = 0; i < cohort.layouts; i++) {
        const n = record.successes[i * perLayout + bin];
        samples.push({n, rate: n / record.episodesPerBin, layout: i + cohort.start, bin: bin + 1});
      }
    }
    const x = left + (methodIndex + 0.5) * slot;
    const halfBox = Math.min(10, slot * 0.105);
    const dots = samples.map((s, i) => {
      const cx = x + slot * 0.26 * jitter(i + methodIndex * 201);
      return `<circle cx="${cx.toFixed(2)}" cy="${y(s.rate).toFixed(2)}" r="2.3"><title>Layout ${s.layout}, bin ${s.bin} · ${s.n}/${record.episodesPerBin} successful</title></circle>`;
    }).join('');
    const labels = method.lines.map((line, i) => `<tspan x="${x}" dy="${i ? '1.05em' : '0'}">${line}</tspan>`).join('');
    svg.insertAdjacentHTML('beforeend', `<g class="sc-series" data-method="${method.key}" style="--series:${method.color};--series-ink:${method.ink}">
      <line class="sc-whisker" x1="${x}" x2="${x}"/>
      <path class="sc-caps"/>
      <rect class="sc-box" x="${x - halfBox}" width="${2 * halfBox}"/>
      <line class="sc-median" x1="${x - halfBox}" x2="${x + halfBox}"/>
      <g class="sc-dots">${dots}</g>
      <circle class="sc-mean" cx="${x}" r="4.6"/>
      <text class="sc-value" x="${x}" text-anchor="middle"></text>
      <text class="sc-method" x="${x}" y="${bottom + 19}" text-anchor="middle">${labels}</text></g>`);
    const group = svg.lastElementChild;
    const points = group.querySelector('.sc-dots').children;
    const whisker = group.querySelector('.sc-whisker'), caps = group.querySelector('.sc-caps');
    const box = group.querySelector('.sc-box'), medianLine = group.querySelector('.sc-median');
    const marker = group.querySelector('.sc-mean'), value = group.querySelector('.sc-value');
    let visible = samples.length, lastCount = -1;
    return fraction => {
      const count = Math.max(1, Math.ceil(fraction * samples.length));
      if (count === lastCount) return;
      for (let i = Math.min(visible, count); i < Math.max(visible, count); i++) {
        points[i].style.display = i < count ? '' : 'none';
      }
      visible = count; lastCount = count;
      const values = samples.slice(0, count).map(sample => sample.rate);
      const final = count === samples.length;
      const [lo, q1, median, q3, hi] = final ? record.box : boxStats(values);
      const mean = final ? record.mean : values.reduce((a, b) => a + b, 0) / count;
      whisker.setAttribute('y1', y(lo)); whisker.setAttribute('y2', y(hi));
      const cap = halfBox * 0.7;
      caps.setAttribute('d', [lo, hi].map(v => `M${x - cap},${y(v)}h${2 * cap}`).join(' '));
      box.setAttribute('y', y(q3)); box.setAttribute('height', Math.max(0, y(q1) - y(q3)));
      medianLine.setAttribute('y1', y(median)); medianLine.setAttribute('y2', y(median));
      marker.setAttribute('cy', y(mean));
      value.setAttribute('y', y(Math.max(...values)) - 9);
      value.textContent = final ? record.score : (100 * mean).toFixed(1) + '%';
    };
  });
  return fraction => renderGroups.forEach(render => render(fraction));
}

export function mountScores(root) {
  if (!document.querySelector('link[data-score-style]')) {
    const link = document.createElement('link');
    link.rel = 'stylesheet'; link.href = new URL('./scores.css?v=a697fe491d', import.meta.url).href;
    link.dataset.scoreStyle = ''; document.head.append(link);
  }
  root.classList.add('sc-comparison');
  root.innerHTML = `<div class="sc-plots">${cohorts.map(cohort => {
      const scores = methods.map(m => m.name + ' ' + bins[cohort.key][m.key].score).join(', ');
      return `<figure aria-labelledby="sc-${cohort.key}"><h3 id="sc-${cohort.key}">${cohort.name}</h3>
        <svg role="img" aria-label="${cohort.name} mean success rates: ${scores}"></svg>
        <figcaption>${cohort.layouts} ${cohort.start === 1 ? 'training' : 'unseen'} layouts</figcaption></figure>`;
    }).join('')}</div>
    <button class="sc-replay" type="button">Replay chart</button>`;
  const svgs = Array.from(root.querySelectorAll('svg'));
  const playback = root.querySelector('.sc-replay');
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  let charts = [], fraction = 1, raf = 0, started = false;
  function show(progress) {
    fraction = progress;
    charts.forEach(chart => chart(progress));
  }
  function finish() {
    cancelAnimationFrame(raf); raf = 0; show(1);
    playback.textContent = 'Replay chart';
  }
  function replay(explicit = false) {
    started = true;
    finish();
    if (motion.matches && !explicit) return;
    playback.textContent = 'Show final scores';
    const start = performance.now();
    function tick(now) {
      const progress = Math.min(1, Math.max(0, (now - start) / 3300));
      show(progress);
      if (progress < 1) raf = requestAnimationFrame(tick);
      else finish();
    }
    tick(start);
  }
  function resize() {
    charts = svgs.map((svg, i) => makeChart(svg, cohorts[i]));
    show(fraction);
  }
  resize();
  let width = svgs[0].getBoundingClientRect().width;
  new ResizeObserver(() => {
    const next = svgs[0].getBoundingClientRect().width;
    if (next === width) return;
    width = next; resize();
  }).observe(svgs[0]);
  new IntersectionObserver(([entry]) => {
    if (entry.isIntersecting && !started) replay();
    else if (!entry.isIntersecting && raf) finish();
  }, {threshold: 0.1}).observe(root);
  playback.addEventListener('click', () => {
    if (raf) finish();
    else replay(true);
  });
  motion.addEventListener('change', finish);
  document.addEventListener('visibilitychange', () => { if (document.hidden) finish(); });
}
