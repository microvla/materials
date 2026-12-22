import data from './benchmarks-data.js';

const asset = file => new URL(file, import.meta.url).href;
const methods = {
  executor: { name: 'MicroVLA + RL', detail: 'Flow compensation + PPO residual', color: '#0053D6' },
  direct: { name: 'MicroVLA direct', detail: 'Direct action mapping', color: '#0053D6' },
  fused: { name: 'PPO-fused', detail: 'RL navigation policy', color: '#32E0C8' },
  microvla: { name: 'MicroVLA', detail: 'π0.5 · Flow matching', color: '#0053D6' },
  ppo: { name: 'RL teacher', detail: 'PPO-fused · Demonstrator', color: '#32E0C8' },
  l1: { name: 'OpenVLA–L1', detail: 'OpenVLA-7B · L1 regression', color: '#FF8A3D' },
  diffusion: { name: 'OpenVLA–diffusion', detail: 'OpenVLA-7B · Diffusion', color: '#A261FF' }
};
const modelKeys = ['microvla', 'l1', 'diffusion'];
const views = { teacher: ['microvla','ppo'], models: modelKeys, timing: modelKeys, flow: ['executor','direct','fused'] };
const number = value => value.toLocaleString('en-US');
const percent = value => value.toFixed(1) + '%';
const layoutName = key => key.slice(0, 2) + ' · ' + key.slice(3).replaceAll('_', ' ');

export function mountBenchmarks(root) {
  if (!document.querySelector('link[data-benchmark-style]')) {
    const css = document.createElement('link');
    css.href = asset('benchmarks.css?v=eeba5eb1e6');
    css.rel = 'stylesheet';
    css.dataset.benchmarkStyle = '';
    document.head.append(css);
  }
  root.classList.add('bm');
  const panels = [
    ['teacher','teacher vs. student'],
    ['models','VLA configurations'],
    ['flow','flow disturbance'],
    ['timing','inference time']
  ];
  root.setAttribute('role','region');
  root.setAttribute('aria-label','Four model comparisons');
  root.tabIndex=0;
  for (const [view,title] of panels) {
    const card=document.createElement('article');
    card.className='bm-card';
    root.append(card);
    mountPanel(card,view,title);
  }
}

function mountPanel(root,view,title) {
  root.innerHTML = `
    <figure class="bm-plot" aria-labelledby="bm-${view}">
      <h3 id="bm-${view}">${title}</h3>
      <div class="bm-bars"></div>
      <div class="bm-axis" aria-hidden="true"><div></div></div>
      <figcaption class="bm-measure">${view === 'timing' ? 'Median latency' : 'Navigation SR'}</figcaption>
    </figure>
    <p class="bm-finding"></p>
    <details class="bm-details"><summary>${view==='timing'?'Evaluation details':'Filter and data'}</summary>
    <div class="bm-scope">
      <label>Evaluation set <select class="bm-split"><option value="train">Training layouts</option><option value="test">Zero-shot layouts</option></select></label>
      <label>Layout <select class="bm-layout"></select></label>
    </div>

      <p class="bm-protocol"></p>
      <div class="bm-scroll"><table><caption></caption><thead></thead><tbody></tbody></table></div>
      <div class="bm-download"></div>
    </details>`;
  const $ = selector => root.querySelector(selector);
  const split = $('.bm-split');
  const layout = $('.bm-layout');
  const chart = $('.bm-plot');
  let layouts = [];

  function updateLayoutOptions() {
    const train = split.value === 'train';
    layouts = view === 'flow' ? Object.keys(data.flow) : Object.keys(data.layouts).filter(key => (parseInt(key, 10) <= 10) === train);
    layout.replaceChildren(new Option('All ' + layouts.length + ' layouts', 'all'),
      ...layouts.map(key => new Option(layoutName(key), key)));
  }

  function buildRows() {
    const keys = views[view];
    const timings = view === 'timing';
    chart.classList.toggle('bm-timing', timings);
    $('.bm-bars').innerHTML = keys.map(key => {
      const model = methods[key];
      return `<div class="bm-row" data-method="${key}" style="--bm-color:${model.color}">
        <div class="bm-name"><strong>${model.name}</strong><small>${model.detail}</small></div>
        <div class="bm-track" aria-hidden="true"><div class="bm-mark"></div></div>
        <strong class="bm-readout"></strong></div>`;
    }).join('');
    const ticks = timings ? ['100', '1,000', '10,000 ms'] : ['0', '25', '50', '75', '100%'];
    $('.bm-axis div').innerHTML = ticks.map(label => '<span>' + label + '</span>').join('');
    $('.bm-scope').hidden = timings;
    split.closest('label').hidden = view === 'flow';

  }

  function render() {
    // Fresh marks start each selected comparison at zero, including rapid changes.
    buildRows();
    const timing = view === 'timing';
    const selected = layout.value === 'all' ? layouts : [layout.value];
    const keys = views[view];
    const outcomes = view === 'flow' ? data.flow : data.layouts;
    const splitName = view === 'flow' ? ' strong-flow layouts' : (split.value === 'train' ? ' training layouts' : ' held-out layouts');
    const cohort = layout.value === 'all' ? layouts.length + splitName : 'Layout ' + layoutName(layout.value);
    $('table caption').textContent = timing ? 'Median and interquartile range in milliseconds' : 'Episode counts · ' + cohort;
    const columns = timing ? ['Configuration', 'Calls', 'Median (ms)', '25th–75th percentile (ms)'] : ['Configuration', 'Successful', 'Evaluated', 'Success rate'];
    $('thead').innerHTML = '<tr>' + columns.map(c => '<th scope="col">' + c + '</th>').join('') + '</tr>';
    const rows = keys.map(key => {
      const row = root.querySelector('[data-method="' + key + '"]');
      const record = data.latency[key];
      const mark = row.querySelector('.bm-mark');
      let values;
      if (timing) {
        const position = (Math.log10(record.median) - 2) * 50;
        mark.style.setProperty('--bm-progress', position + '%');
        row.querySelector('.bm-readout').textContent = record.median.toFixed(1) + ' ms';
        values = [record.n, record.median.toFixed(1), record.q1.toFixed(1) + '–' + record.q3.toFixed(1)];
      } else {
        const [successes, total] = selected.reduce(([s, t], id) => {
          const [count, n] = outcomes[id][key];
          return [s + count, t + n];
        }, [0, 0]);
        const value = 100 * successes / total;
        mark.style.setProperty('--bm-progress', value + '%');
        row.querySelector('.bm-readout').textContent = percent(value);
        values = [number(successes), number(total), percent(value)];
      }
      return '<tr><th scope="row">' + methods[key].name + '</th>' + values.map(v => '<td>' + v + '</td>').join('') + '</tr>';
    });
    $('tbody').innerHTML = rows.join('');
    const descriptions = {
      teacher: 'Learning from its teacher’s successful runs, <strong>MicroVLA</strong> surpassed the teacher on training layouts (94.1% vs. 90.9%).',
      models: '<strong>MicroVLA</strong> led both OpenVLA variants on unseen layouts, reaching the goal in 84.9% of runs versus 71.9% for L1 and 41.9% for diffusion.',
      flow: 'Under tenfold stronger simulated flow, feedback control raised <strong>MicroVLA</strong>’s success rate from 54.2% to 94.7%.',
      timing: '<strong>MicroVLA</strong> predicted eight actions in 156 ms, about 37× faster than OpenVLA–diffusion on the same hardware.'
    };
    $('.bm-finding').innerHTML = descriptions[view];
    $('.bm-protocol').innerHTML = timing
      ? 'Figure 3e timing records use the same layout and hardware. The table gives the median and central 50% of the 100 measurements for each configuration.'
      : 'Figures 3c–d and 4c report simulated navigation to a target. Each layout contains 200 episodes per VLA configuration and 2,560 for PPO-fused. The aggregate gives each layout equal weight.' + (view === 'models' ? ' The archived VLA evaluations allow up to 1,000 steps for <strong>MicroVLA</strong> and 500 for each OpenVLA variant.' : '');
    if (view === 'flow') $('.bm-protocol').innerHTML = 'Figure 4b tests the three policies on matched simulated scenarios at flow gain 0.10. Each method runs 200 episodes on each of layouts 01–05 with a 1,000-step limit. The flow replay above includes separate passive and open-loop examples.';
    const files = timing ? [['inference-times.csv','Inference times']] : view === 'flow' ? [['strong-flow-totals.csv', 'Strong-flow totals'], ['strong-flow-observations.csv', 'Strong-flow observations']] :
      [['layout-totals.csv','Layout totals'], ['navigation-observations.csv','Source observations']];
    $('.bm-download').innerHTML = files.map(([file, name]) => `<a href="${asset(file)}" download>${name} <span>CSV</span></a>`).join('');
  }

  split.addEventListener('change', () => { updateLayoutOptions(); render(); });
  layout.addEventListener('change', render);
  new IntersectionObserver(([entry], observer) => {
    if (!entry.isIntersecting) return;
    chart.classList.add('bm-visible');
    observer.disconnect();
  }).observe(chart);
  updateLayoutOptions();
  render();
}
