const dataUrl = new URL('./rollout.json?v=430fcf3c0e', import.meta.url);
const cssUrl = new URL('./flow.css?v=f43e03469b', import.meta.url);
// The recorded tracks are stored as passive, open-loop and MicroVLA.
const panels = [
  {name: 'MicroVLA', track: 2, color: '#871435', state: 'Navigating', endState: 'Goal reached', outcome: 'reached'},
  {name: 'Passive drift', track: 0, color: '#3f4850', state: 'Drifting', endState: 'Drifting', outcome: 'timeout'},
  {name: 'Open-loop VLA', track: 1, color: '#843d0d', state: 'Navigating', endState: 'Failed', outcome: 'timeout'}
];

function toScreen(point) {
  return [(point[0]+2)*40, (17-point[1])*40];
}

function drawPath(ctx, points, count) {
  ctx.beginPath();
  points.slice(0, count).forEach(([x,y], i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
  ctx.stroke();
}

// Slow the active part of the simulation, then accelerate the timeout tail.
function simulationStep(ms) {
  return ms < 6200 ? ms/6200*245 : Math.min(1000,245+(ms-6200)/1900*755);
}

function elapsedAt(step) {
  return step < 245 ? step/245*6200 : 6200+(step-245)/755*1900;
}

function paint(ctx, data, panel, step, points) {
  const {canvas} = ctx;
  ctx.setTransform(canvas.width/960, 0, 0, canvas.height/560, 0, 0);
  ctx.clearRect(0,0,960,560);
  // Small flow glyphs illustrate downstream direction on each branch.
  ctx.lineWidth = 1.8;
  ctx.lineCap = 'round';
  for (const branch of data.branches) {
    const line = branch.points;
    for (let j = 1; j < line.length-1; j += 2) {
      const t = (step / 80 + j*.113) % 1;
      const start = line[j], end = line[j+1];
      const [x,y] = toScreen([start[0]+(end[0]-start[0])*t,start[1]+(end[1]-start[1])*t]);
      const [dx,dy] = branch.flow;
      ctx.strokeStyle = 'rgba(140,59,65,'+(0.18+.22*Math.sin(t*Math.PI))+')';
      ctx.beginPath();
      ctx.moveTo(x-6*dx, y+6*dy);
      ctx.lineTo(x+6*dx,y-6*dy);
      ctx.stroke();
    }
  }
  const [gx,gy] = toScreen(data.goal);
  ctx.strokeStyle='#72540b';
  ctx.fillStyle='rgba(255,242,184,.32)';
  ctx.lineWidth=2.8;
  ctx.setLineDash([6,5]);
  ctx.beginPath(); ctx.arc(gx,gy,40*data.goal_radius,0,Math.PI*2); ctx.fill(); ctx.stroke();
  ctx.setLineDash([]);
  ctx.beginPath(); ctx.moveTo(gx-5,gy);ctx.lineTo(gx+5,gy);
  ctx.moveTo(gx,gy-5);ctx.lineTo(gx,gy+5);ctx.stroke();

  const tick = Math.min(step,points.length-1);
  const i = Math.floor(tick), next = Math.min(i+1,points.length-1);
  const [x,y] = points[i].map((p,k)=>p+(points[next][k]-p)*(tick-i));
  const color = panel.color;
  ctx.strokeStyle=color;
  ctx.lineJoin='round'; ctx.lineWidth=4.5;
  drawPath(ctx,points,i+1);
  ctx.beginPath();ctx.moveTo(...points[i]);ctx.lineTo(x,y);ctx.stroke();
  ctx.strokeStyle='rgba(73,45,50,.8)';ctx.lineWidth=1.7;
  ctx.beginPath();ctx.arc(...points[0],8,0,Math.PI*2);ctx.stroke();
  ctx.fillStyle=color;
  ctx.beginPath();ctx.arc(x,y,18,0,Math.PI*2);ctx.fill();
  ctx.strokeStyle='#fff';ctx.lineWidth=3.5;ctx.stroke();
  ctx.fillStyle='#fff';
  ctx.beginPath();ctx.arc(x,y,4.5,0,Math.PI*2);ctx.fill();
}

export async function mountFlow(container) {
  if (!document.querySelector('link[data-flow-style]')) {
    const link=document.createElement('link');
    link.rel='stylesheet'; link.href=cssUrl; link.dataset.flowStyle='';
    document.head.append(link);
  }
  const res=await fetch(dataUrl);
  if (!res.ok) throw new Error('Unable to load the matched flow recordings.');
  const data=await res.json();
  container.classList.add('flow-demo');
  container.innerHTML=`
    <div class="flow-scenes" tabindex="0" role="group" aria-label="Three matched simulation replays">
      ${panels.map(panel=>`<figure>
        <figcaption>${panel.name}</figcaption>
        <div class="flow-viewport" data-outcome="${panel.outcome}">
          <canvas width="960" height="560" role="img" aria-label="${panel.name} in the diamond bypass vessel. ${panel.outcome === 'reached' ? 'Target reached' : 'Target missed'}."></canvas>
          <span class="flow-status"></span>
        </div>
      </figure>`).join('')}
    </div>
    <div class="flow-controls">
      <button class="flow-btn" type="button" aria-label="Pause flow comparison">Pause</button>
      <input type="range" min="0" max="1000" step="1" value="0" aria-label="Shared flow simulation time">
      <output class="flow-time">0.00 / 10.00 s</output>
    </div>
    <div class="flow-footer">
      <div class="flow-key"><span><i class="flow-ring"></i>Target region</span></div>
      <details><summary>Simulation details</summary>
      <p class="flow-how">All three runs use the same start, target and flow gain (0.10) in layout 05, the diamond bypass vessel (seed 803). The <strong>MicroVLA</strong> and Open-loop VLA paths come from the strong-flow evaluation. Open-loop VLA observes the robot again after each eight-step action sequence and applies the actions within each sequence directly. The passive run uses zero actuation in the same simulator. Each run has a 10&nbsp;s time limit. Playback speeds up after 2.45&nbsp;s.</p></details>
    </div>`;
  const contexts=[...container.querySelectorAll('canvas')].map(c=>c.getContext('2d'));
  const statuses=[...container.querySelectorAll('.flow-status')];
  const points=panels.map(panel=>data.tracks[panel.track].map(toScreen));
  const btn=container.querySelector('button');
  const slider=container.querySelector('input');
  const clock=container.querySelector('output');
  const motion=matchMedia('(prefers-reduced-motion: reduce)');
  let playing=!motion.matches, visible=false, elapsed=0, frame=0, previous=null;
  function controls() {
    btn.textContent=playing?'Pause':'Play';
    btn.setAttribute('aria-label',btn.textContent+' flow comparison');
    btn.classList.toggle('playing',playing);
  }
  function render() {
    const step=Math.round(simulationStep(elapsed));
    contexts.forEach((ctx,i)=>{
      const panel = panels[i];
      paint(ctx,data,panel,step,points[i]);
      statuses[i].textContent = step >= points[i].length - 1 ? panel.endState : panel.state;
    });
    slider.value=Math.round(step);
    const time=(step*.01).toFixed(2);
    slider.setAttribute('aria-valuetext',time+' simulation seconds');
    clock.textContent=time+' / 10.00 s';
  }
  function loop(timestamp) {
    frame=0;
    if (!playing || !visible || document.hidden) return;
    if (previous!==null) elapsed=(elapsed+Math.min(150,timestamp-previous))%9450;
    previous=timestamp; render(); frame=requestAnimationFrame(loop);
  }
  function schedule() {
    previous=null;
    if (frame) cancelAnimationFrame(frame);
    frame=0;
    if (playing && visible && !document.hidden) frame=requestAnimationFrame(loop);
  }
  btn.addEventListener('click',()=>{playing=!playing; controls(); schedule();});
  slider.addEventListener('input',()=>{
    playing=false; elapsed=elapsedAt(Number(slider.value)); controls(); schedule(); render();
  });
  const observer=new IntersectionObserver(entries=>{visible=entries[0].isIntersecting; schedule()});
  observer.observe(container);
  document.addEventListener('visibilitychange',schedule);
  motion.addEventListener('change',e=>{if(e.matches){playing=false; controls();schedule();}});
  render(); controls();
}
