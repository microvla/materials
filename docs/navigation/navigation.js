import { recordingSources } from '../media.js';
import outlines from './geometry.js';
import rates from './rates.js';

const NAMES = ['Simple Y split','Four-channel ladder','Triangle bypass','T branch','Diamond bypass','Double Y','Wide trifurcation','Offset Y','Angular mesh','Long S with Y','Default vessel','Default vessel 2','Branch-like vessel','Complex vessel','Four overlapping branches'];
const METHODS = ['MicroVLA','OpenVLA · L1','OpenVLA · Diffusion'];
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
const local = name => new URL(name, import.meta.url).href;
const css = document.createElement('link');
css.rel='stylesheet';
css.href=local('navigation.css?v=68696b9376');
document.head.append(css);

function prepare(root) { root.classList.add('mv-block'); }
function playingControl(button, playing) {
  button.textContent=playing?'Pause':'Play';
}
function watchVisibility(el, change) {
  let intersect=false;
  const check=()=>change(intersect && !document.hidden);
  new IntersectionObserver(([entry])=>{intersect=entry.isIntersecting;check();},{threshold:0.08}).observe(el);
  document.addEventListener('visibilitychange',check);
}
const keyOf = i => String(i).padStart(2,'0');

export function mountMultimodal(root) {
  prepare(root);
  const cards=[
    ['upper','Upper branch','“Reach the goal from the upper vessel.”','00:09.5–00:23.0'],
    ['return','Return to start','“Go back to the start from the nearest way.”','00:31.0–00:42.5'],
    ['lower','Lower branch','“Reach the goal from the lowest vessel.”','01:03.3–01:19.0']
  ];
  root.innerHTML='<div class="mv-deck">'+cards.map(([file,title,quote,time])=>
    '<figure class="mv-card"><video muted playsinline loop preload="metadata" poster="'+local(file+'.jpg')+'" aria-label="'+title+' in the physical vessel phantom">'+recordingSources(local(file))+'</video><figcaption><div class="mv-title">'+title+'</div><p class="mv-caption">'+quote+'</p><span class="mv-clip-time">'+time+'</span></figcaption></figure>'
  ).join('')+'</div><div class="mv-controls"><button type="button" class="mv-pause"></button><button type="button" class="mv-replay">Replay clips</button><label class="mv-field">Return clip <select><option value="return">After upper branch</option><option value="return2">After lower branch</option></select></label></div>';
  const videos=[...root.querySelectorAll('video')], button=root.querySelector('.mv-pause');
  let playing=!reducedMotion.matches,visible=false;
  function update() {
    playingControl(button,playing);
    videos.forEach(v=>{if(playing && visible) v.play().catch(()=>{});else v.pause();});
  }
  button.onclick=()=>{playing=!playing;update();};
  root.querySelector('.mv-replay').onclick=()=>{videos.forEach(v=>{v.currentTime=0;});playing=true;update();};
  root.querySelector('select').onchange=e=>{
    const v=videos[1];v.poster=local(e.target.value+'.jpg');v.innerHTML=recordingSources(local(e.target.value));v.load();
    root.querySelectorAll('.mv-clip-time')[1].textContent=e.target.value==='return2'?'01:27.2–01:38.6':'00:31.0–00:42.5';
    update();
  };
  watchVisibility(root,v=>{visible=v;update();});update();
}

// All panels use the original vessel geometry and a common isotropic coordinate transform.
function vesselBounds(rings) {
  let minX=Infinity,maxX=-Infinity,minY=Infinity,maxY=-Infinity;
  for (const ring of rings) {
    for (const [x,y] of ring) {
      minX=Math.min(minX,x);maxX=Math.max(maxX,x);
      minY=Math.min(minY,y);maxY=Math.max(maxY,y);
    }
  }
  return {minX,maxX,minY,maxY};
}
const maps = Object.fromEntries(Object.entries(outlines).map(([key,rings])=>[key,vesselBounds(rings)]));
function setVesselViewport(canvas,key,pad,lower) {
  const w=Math.max(1,Math.round(canvas.clientWidth)),h=Math.max(1,Math.round(canvas.clientHeight));
  const dpr=Math.min(2,devicePixelRatio||1);
  canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
  const ctx=canvas.getContext('2d');
  const map=maps[key];
  const unit=Math.min((w-2*pad)/(map.maxX-map.minX),(h-2*pad-lower)/(map.maxY-map.minY));
  const tx=w/2-unit*(map.minX+map.maxX)/2;
  const ty=(h-lower)/2+unit*(map.minY+map.maxY)/2;
  ctx.setTransform(dpr*unit,0,0,-dpr*unit,dpr*tx,dpr*ty);
  ctx.lineJoin='round';ctx.lineCap='round';
  // Each texture spans world x = −2…22 and y = 0…20, with y increasing upwards.
  canvas.style.backgroundImage='url("'+local('vessel-'+key+'.webp')+'")';
  canvas.style.backgroundSize=(24*unit)+'px '+(20*unit)+'px';
  canvas.style.backgroundPosition=(tx-2*unit)+'px '+(ty-20*unit)+'px';
  return {ctx,unit,h,dpr,tx,ty,w};
}

function prepareAtlasPanel(canvas,key) {
  const pad=13;
  const view=setVesselViewport(canvas,key,pad,18);
  const {ctx,unit,h,dpr}=view;
  ctx.save();
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.strokeStyle='#384852';ctx.lineWidth=1.4;
  ctx.beginPath();ctx.moveTo(pad,h-13);ctx.lineTo(pad+2*unit,h-13);ctx.stroke();
  ctx.fillStyle='#384852';ctx.font='12px sans-serif';ctx.textBaseline='middle';
  ctx.fillText('2 sim. units',pad+2*unit+6,h-13);
  ctx.restore();
  return view;
}

export async function mountZeroShot(root) {
  prepare(root);
  const response = await fetch(local('paired-cases.json'));
  if (!response.ok) throw new Error('Unable to load navigation cases.');
  const pairs = await response.json();
  const keys = Object.keys(pairs).sort();
  const cards = [];
  const rows = [['microvla','MicroVLA'],['ppo','PPO-fused']];
  const html = rows.map(([method,title]) => {
    const cells = keys.map(key => {
      const pair = pairs[key];
      cards.push({key,...pair[method],goal:pair.goal});
      return `<figure><canvas aria-label="${title} trajectory on ${NAMES[Number(key)-1]}" role="img"></canvas></figure>`;
    }).join('');
    return '<h3>'+title+'</h3>'+cells;
  }).join('');
  root.innerHTML = '<div class="case-scroll" tabindex="0" role="region" aria-label="Navigation cases by layout"><div class="case-grid">'+html+'</div></div><div class="mv-controls"><button class="mv-pause" type="button"></button><span>○ Start　◎ Goal　× Failed endpoint</span></div><p class="chapter-caption">Each column shows two runs with the same start and goal. <strong>MicroVLA</strong> reaches the goal on layouts 11, 13 and 14. Both methods fail on layouts 12 and 15. Crosses mark the final positions of failed runs.</p>';
  const buttons = root.querySelector('button');
  const canvases = [...root.querySelectorAll('canvas')];
  let views=[],elapsed=reducedMotion.matches?6000:0,playing=!reducedMotion.matches,visible=false,last=null,frame=0;
  function draw() {
    cards.forEach(({xy,goal,ok},i)=>{
      const {ctx,unit}=views[i];
      ctx.save();ctx.resetTransform();ctx.clearRect(0,0,ctx.canvas.width,ctx.canvas.height);ctx.restore();
      const end=Math.floor(Math.min(1,elapsed/6000)*(xy.length-1));
      const color=ok?'#0053d6':'#a03618';
      ctx.lineWidth=1.9/unit;ctx.strokeStyle=color;ctx.beginPath();ctx.moveTo(...xy[0]);
      for(let j=1;j<=end;j++)ctx.lineTo(...xy[j]);
      ctx.stroke();
      function circle(point,r,fill,stroke){
        ctx.beginPath();ctx.arc(...point,r/unit,0,2*Math.PI);ctx.fillStyle=fill;ctx.fill();ctx.strokeStyle=stroke;ctx.lineWidth=1.2/unit;ctx.stroke();
      }
      circle(xy[0],3,'white','#243344');
      circle(goal,4.4,'#ffe29e','#5b4617');circle(goal,1.4,'#5b4617','#5b4617');
      const [x,y]=xy[end];
      if(!ok && end===xy.length-1){
        const r=3.7/unit;ctx.beginPath();ctx.moveTo(x-r,y-r);ctx.lineTo(x+r,y+r);ctx.moveTo(x-r,y+r);ctx.lineTo(x+r,y-r);ctx.strokeStyle=color;ctx.lineWidth=2/unit;ctx.stroke();
      }else circle(xy[end],3.2,color,'white');
    });
  }
  function tick(now){
    if(last!==null) elapsed=(elapsed+Math.min(150,now-last))%8000;
    last=now;draw();frame=requestAnimationFrame(tick);
  }
  function schedule(){
    cancelAnimationFrame(frame);last=null;playingControl(buttons,playing);
    if(visible&&playing) frame=requestAnimationFrame(tick);
  }
  function resize(){views=canvases.map((c,i)=>setVesselViewport(c,cards[i].key,8,0));draw();}
  resize();new ResizeObserver(resize).observe(canvases[0]);
  buttons.onclick=()=>{if(!playing&&elapsed>=6000) elapsed=0;playing=!playing;schedule();};
  watchVisibility(root,v=>{visible=v;schedule();});
}

async function loadEpisodes(key) {
  const [response, goalsResponse]=await Promise.all([fetch(local('layout-'+key+'.bin')),fetch(local('atlas-goals.json'))]);
  if (!goalsResponse.ok) throw new Error('Could not load episode goals');
  const goals=(await goalsResponse.json())[key];
  if(!response.ok) throw new Error('Could not load layout');
  const view=new DataView(await response.arrayBuffer());
  let offset=0;
  return ['microvla','l1','diffusion'].map(method=>Array.from({length:200},(_,episode)=>{
    const ok=Boolean(view.getUint16(offset,true)),n=view.getUint16(offset+2,true);
    offset+=4;
    const path=new Path2D();
    let start,end;
    for(let i=0;i<n;i++){
      const x=view.getInt16(offset,true)/1000,y=view.getInt16(offset+2,true)/1000;offset+=4;
      if(!i) {start=[x,y];path.moveTo(x,y);}else path.lineTo(x,y);
      end=[x,y];
    }
    return {ok,path,start,end,goal:goals[method][episode]};
  }));
}

export function mountAtlas(root) {
  prepare(root);
  const options=NAMES.map((s,i)=>'<option value="'+keyOf(i+1)+'">'+keyOf(i+1)+' · '+s+'</option>').join('');
  root.innerHTML='<div class="mv-fields"><label class="mv-field">Layout <select class="mv-layout">'+options+'</select></label><label class="mv-field">Show <select class="mv-filter"><option value="all">All paths</option><option value="success">Successful paths</option><option value="failed">Failed paths</option></select></label></div><div class="mv-deck">'+METHODS.map((m,i)=>'<figure class="mv-card"><div class="mv-atlas-map"><canvas role="img" aria-label="'+m+' accumulated trajectories" class="mv-atlas-canvas"></canvas><svg class="mv-markers" aria-hidden="true"></svg></div><figcaption><div class="mv-title">'+m+'</div><p class="mv-episode"></p><p class="mv-caption" data-total="'+i+'"></p></figcaption></figure>').join('')+'</div><div class="mv-transport"><button type="button" class="mv-pause"></button><input type="range" min="0" max="200" value="0" aria-label="Number of evaluated episodes per method"><span class="mv-count"></span><button class="mv-replay" type="button">Restart</button></div><div class="mv-controls"><span class="mv-legend"><i class="mv-line"></i>Successful</span><span class="mv-legend"><i class="mv-line failed"></i>Failed path</span><span class="mv-legend"><b class="mv-cross">×</b>Last recorded failed position</span></div><p role="status" class="mv-loading"></p>';
  const canvases=[...root.querySelectorAll('canvas')],button=root.querySelector('.mv-pause'),slider=root.querySelector('input'),layout=root.querySelector('.mv-layout'),filter=root.querySelector('.mv-filter'),status=root.querySelector('.mv-loading');
  const successColor = '#0053D6';
  const failureColor = '#B33A19';
  root.style.setProperty('--mv-success', successColor);
  root.style.setProperty('--mv-failure', failureColor);
  let key='14', data=null, brushes=[], count=0, rendered=0, playing=!reducedMotion.matches,visible=false, frame=0, last=0, elapsed=0,seq=0;
  layout.value=key;
  function draw(clear=false) {
    if(clear||count<rendered||brushes.length===0) {brushes=canvases.map(c=>prepareAtlasPanel(c,key));rendered=0;}
    if(!data) {
      root.querySelectorAll('.mv-markers,.mv-episode').forEach(el=>el.replaceChildren());
      slider.value=0;
      root.querySelector('.mv-count').textContent='0 / 200 episodes';
      return;
    }
    data.forEach((group,index)=>{
      const {ctx,unit}=brushes[index];ctx.lineWidth=.9/unit;ctx.globalAlpha=.55;
      for(let i=rendered;i<count;i++) {
        const {ok,path}=group[i];
        if(filter.value==='success'&&!ok || filter.value==='failed'&&ok) continue;
        ctx.strokeStyle=ok?successColor:failureColor;
        ctx.stroke(path);
      }
      const shown=group.slice(0,count).filter(e=>filter.value==='all'||e.ok===(filter.value==='success'));
      const current=shown[shown.length-1];
      const {tx,ty,w,h}=brushes[index];
      const project=([x,y])=>[tx+x*unit,ty-y*unit];
      const card=canvases[index].closest('figure');
      const overlay=card.querySelector('svg');
      overlay.setAttribute('viewBox','0 0 '+w+' '+h);
      const crosses=shown.filter(e=>!e.ok).map(e=>{
        const [x,y]=project(e.end);
        return 'M'+(x-2.7)+' '+(y-2.7)+'l5.4 5.4m0 -5.4l-5.4 5.4';
      }).join(' ');
      function marker(point,label){
        if(!point) return '';
        const [x,y]=project(point),goal=label==='Goal';
        const right=x<w-52;
        const textX=right?x+8:x-8;
        const textY=Math.max(14,Math.min(h-7,y+(goal?-9:17)));
        return '<g class="atlas-pin"><circle cx="'+x+'" cy="'+y+'" r="4" fill="'+(goal?'#ffd456':'white')+'"/><text x="'+textX+'" y="'+textY+'" text-anchor="'+(right?'start':'end')+'">'+label+'</text></g>';
      }
      overlay.innerHTML='<path d="'+crosses+'" fill="none" stroke="#912f16" stroke-width="1.6"/>'+marker(current?.start||group[0].start,'Start')+marker(current?.goal,'Goal');
      card.querySelector('.mv-episode').textContent=current?'Episode '+String(group.indexOf(current)+1).padStart(3,'0')+' · '+(current.ok?'Successful':'Failed')+(current.goal?'':' · Goal unavailable'):'No episodes shown';
    });
    rendered=count;
    slider.value=count;
    root.querySelector('.mv-count').textContent=count+' / 200 episodes';
  }
  function tick(now) {
    frame=0;if(!visible||!playing||!data) return;
    if(last) elapsed+=Math.min(now-last,160);
    last=now;
    const n=Math.min(200,Math.floor(elapsed/58));
    if(n!==count) {count=n;draw();}
    if(count===200) {playing=false;schedule();}else frame=requestAnimationFrame(tick);
  }
  function schedule() {
    if(frame) cancelAnimationFrame(frame);
    last=0;frame=0;
    if(playing&&visible&&data) frame=requestAnimationFrame(tick);
    playingControl(button,playing);
  }
  function resetPlayback() {
    playing=true;count=0;elapsed=0;draw(true);schedule();
  }
  async function choose(k) {
    const id=++seq;key=k;data=null;count=0;elapsed=0;rendered=0;
    slider.disabled=true;button.disabled=true;root.querySelector('.mv-replay').disabled=true;
    status.textContent='Loading recorded paths…';
    const selected=rates[k];
    ['microvla','l1','diffusion'].forEach((m,i)=>{const [n,total]=selected[m];root.querySelector('[data-total="'+i+'"]').textContent=n+' successful / '+(total-n)+' failed';});
    draw(true);schedule();
    try {
      const result=await loadEpisodes(k);if(id!==seq) return;
      data=result;slider.disabled=false;button.disabled=false;root.querySelector('.mv-replay').disabled=false;
      count=playing?0:200;elapsed=count*58;
      status.textContent='';draw(true);schedule();
    } catch {
      if(id!==seq) return;
      status.replaceChildren('Unable to load these recorded paths. ');
      const retry=document.createElement('button');retry.type='button';retry.textContent='Retry';retry.onclick=()=>choose(key);status.append(retry);
    }
  }
  slider.oninput=()=>{playing=false;count=Number(slider.value);elapsed=count*58;draw();schedule();};
  filter.onchange=()=>{if(count===200 && !reducedMotion.matches) resetPlayback();else draw(true);};
  layout.onchange=()=>{playing=!reducedMotion.matches;choose(layout.value);};
  button.onclick=()=>{if(count===200){resetPlayback();return;}playing=!playing;schedule();};
  root.querySelector('.mv-replay').onclick=resetPlayback;
  new ResizeObserver(()=>draw(true)).observe(canvases[0]);
  watchVisibility(root,v=>{visible=v;schedule();});choose(key);
}
