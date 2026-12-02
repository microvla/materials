import { recordingSources } from '../media.js';
const asset = name => new URL(name, import.meta.url).href;

const slices = [
  { file: 'contact', name: 'Clot contact', range: '00:00–00:06', alt: 'The small microrobot contacts a clot in the upper branch.' },
  { file: 'impacts', name: 'Repeated impacts', range: '00:14–00:20', alt: 'The microrobot repeatedly separates from and strikes the clot.' },
  { file: 'displacement', name: 'Downstream displacement', range: '00:32–00:38', alt: 'The clot advances toward the branch junction as the microrobot follows.' }
];

export function mountTreatment(container) {
  if (!document.querySelector('link[data-treatment-style]')) {
    const css = document.createElement('link');
    css.rel = 'stylesheet';
    css.href = asset('treatment.css?v=7fb611942a');
    css.dataset.treatmentStyle = '';
    document.head.append(css);
  }
  const region = document.createElement('div');
  region.className = 'treatment-reel';
  region.innerHTML = `
    <div class="tr-clips" role="group" aria-label="Three chronological windows from the same recording" tabindex="0">
      ${slices.map(slice => `
      <figure class="tr-clip">
        <video muted loop playsinline preload="none" aria-label="${slice.alt}"
          poster="${asset(slice.file + '.jpg')}">${recordingSources(asset(slice.file))}</video>
        <figcaption><strong>${slice.name}</strong><span>${slice.range}</span></figcaption>
      </figure>`).join('')}
    </div>
    <div class="tr-transport">
      <button type="button" class="tr-toggle" aria-label="Play treatment montage"><span class="tr-glyph" aria-hidden="true"></span><span class="tr-action">Play</span></button>
      <input class="tr-seek" type="range" min="0" max="5.99" step="0.01" value="0" aria-label="Position within all three clips, in seconds">
      <span class="tr-rate">4× real time</span>
    </div>
    <p class="chapter-caption"><strong>MicroVLA</strong> guided the microrobot through a branched vessel phantom to a model clot. Once the robot reached the obstruction, a predefined magnetic drive made it back up and strike again. The repeated impacts moved the clot downstream until it was expelled.</p>
    <details class="tr-full"><summary>View full-field recording <span>38 s</span></summary>
      <video controls playsinline preload="none" poster="${asset('full-field.jpg')}"
        aria-label="Full-field recording of physical clot manipulation in a vascular phantom">${recordingSources(asset('full-field'), '28')}Supplementary Video 3</video>
    </details>`;
  container.replaceChildren(region);
  const clips = Array.from(region.querySelectorAll('.tr-clip video'));
  const master = clips[0];
  const toggle = region.querySelector('.tr-toggle');
  const seek = region.querySelector('.tr-seek');
  const full = region.querySelector('details');
  const fullVideo = full.querySelector('video');
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  let requested = !motion.matches;
  let visible = false;
  let attempt = 0;

  function setButton(playing) {
    toggle.classList.toggle('is-playing', playing);
    toggle.querySelector('.tr-action').textContent = playing ? 'Pause' : 'Play';
    toggle.setAttribute('aria-label', (playing ? 'Pause' : 'Play') + ' treatment montage');
  }
  function synchronize() {
    const currentAttempt = ++attempt;
    if (!requested || !visible || document.hidden || full.open) {
      clips.forEach(clip => clip.pause());
      setButton(false);
      return;
    }
    clips.forEach(clip => { clip.muted = true; });
    setButton(true);
    Promise.all(clips.map(clip => clip.play())).catch(() => {
      if (currentAttempt !== attempt) return;
      requested = false;
      synchronize();
    });
  }
  toggle.addEventListener('click', () => {
    requested = !toggle.classList.contains('is-playing');
    if (requested) full.open = false;
    synchronize();
  });
  seek.addEventListener('input', () => {
    clips.forEach(clip => { clip.currentTime = Number(seek.value); });
  });
  master.addEventListener('timeupdate', () => {
    seek.value = master.currentTime;
    seek.setAttribute('aria-valuetext', master.currentTime.toFixed(1) + ' of 6 seconds');
  });
  full.addEventListener('toggle', () => {
    if (!full.open) fullVideo.pause();
    synchronize();
  });
  const observer = new IntersectionObserver(entries => {
    visible = entries[0].isIntersecting;
    if (!visible) fullVideo.pause();
    synchronize();
  }, {threshold: 0.01});
  observer.observe(region);
  document.addEventListener('visibilitychange', synchronize);
  motion.addEventListener('change', () => {
    requested = !motion.matches;
    synchronize();
  });
}
